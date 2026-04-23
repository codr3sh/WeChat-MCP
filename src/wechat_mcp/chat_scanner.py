"""WeChat sidebar chat-list scanner (Stage 6).

Reads chat overviews (name, unread count, mention flag, last-message
preview) from WeChat's sidebar without opening any chat. No mutation,
no UI clicks, no cost.

Implementation is driven by the AX-tree shape observed empirically:

- The sidebar is an ``AXList`` with identifier ``session_list``.
- Each chat row is a single ``AXStaticText`` element whose
  ``kAXIdentifierAttribute`` is ``session_item_<name>`` and whose
  ``kAXTitleAttribute`` is a newline-separated metadata blob:
      ``"<name>\\n[<unread>]\\n<preview lines>\\n…"``
  The ``[<unread>]`` line is absent when there are no unread
  messages. The trailing ``"…"`` indicates truncation.
- Timestamps are rendered visually but are NOT present in the title
  attribute. Stage 6 stores ``last_timestamp=""`` as a known
  extension point; sidebar row order already implies recency
  (WeChat sorts most-recent-first).

Keep :func:`dump_sidebar_structure` around for future debugging —
it's gated behind ``WECHAT_MCP_VERBOSE_DEBUG`` and only runs when
explicitly invoked. Cheap to ship, invaluable if WeChat changes its
AX representation in a future update.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from typing import Any

from ApplicationServices import (
    kAXChildrenAttribute,
    kAXIdentifierAttribute,
    kAXListRole,
    kAXParentAttribute,
    kAXPositionAttribute,
    kAXRoleAttribute,
    kAXSizeAttribute,
    kAXTitleAttribute,
    kAXValueAttribute,
)

from .logging_config import logger
from .wechat_accessibility import (
    ax_get,
    axvalue_to_point,
    axvalue_to_size,
    dfs,
    get_wechat_ax_app,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# AX identifier of the sidebar list container holding chat rows.
# Confirmed empirically by the Stage 6 diagnostic dump; if WeChat
# changes this string in a future update the scanner breaks cleanly
# (returns []) and ``dump_sidebar_structure`` re-enables the probe.
_SIDEBAR_LIST_IDENTIFIER = "session_list"
_SESSION_ITEM_PREFIX = "session_item_"

# Unread-badge line shape: the digit-string enclosed in square brackets
# that WeChat prepends to the preview when there is unread activity.
# ``99+`` is WeChat's display cap — we parse it as 99 (the ``+`` flag
# could be surfaced as a future ``unread_capped`` bool if needed).
UNREAD_RE = re.compile(r"^\s*\[(\d{1,3}\+?)\]\s*$")

# Preview token WeChat prepends when the row is a mention of the
# logged-in account. Stage 6 hardcodes the English locale string; a
# Stage 6b could add the Simplified Chinese equivalent (``[有人@你]``).
MENTION_MARKER = "[You were mentioned]"

# Soft trailing-truncation marker WeChat adds to very long previews.
# Stripped during parse so it never leaks into ``last_preview``.
_TRUNCATION_MARKER = "…"


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------


@dataclass
class ChatOverview:
    """One row from WeChat's sidebar chat list.

    ``name`` is taken from the row's ``session_item_<name>``
    identifier — this is the same string Stage 1's
    :func:`open_chat_for_contact` expects, so a caller can round-trip
    ``scan_chats`` → ``fetch_messages_by_chat(name, ...)`` without
    any lookup table.

    ``last_timestamp`` is always ``""`` in Stage 6: WeChat does not
    expose the sidebar timestamp in the AX title attribute we rely
    on. Sidebar row order already implies recency (most-recent
    first). Preserved as a field rather than dropped so a future
    Stage 6b can populate it without changing the schema or breaking
    callers.
    """

    name: str
    unread_count: int
    has_mention: bool
    last_preview: str
    last_timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Parsing (pure — takes a string, returns an overview)
# ---------------------------------------------------------------------------


def _parse_title(name: str, title: str | None) -> ChatOverview:
    """Build a :class:`ChatOverview` from the row's AX title string.

    Title shape (confirmed empirically by Stage 6 diagnostic):
      - Line 0: visible name (may differ from identifier for emoji /
        truncation; we prefer the identifier-derived ``name`` for
        round-trip compatibility with fetch_messages_by_chat).
      - Optional line matching ``[<digits>]`` or ``[<digits>+]``:
        unread-badge count.
      - Remaining non-empty non-truncation lines: preview text.
      - Optional trailing line of just ``"…"``: truncation marker,
        dropped.

    ``title`` can be ``None`` (AX occasionally returns nothing for a
    blank row) — we return a zero-filled overview with the identifier
    name preserved so downstream consumers still see the chat exists.
    """
    if not title:
        return ChatOverview(
            name=name, unread_count=0, has_mention=False, last_preview=""
        )

    lines = title.split("\n")
    unread = 0
    preview_lines: list[str] = []
    # Skip line 0 (the display name — we use identifier name instead,
    # see docstring). Walk the rest once, classifying each line.
    for line in lines[1:]:
        match = UNREAD_RE.match(line)
        if match is not None:
            count_str = match.group(1)
            # "99+" becomes 99 — the displayed cap, adequate for agent
            # ordering / prioritisation.
            digits = count_str.rstrip("+")
            try:
                unread = int(digits)
            except ValueError:
                # Shouldn't happen given UNREAD_RE, but stay defensive
                unread = 0
            continue
        if line.strip() == _TRUNCATION_MARKER:
            continue
        preview_lines.append(line)

    preview = "\n".join(preview_lines).strip()
    has_mention = MENTION_MARKER in preview

    return ChatOverview(
        name=name,
        unread_count=unread,
        has_mention=has_mention,
        last_preview=preview,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _find_session_list(ax_app: Any) -> Any | None:
    """Locate the sidebar chat-list ``AXList`` by its known identifier."""

    def is_session_list(el, role, title, identifier):
        return role == kAXListRole and identifier == _SIDEBAR_LIST_IDENTIFIER

    return dfs(ax_app, is_session_list)


def scan_chats() -> list[ChatOverview]:
    """Return one :class:`ChatOverview` per sidebar chat row, in display
    order.

    Never opens a chat. Never mutates state. Per-row parse failures
    are logged at WARNING and the row is skipped; the remaining rows
    still come back. Top-level failures (WeChat not running, sidebar
    list not found) return an empty list with an ERROR / WARNING log.
    """
    try:
        ax_app = get_wechat_ax_app()
    except Exception as exc:
        logger.error("scan_chats: failed to get WeChat AX app: %s", exc)
        return []

    session_list = _find_session_list(ax_app)
    if session_list is None:
        logger.warning(
            "scan_chats: sidebar chat list (identifier=%r) not found. "
            "Is WeChat on the main chat view? Run dump_sidebar_structure() "
            "with WECHAT_MCP_VERBOSE_DEBUG=1 to re-probe the AX tree.",
            _SIDEBAR_LIST_IDENTIFIER,
        )
        return []

    children = ax_get(session_list, kAXChildrenAttribute) or []
    overviews: list[ChatOverview] = []

    for idx, row in enumerate(children):
        try:
            identifier = ax_get(row, kAXIdentifierAttribute)
            if not isinstance(identifier, str) or not identifier.startswith(
                _SESSION_ITEM_PREFIX
            ):
                # Non-chat row (separator, placeholder, etc.)
                continue
            name = identifier[len(_SESSION_ITEM_PREFIX) :]
            if not name:
                continue
            title = ax_get(row, kAXTitleAttribute)
            overview = _parse_title(name, title if isinstance(title, str) else None)
            overviews.append(overview)
        except Exception as exc:
            logger.warning("scan_chats: failed to parse row %d: %s", idx, exc)
            continue

    total_unread = sum(o.unread_count for o in overviews)
    mentions = sum(1 for o in overviews if o.has_mention)
    logger.debug(
        "scan_chats: returned %d overview(s); total unread=%d, with-mention=%d",
        len(overviews),
        total_unread,
        mentions,
    )
    return overviews


# ---------------------------------------------------------------------------
# Diagnostic helper (verbose-gated)
# ---------------------------------------------------------------------------


def _verbose_debug() -> bool:
    return bool(os.environ.get("WECHAT_MCP_VERBOSE_DEBUG"))


def _short(value: Any, max_len: int = 80) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        text = value.replace("\n", "\\n").replace("\r", "\\r")
        if len(text) > max_len:
            text = text[: max_len - 1] + "…"
        return repr(text)
    return str(value)


def _describe(element: Any) -> str:
    role = ax_get(element, kAXRoleAttribute)
    identifier = ax_get(element, kAXIdentifierAttribute)
    title = ax_get(element, kAXTitleAttribute)
    value = ax_get(element, kAXValueAttribute)
    pos = axvalue_to_point(ax_get(element, kAXPositionAttribute))
    size = axvalue_to_size(ax_get(element, kAXSizeAttribute))
    return (
        f"role={role!s:22} "
        f"ident={_short(identifier, 40):42} "
        f"title={_short(title, 40):42} "
        f"value={_short(value, 60):62} "
        f"pos={pos} size={size}"
    )


def _walk_descendants(
    element: Any,
    depth: int = 0,
    max_depth: int = 8,
    prefix: str = "",
) -> list[str]:
    lines: list[str] = []
    if element is None or depth > max_depth:
        return lines
    lines.append(f"{prefix}{_describe(element)}")
    for child in ax_get(element, kAXChildrenAttribute) or []:
        lines.extend(_walk_descendants(child, depth + 1, max_depth, prefix + "  "))
    return lines


def dump_sidebar_structure(max_rows_detailed: int = 3) -> str:
    """Probe the AX tree under the WeChat app and log sidebar structure.

    Gated behind ``WECHAT_MCP_VERBOSE_DEBUG`` — returns an empty
    string with a warning when the env var isn't set, so it's safe
    to call from production code paths without noisy logs or extra
    AX traffic. Set ``WECHAT_MCP_VERBOSE_DEBUG=1`` to actually run
    the probe, which is the same convention Stage 4's debug-overlay
    uses.

    Keep this available for future debugging if WeChat changes its
    sidebar AX shape — scan_chats() will break cleanly (empty list +
    WARN) and this helper is how we'd re-learn the structure.
    """
    if not _verbose_debug():
        logger.warning(
            "dump_sidebar_structure: suppressed (set WECHAT_MCP_VERBOSE_DEBUG=1 "
            "to enable the AX tree probe)"
        )
        return ""

    lines: list[str] = []

    def emit(s: str) -> None:
        lines.append(s)
        logger.debug("SIDEBAR: %s", s)

    try:
        ax_app = get_wechat_ax_app()
    except Exception as exc:
        emit(f"Failed to get WeChat AX app: {exc}")
        return "\n".join(lines)

    session_list = _find_session_list(ax_app)
    if session_list is None:
        emit(
            f"Could not locate sidebar list (identifier={_SIDEBAR_LIST_IDENTIFIER!r}). "
            "Falling back to enumerating session_item_ elements and their parent chain."
        )
        found_sessions: list[Any] = []

        def collect(el):
            identifier = ax_get(el, kAXIdentifierAttribute)
            if isinstance(identifier, str) and identifier.startswith(
                _SESSION_ITEM_PREFIX
            ):
                found_sessions.append(el)
            for child in ax_get(el, kAXChildrenAttribute) or []:
                collect(child)

        collect(ax_app)
        emit(f"Found {len(found_sessions)} session_item_ elements.")
        for idx, item in enumerate(found_sessions[:max_rows_detailed]):
            emit(f"--- session_item {idx} ---")
            emit(f"  self:   {_describe(item)}")
            parent = ax_get(item, kAXParentAttribute)
            hop = 0
            while parent is not None and hop < 4:
                emit(f"  parent@{hop}: {_describe(parent)}")
                parent = ax_get(parent, kAXParentAttribute)
                hop += 1
        return "\n".join(lines)

    emit(f"Sidebar container: {_describe(session_list)}")
    children = ax_get(session_list, kAXChildrenAttribute) or []
    emit(f"Sidebar has {len(children)} top-level children.")

    for idx, row in enumerate(children):
        if idx < max_rows_detailed:
            emit(f"--- row {idx} (full descendants) ---")
            for line in _walk_descendants(row, max_depth=6):
                emit(line)
        else:
            emit(f"--- row {idx} (summary only) ---")
            emit(f"  {_describe(row)}")

    return "\n".join(lines)
