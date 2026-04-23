"""@mention and reply-quote extraction from WeChat message text.

Pure text processing — no API calls, no external dependencies, no
environment-variable gates. Always runs on every fetched message.

Two regex-backed primitives and one orchestrator:

- :func:`extract_mentions` pulls ``@handle`` references out of the
  message text, excluding embedded email addresses.
- :func:`extract_reply` detects an appended ``Quote X's message: Y``
  block (English) or ``引用 X 的消息: Y`` block (Simplified Chinese)
  and returns a :class:`ReplyContext` naming the quoted sender and a
  truncated preview of the quoted body.
- :func:`enrich_message` runs both, respecting ordering (reply first
  so mentions extracted from the quoted section don't pollute the
  current speaker's mention list), and computes ``is_self_mention``
  against the logged-in account's display name.

Known limitation: multi-word-name overmatch. ``@LTL Amir from Just
Calendars…`` extracts ``"LTL Amir"`` rather than just ``"LTL"`` because
``Amir`` passes the Title-case continuation filter. Accepted for
Stage 5 per plan; Stage 5b can tighten once a known-handle map
exists (SOUL.md aliases).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .logging_config import logger


# ---------------------------------------------------------------------------
# Constants + regexes
# ---------------------------------------------------------------------------


# Maximum character count for the truncated quote preview. The first
# N-1 characters are kept and the truncation is signalled with a
# trailing ellipsis so downstream consumers can tell the quote was cut.
QUOTED_PREVIEW_MAX = 100

# Mention regex — see plan discussion for the Option A overmatch case.
#   (?<!\w)                 — @ must NOT be preceded by a word char; kills emails
#   [A-Za-z][A-Za-z0-9'_-]* — first token: letter-start, any letters/digits/_/-/'
#   (?:...)*                — zero or more subsequent Title-case words, separated
#                             by ASCII space or U+00A0 NBSP.
#
# Continuation-token shape: [A-Z][a-z]+[A-Za-z0-9]*
#   - [A-Z]           — starts with a capital
#   - [a-z]+          — at least one lowercase letter (rejects FYI / LTL / T1TAN
#                       continuations while still allowing Title-case body words)
#   - [A-Za-z0-9]*    — then any letters/digits, which allows internal capitals
#                       for camelCase handles like "NinjaLogistics" and trailing
#                       digits like "Eva2"
MENTION_RE = re.compile(
    r"(?<!\w)@"
    r"(?P<name>"
    r"[A-Za-z][A-Za-z0-9'_-]*"
    r"(?:[  ][A-Z][a-z]+[A-Za-z0-9]*)*"
    r")"
)

# English WeChat quote-reply marker:
#   "Quote <name>'s message: <body>"
# Body is non-greedy up to a newline before the "'s message:" and
# DOTALL so quoted bodies can span multiple lines.
REPLY_RE = re.compile(
    r"\s*Quote\s+(?P<qsender>[^\n]+?)'s message:\s*(?P<qtext>.+)$",
    re.DOTALL,
)

# Simplified Chinese WeChat quote-reply marker:
#   "引用 <name> 的消息: <body>"   (may use full-width or ASCII colon)
# 引用 = "quote", 的消息 = "'s message". Sender name allowed to contain
# Latin letters and spaces — Eva, LTL, etc. still match here.
REPLY_RE_ZH = re.compile(
    r"\s*引用\s*(?P<qsender>[^\n]+?)\s*的消息[：:]\s*(?P<qtext>.+)$",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------


@dataclass
class ReplyContext:
    """Structured replacement for the free-form quote block WeChat embeds
    at the end of a reply message.

    ``quoted_sender`` is captured verbatim from the text — no alias
    resolution, no canonicalisation; that's an agent-layer concern.
    ``quoted_text_preview`` is always ≤ :data:`QUOTED_PREVIEW_MAX` chars,
    with a trailing ``…`` on truncation so consumers know the quote was
    cut.
    """

    quoted_sender: str
    quoted_text_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Mention extraction
# ---------------------------------------------------------------------------


def extract_mentions(text: str) -> list[str]:
    """Return every ``@mention`` target name found in ``text``, in order.

    Duplicates are preserved (``"@LTL @LTL"`` → ``["LTL", "LTL"]``) —
    they may carry intent (someone pinged the same user twice). Email
    addresses are rejected via negative lookbehind; see module docstring
    for the multi-word-name overmatch limitation.
    """
    if not text:
        return []
    return [m.group("name").strip() for m in MENTION_RE.finditer(text)]


# ---------------------------------------------------------------------------
# Reply extraction
# ---------------------------------------------------------------------------


def _truncate_preview(text: str) -> str:
    stripped = text.strip()
    if len(stripped) <= QUOTED_PREVIEW_MAX:
        return stripped
    return stripped[: QUOTED_PREVIEW_MAX - 1] + "…"


def extract_reply(text: str) -> ReplyContext | None:
    """Detect an appended quote block and return its structured form.

    Tries the English marker first, then the Simplified Chinese marker.
    Returns the first match, or ``None`` if neither fires.
    """
    if not text:
        return None
    for regex in (REPLY_RE, REPLY_RE_ZH):
        match = regex.search(text)
        if match is None:
            continue
        qsender = match.group("qsender").strip()
        qtext = match.group("qtext")
        return ReplyContext(
            quoted_sender=qsender,
            quoted_text_preview=_truncate_preview(qtext),
        )
    return None


# ---------------------------------------------------------------------------
# Self-mention gate
# ---------------------------------------------------------------------------


def is_self_mention(
    mentions: list[str],
    me_display_name: str,
) -> bool:
    """True iff any mention plausibly targets the logged-in account.

    Three matching modes, case-insensitive:
      1. Exact match against the full display name
         (``@Andrew NinjaLogistics`` → match).
      2. Exact match against the first whitespace-split token
         (``@Andrew`` → match).
      3. First-token-plus-continuation: mention starts with the first
         token followed by a space
         (``@Andrew Smith`` → match; the Andrew-qua-name is the signal,
         even if the second word isn't the account's actual surname).

    Partial / alias resolution (``@Andy`` ↔ Andrew) is deliberately out
    of scope — that's the agent layer's job with the SOUL.md alias
    map.
    """
    if not mentions:
        return False
    me_full = me_display_name.strip().lower()
    if not me_full:
        return False
    me_first = me_full.split()[0]
    me_first_prefix = me_first + " "
    for raw in mentions:
        m = raw.strip().lower()
        if m == me_full:
            return True
        if me_first and (m == me_first or m.startswith(me_first_prefix)):
            return True
    return False


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def enrich_message(
    text: str,
    me_display_name: str,
) -> tuple[list[str], ReplyContext | None, bool]:
    """Extract mentions + reply context + self-mention flag in one call.

    Ordering matters: the reply block is detected first, then mentions
    are extracted from the **main** portion of the text (everything
    before the quote marker). This prevents mentions inside the quoted
    body from being attributed to the current speaker — ``mentions``
    should reflect who *this* message is addressing, not who the
    quoted message addressed.
    """
    if not text:
        return [], None, False

    reply = extract_reply(text)
    if reply is not None:
        # Find the span of the quote marker and scope mention extraction
        # to everything before it. We use the same pair of regexes used
        # by extract_reply; the first match wins.
        main_text = text
        for regex in (REPLY_RE, REPLY_RE_ZH):
            match = regex.search(text)
            if match is not None:
                main_text = text[: match.start()]
                break
    else:
        main_text = text

    mentions = extract_mentions(main_text)
    self_flag = is_self_mention(mentions, me_display_name)

    if mentions or reply is not None:
        logger.debug(
            "mention_analysis: mentions=%r reply_sender=%r self=%s",
            mentions,
            reply.quoted_sender if reply else None,
            self_flag,
        )

    return mentions, reply, self_flag
