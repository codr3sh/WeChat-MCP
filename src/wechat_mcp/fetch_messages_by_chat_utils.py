from __future__ import annotations

import io
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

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
    kAXWindowRole,
)
from PIL import ImageDraw, ImageGrab

from .file_analysis import FileAttachment, enrich_file_attachment
from .image_analysis import ImageAttachment, enrich_image_attachment, is_image_message
from .logging_config import logger
from .mac_vision_ocr import OcrTextBlock, ocr_image_bytes
from .mention_analysis import ReplyContext, enrich_message
from .wechat_accessibility import (
    ax_get,
    axvalue_to_point,
    axvalue_to_size,
    get_list_center,
    get_wechat_ax_app,
    post_scroll,
    dfs,
)


# Spatial-matching tunables for picking the sender-name OCR block whose
# rendered location on screen is closest to a given chat bubble. All values
# are in screen-point coordinates.
SENDER_MATCH_X_LEFT = 60  # how far left of bubble.x the name may start
SENDER_MATCH_X_RIGHT = 300  # how far right of bubble.x the name may start
SENDER_MATCH_Y_ABOVE = 35  # how far above bubble.top we will search
# Note: real sender labels sit 5-30 px above bubble.top; quote-reply
# references from the previous message sit 40+ px above. The 35 px
# threshold cleanly separates them (was 50, which let quote refs leak).
SENDER_MATCH_Y_BELOW = 30  # how far below bubble.top we will search
# Note: WeChat renders the sender name text inside the upper portion of the
# bubble's row (the AX-reported bubble.top sits above the name's baseline),
# so we need to extend the search downward, not just upward.
SENDER_MATCH_TARGET_DY = 15  # expected y distance of name center above bubble.top

# Stage 2: ME/OTHER classification via OCR block x-position relative to the
# messages-list midline. If a bubble's in-range OCR blocks straddle the
# midline by more than this many points on each side, the row's geometry
# is ambiguous — we log a WARNING and fall back to the name-presence
# heuristic for that bubble.
SENDER_CLASSIFY_WARN_SPAN = 50

# WeChat does not render a sender-name label above the logged-in user's own
# messages, so OCR never supplies a name for ME bubbles. We assign this
# display name unconditionally to every ME bubble after classification to
# match what the user would see if they opened their own profile in WeChat.
ME_ACCOUNT_DISPLAY_NAME = "Andrew NinjaLogistics"

# X-position bucket size (in points) used to decide whether two bubbles are
# in the same sender "column" for inheritance purposes.
SENDER_X_BUCKET = 15

# Maximum number of preceding chat-bubble messages to look back when
# inheriting a sender name across consecutive same-sender messages.
SENDER_INHERIT_LOOKBACK = 8

# Maximum length (chars) of an accepted sender name. Real display names are
# short; longer OCR results almost always mean we captured message text.
SENDER_NAME_MAX_LEN = 30

# Identifier WeChat assigns to message-bubble AX elements (timestamp
# separators are also AXStaticText but carry no identifier).
_BUBBLE_IDENTIFIER = "chat_bubble_item_view"


def _verbose_debug() -> bool:
    """Gate for per-OCR-block / per-bubble DEBUG logs and overlay saves.

    Enabled when the ``WECHAT_MCP_VERBOSE_DEBUG`` env var is set to a
    truthy value. High-level one-per-fetch DEBUG lines (GEOMETRY, OCR
    batch summary, inheritance pass) always fire regardless.
    """
    return bool(os.environ.get("WECHAT_MCP_VERBOSE_DEBUG"))

# Screen-coord bbox of the WeChat window, refreshed once per fetch by
# _log_geometry_diagnostics. Used by the full-window OCR capture path and
# by the debug overlay.
_LAST_WINDOW_BBOX: tuple[int, int, int, int] | None = None

# Regexes used to reject OCR strings that are clearly timestamp separators
# bleeding into the sender-name strip rather than a real display name.
_TIMESTAMP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\d{1,2}:\d{2}(\s?(AM|PM))?$", re.IGNORECASE),
    re.compile(r"^\d{1,2}/\d{1,2}(/\d{2,4})?$"),
    re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$"),
    re.compile(r"^(Yesterday|Today)$", re.IGNORECASE),
    re.compile(r"^(昨天|今天|前天)$"),
    re.compile(r"^(星期[一二三四五六日天]|周[一二三四五六日天])$"),
)

# Stage 7: broader pattern set for identifying full timestamp separator
# *messages* in the AX message list (vs. _TIMESTAMP_PATTERNS, which is
# narrowly tuned to reject single-line OCR fragments inside the sender-
# name search rect). Includes compound forms WeChat uses for
# longer-gap separators ("Yesterday 11:38", "2026-04-20 11:15") that
# the narrower set deliberately omits.
_SEPARATOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Time only — "11:15", "9:30", "3:45 PM"
    re.compile(r"^\d{1,2}:\d{2}(\s?(AM|PM))?$", re.IGNORECASE),
    # English day-relative + time — "Yesterday 11:38", "Today 09:44"
    re.compile(
        r"^(Yesterday|Today)\s+\d{1,2}:\d{2}(\s?(AM|PM))?$", re.IGNORECASE
    ),
    # English day-relative alone — "Yesterday", "Today"
    re.compile(r"^(Yesterday|Today)$", re.IGNORECASE),
    # Chinese day-relative + optional time — "昨天 11:38", "今天", "前天 09:44"
    re.compile(r"^(昨天|今天|前天)(\s*\d{1,2}:\d{2})?$"),
    # Chinese weekday + optional time — "星期一", "周二 11:15"
    re.compile(
        r"^(星期[一二三四五六日天]|周[一二三四五六日天])(\s*\d{1,2}:\d{2})?$"
    ),
    # ISO-like date + optional time — "2026-04-20", "2026-04-20 11:15"
    re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(\s+\d{1,2}:\d{2})?$"),
    # Slash date + optional time — "4/20", "12/31/2026 11:15"
    re.compile(r"^\d{1,2}/\d{1,2}(/\d{2,4})?(\s+\d{1,2}:\d{2})?$"),
)

# Common English function words. If any appear as a whole word in an OCR
# result the result is rejected — real display names are proper nouns and
# do not contain conjunctions / prepositions / auxiliaries.
_FUNCTION_WORDS = (
    "if", "was", "the", "and", "but", "is", "are", "to", "for", "with",
    "from", "have", "has", "by", "at", "in", "on", "this", "that",
)
_FUNCTION_WORD_RE = re.compile(
    r"\b(?:" + "|".join(_FUNCTION_WORDS) + r")\b", re.IGNORECASE
)

# Sentence-level punctuation that real display names never contain.
# Quotes covered: straight double, curly double, U+201C / U+201D, full-width.
_SENTENCE_PUNCT_RE = re.compile(r'[?!"“”„«»()（）]')

# Comma or full stop wedged between words ("hello, world." / "Yes. Then").
# Allows leading/trailing periods (e.g. abbreviations) and apostrophes.
_INTRA_WORD_PUNCT_RE = re.compile(r"\w[,.]\s+\w")

# Common Chinese characters / phrases that signal conversational message
# text rather than a proper-noun display name.
_CHINESE_BAD_CHARS = frozenset("的了在和我你他请")
_CHINESE_BAD_PHRASES = ("麻烦", "谢谢")


def get_messages_list(ax_app: Any) -> Any:
    """
    Find the AX list that contains chat messages in the current WeChat window.
    """

    def is_message_list(el, role, title, identifier):
        return role == kAXListRole and (title or "") == "Messages"

    msg_list = dfs(ax_app, is_message_list)
    if msg_list is None:
        raise RuntimeError("Could not find WeChat 'Messages' list in AX tree")
    return msg_list


def capture_message_area(msg_list: Any):
    """
    Capture a screenshot of the visible message area for the given list and
    return the image together with the list origin and size.
    """
    pos_ref = ax_get(msg_list, kAXPositionAttribute)
    size_ref = ax_get(msg_list, kAXSizeAttribute)
    origin = axvalue_to_point(pos_ref)
    size = axvalue_to_size(size_ref)
    if origin is None or size is None:
        raise RuntimeError("Failed to get bounds for WeChat messages list")

    x, y = origin
    w, h = size

    bbox = (int(x), int(y), int(x + w), int(y + h))
    image = ImageGrab.grab(bbox=bbox)
    return image, origin, size


def scroll_to_bottom(msg_list: Any, center: tuple[float, float]) -> None:
    """
    Scroll the messages list to the bottom (newest messages) by repeatedly
    sending large negative scroll events until the last visible message
    stabilizes.
    """
    last_text: str | None = None
    stable = 0

    for _ in range(40):
        # Negative delta moves towards newer messages (bottom of history).
        post_scroll(center, -1000)
        time.sleep(0.05)

        children = ax_get(msg_list, kAXChildrenAttribute) or []
        texts: list[str] = []
        for child in children:
            txt = ax_get(child, kAXValueAttribute) or ax_get(child, kAXTitleAttribute)
            if txt:
                texts.append(str(txt))
        if not texts:
            continue

        new_last = texts[-1]
        if new_last == last_text:
            stable += 1
            if stable >= 3:
                break
        else:
            last_text = new_last
            stable = 0

    time.sleep(0.2)


def scroll_up_small(center: tuple[float, float]) -> None:
    """
    Scroll slightly upwards to reveal older messages.
    """
    # Positive delta scrolls towards older messages.
    post_scroll(center, 50)
    time.sleep(0.1)


def count_colored_pixels(
    image, left: float, top: float, right: float, bottom: float
) -> tuple[int, int]:
    left_i = max(0, int(left))
    top_i = max(0, int(top))
    right_i = min(image.width, int(right))
    bottom_i = min(image.height, int(bottom))
    if right_i <= left_i or bottom_i <= top_i:
        return 0, 0

    region = image.crop((left_i, top_i, right_i, bottom_i)).convert("RGB")
    pixels = region.load()

    width, height = region.size
    colored = 0
    total = width * height

    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            brightness = (r + g + b) / 3.0
            if brightness < 20:
                continue
            if brightness > 40 or (max(r, g, b) - min(r, g, b)) > 10:
                colored += 1

    return colored, total


SenderLabel = Literal["ME", "OTHER", "UNKNOWN"]


def classify_sender_for_message(
    image, list_origin, message_pos, message_size
) -> SenderLabel:
    """
    Heuristic classification of a message sender by sampling coloured pixels on
    the left/right side of the message bubble.

    DEPRECATED (Stage 2): superseded by :func:`_classify_senders_by_ocr_position`,
    which infers ME/OTHER from the x-position of the full-window OCR blocks
    that land inside each bubble's row. Kept in place for now as documented
    baseline of the prior pixel-threshold approach; its output is overwritten
    by the Stage 2 classifier in :func:`_ocr_sender_names`.
    """
    list_x, list_y = list_origin
    msg_x, msg_y = message_pos
    msg_w, msg_h = message_size

    rel_x = msg_x - list_x
    rel_y = msg_y - list_y

    band_height = min(40.0, msg_h)
    center_y = rel_y + msg_h / 2.0
    top = center_y - band_height / 2.0
    bottom = top + band_height

    margin = 5.0
    sample_width = min(100.0, msg_w / 3.0)

    left_left = rel_x + margin
    left_right = left_left + sample_width

    right_right = rel_x + msg_w - margin
    right_left = right_right - sample_width

    left_colored, left_total = count_colored_pixels(
        image, left_left, top, left_right, bottom
    )
    right_colored, right_total = count_colored_pixels(
        image, right_left, top, right_right, bottom
    )

    avg_area = (left_total + right_total) / 2.0 if (left_total + right_total) else 0.0
    min_signal = max(10.0, avg_area * 0.01)

    if left_colored < min_signal and right_colored < min_signal:
        return "UNKNOWN"

    if right_colored > left_colored * 1.5:
        return "ME"
    if left_colored > right_colored * 1.5:
        return "OTHER"
    return "UNKNOWN"


@dataclass
class ChatMessage:
    sender: SenderLabel
    text: str
    sender_name: str | None = None
    file_info: FileAttachment | None = None
    image_info: ImageAttachment | None = None
    mentions: list[str] = field(default_factory=list)
    reply_to: ReplyContext | None = None
    is_self_mention: bool = False
    # Stage 7: WeChat-display-format timestamp (e.g. "11:15", "Yesterday
    # 11:38", "2026-04-20"), populated by walking WeChat's between-group
    # timestamp separators forward through subsequent messages. Stays
    # ``None`` when the fetch contains no separators at all (no anchor
    # to propagate from).
    #
    # **Approximation caveat:** for messages preceding the first visible
    # separator in a fetch, this is back-filled with the first separator
    # value as an UPPER BOUND — the actual send time was at-or-before
    # that timestamp. The list-position ordering still reflects arrival
    # order, so callers can reason about relative sequence even when the
    # absolute time is bounded rather than exact.
    timestamp_approximate: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# A parallel "metadata" tuple stored alongside each ChatMessage during the
# scroll-merge loop. Carries information needed for OCR and inheritance but
# not surfaced in the public ChatMessage schema.
#   (point, size, identifier)
# point/size may be None if AX did not return geometry; identifier may be
# None for timestamp separators.
_BubbleMeta = tuple[
    tuple[float, float] | None,
    tuple[float, float] | None,
    str | None,
]


def _looks_like_timestamp(text: str) -> bool:
    return any(p.match(text) for p in _TIMESTAMP_PATTERNS)


def _classify_message_text(text: str) -> str:
    """Return ``"ok"`` if ``text`` looks like a real display name, otherwise
    a short reason code naming which filter rejected it.
    """
    if len(text) > SENDER_NAME_MAX_LEN:
        return "length"
    if text[0].isdigit():
        # Real display names don't start with digits. Tracking numbers
        # (34MP5136935), order IDs, SKUs, and barcodes all do — they
        # drift into the sender-name search rect from adjacent bubble
        # content or OCR-misaligned quoted-reply references.
        return "leading_digit"
    if text[0].islower():
        # Real display names are Title Case (Latin-script) or non-cased
        # CJK glyphs; a leading lowercase letter signals message body.
        return "leading_lower"
    if ":" in text or "：" in text:
        # Names never contain colons; metadata / quotes / "T:" fragments do.
        return "colon"
    if _SENTENCE_PUNCT_RE.search(text):
        return "sentence_punct"
    if _INTRA_WORD_PUNCT_RE.search(text):
        return "intra_word_punct"
    if _FUNCTION_WORD_RE.search(text):
        return "function_word"
    if any(c in _CHINESE_BAD_CHARS for c in text):
        return "chinese_char"
    if any(p in text for p in _CHINESE_BAD_PHRASES):
        return "chinese_phrase"
    return "ok"


def _looks_like_message_text(text: str) -> bool:
    """Reject OCR results that look like message body, not a display name.

    Display names are short proper nouns. Anything containing sentence
    punctuation, common English function words, or common Chinese
    conversational characters is almost certainly bleed-through from the
    bubble above the strip rather than a real sender name.
    """
    reason = _classify_message_text(text)
    if _verbose_debug():
        logger.debug("reject check: input=%r, reason=%s", text, reason)
    return reason != "ok"


def _ocr_full_window(
    window_bbox: tuple[int, int, int, int],
) -> tuple[list[OcrTextBlock], tuple[int, int], tuple[float, float]]:
    """Capture the WeChat window, run Vision OCR, and return:

      - ``blocks``         : OCR text blocks with **image-local pixel**
                             bboxes (origin at the captured image's
                             top-left, before any translation).
      - ``capture_offset`` : the screen-**point** coords of the image's
                             top-left (= ``(window_bbox[0], window_bbox[1])``).
      - ``scale``          : ``(image_pixels / screen_points)`` per axis.
                             On Retina displays :func:`ImageGrab.grab`
                             returns a 2x-sized image, so the raw OCR
                             bboxes are in pixel units while bubble
                             positions from AX are in screen-point units.
                             Callers must divide pixel coords by ``scale``
                             and add ``capture_offset`` to reach screen
                             points.

    Keeping image-local pixels on the blocks (rather than pre-translating
    them here) lets the matcher log both coordinate systems side by side
    for debugging.

    Emits a WARNING log if the window grab fails or if Vision returns no
    text blocks.
    """
    wl, wt, wr, wb = (int(v) for v in window_bbox)
    point_w = max(1, wr - wl)
    point_h = max(1, wb - wt)
    capture_offset = (wl, wt)

    try:
        img = ImageGrab.grab(bbox=window_bbox)
    except Exception as exc:  # pragma: no cover - macOS capture failure
        logger.warning(
            "Full-window capture failed for bbox=%s: %s", window_bbox, exc
        )
        return [], capture_offset, (1.0, 1.0)

    scale = (img.width / point_w, img.height / point_h)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    try:
        blocks = ocr_image_bytes(img_bytes)
    except Exception as exc:  # pragma: no cover - vision failures
        logger.warning("Full-window OCR call raised: %s", exc)
        return [], capture_offset, scale

    if not blocks:
        logger.warning(
            "Full-window OCR returned zero text blocks "
            "(window_bbox=%s, image_size=%s, scale=%s)",
            window_bbox,
            img.size,
            scale,
        )
    else:
        logger.debug(
            "Full-window OCR returned %d block(s) "
            "(window_bbox=%s, image_size=%s, scale=%.3fx / %.3fy)",
            len(blocks),
            window_bbox,
            img.size,
            scale[0],
            scale[1],
        )
    return blocks, capture_offset, scale


def _pixel_bbox_to_screen(
    pixel_bbox: tuple[int, int, int, int],
    capture_offset: tuple[int, int],
    scale: tuple[float, float],
) -> tuple[int, int, int, int]:
    """Translate an image-local pixel bbox into screen-**point** coords."""
    ox, oy = capture_offset
    sx, sy = scale
    l, t, r, b = pixel_bbox
    return (
        int(round(l / sx)) + ox,
        int(round(t / sy)) + oy,
        int(round(r / sx)) + ox,
        int(round(b / sy)) + oy,
    )


def _match_names_to_bubbles(
    messages: list[ChatMessage],
    metas: list[_BubbleMeta],
    ocr_blocks: list[OcrTextBlock],
    capture_offset: tuple[int, int],
    scale: tuple[float, float],
    msg_list_bbox: tuple[float, float, float, float],
) -> list[str | None]:
    """For each chat-bubble in ``messages``, pick the OCR block whose
    rendered screen position most plausibly labels it, and assign that
    block's text as ``sender_name``.

    Translates each OCR block's image-local pixel bbox into screen points
    using ``capture_offset`` and ``scale`` before comparing against the
    bubble's (screen-point) search rect. Returns a parallel list of the
    names chosen (``None`` for non-bubble items and unmatched bubbles).
    """
    ml_l, ml_t, ml_r, ml_b = msg_list_bbox

    # Pre-filter: keep only OCR blocks whose **screen** center is inside
    # the messages list bbox (drops title bar / footer chrome) and that
    # survive the semantic name filters (drops timestamps + body text).
    candidates: list[
        tuple[
            OcrTextBlock,
            str,
            tuple[int, int, int, int],  # screen-point bbox
            tuple[float, float],  # screen-point center
        ]
    ] = []
    for block in ocr_blocks:
        screen_bbox = _pixel_bbox_to_screen(block.bbox, capture_offset, scale)
        cx = (screen_bbox[0] + screen_bbox[2]) / 2.0
        cy = (screen_bbox[1] + screen_bbox[3]) / 2.0
        if not (ml_l <= cx <= ml_r and ml_t <= cy <= ml_b):
            continue
        cleaned = block.text.strip().strip("·•:").strip()
        if not cleaned:
            continue
        if _looks_like_timestamp(cleaned):
            continue
        if _looks_like_message_text(cleaned):
            continue
        candidates.append((block, cleaned, screen_bbox, (cx, cy)))

    matched_count = 0
    unmatched_count = 0

    logger.debug(
        "name matching: %d total OCR blocks, %d candidates after filters "
        "(capture_offset=%s, scale=%s)",
        len(ocr_blocks),
        len(candidates),
        capture_offset,
        scale,
    )
    if _verbose_debug():
        for block, cleaned, screen_bbox, (cx, cy) in candidates:
            logger.debug(
                "  candidate text=%r bbox_image_local=%s bbox_screen_translated=%s "
                "center_screen=(%.0f, %.0f)",
                cleaned,
                block.bbox,
                screen_bbox,
                cx,
                cy,
            )

    chosen: list[str | None] = [None] * len(messages)
    debug_logged_failure = False

    for i, (msg, (point, _size, identifier)) in enumerate(zip(messages, metas)):
        if identifier != _BUBBLE_IDENTIFIER or point is None:
            continue
        bx, by = point
        search_left = bx - SENDER_MATCH_X_LEFT
        search_right = bx + SENDER_MATCH_X_RIGHT
        search_top = by - SENDER_MATCH_Y_ABOVE
        search_bottom = by + SENDER_MATCH_Y_BELOW
        target_y = by - SENDER_MATCH_TARGET_DY

        best: tuple[OcrTextBlock, str] | None = None
        best_cost: tuple[float, float] | None = None
        for block, cleaned, _screen_bbox, (cx, cy) in candidates:
            if not (
                search_left <= cx <= search_right
                and search_top <= cy <= search_bottom
            ):
                continue
            cost = (abs(cy - target_y), abs(cx - bx))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best = (block, cleaned)

        if best is not None:
            msg.sender_name = best[1]
            chosen[i] = best[1]
            matched_count += 1
            if _verbose_debug():
                logger.debug(
                    "matched bubble at screen=(%.0f, %.0f) -> %r (cost=%s)",
                    bx,
                    by,
                    best[1],
                    best_cost,
                )
        else:
            unmatched_count += 1
            if _verbose_debug():
                logger.debug(
                    "no name match for bubble at screen=(%.0f, %.0f) "
                    "search_rect_screen=(%.0f, %.0f, %.0f, %.0f)",
                    bx,
                    by,
                    search_left,
                    search_top,
                    search_right,
                    search_bottom,
                )
                if not debug_logged_failure and candidates:
                    # For the first unmatched bubble, show the full per-
                    # candidate geometry so the user can eyeball whether
                    # the translation is correct.
                    for block, cleaned, screen_bbox, (cx, cy) in candidates:
                        inside = (
                            search_left <= cx <= search_right
                            and search_top <= cy <= search_bottom
                        )
                        logger.debug(
                            "  matching bubble screen=(%.0f, %.0f), "
                            "search rect screen=(%.0f, %.0f, %.0f, %.0f), "
                            "block %r bbox_image_local=%s "
                            "bbox_screen_translated=%s center_screen=(%.0f, %.0f), "
                            "inside_rect=%s",
                            bx,
                            by,
                            search_left,
                            search_top,
                            search_right,
                            search_bottom,
                            cleaned,
                            block.bbox,
                            screen_bbox,
                            cx,
                            cy,
                            inside,
                        )
                    debug_logged_failure = True

    logger.debug(
        "name matching: matched=%d, unmatched=%d", matched_count, unmatched_count
    )

    return chosen


def _classify_senders_by_ocr_position(
    messages: list[ChatMessage],
    metas: list[_BubbleMeta],
    ocr_blocks: list[OcrTextBlock],
    capture_offset: tuple[int, int],
    scale: tuple[float, float],
    msg_list_bbox: tuple[float, float, float, float],
) -> None:
    """Populate ``ChatMessage.sender`` (ME / OTHER / UNKNOWN) by comparing
    the mean x-position of OCR blocks inside each bubble's y-row against
    the messages-list midline.

    Primary signal: OCR text blocks are rendered inside the bubble's
    visible rectangle, so their aggregate x-position reliably reflects
    bubble alignment regardless of the AX-reported bubble-row width (which
    always spans the full messages-list width and is therefore useless for
    this purpose on its own).

    Fallback for bubbles with no OCR blocks in range (scrolled off the
    viewport, or an image/file placeholder with no recognisable text):
    presence of a ``sender_name`` implies OTHER (WeChat never labels the
    user's own messages); absence leaves ``UNKNOWN``.
    """
    ml_l, ml_t, ml_r, ml_b = msg_list_bbox
    midline_x = (ml_l + ml_r) / 2.0

    # Translate every OCR block's center to screen coords once.
    block_centers: list[tuple[float, float]] = []
    for block in ocr_blocks:
        sbox = _pixel_bbox_to_screen(block.bbox, capture_offset, scale)
        block_centers.append(
            ((sbox[0] + sbox[2]) / 2.0, (sbox[1] + sbox[3]) / 2.0)
        )

    me_count = 0
    other_count = 0
    unknown_count = 0

    for i, (msg, (point, size, identifier)) in enumerate(zip(messages, metas)):
        if identifier != _BUBBLE_IDENTIFIER:
            continue
        if point is None or size is None:
            msg.sender = (
                "OTHER" if msg.sender_name else "UNKNOWN"
            )
            if msg.sender == "OTHER":
                other_count += 1
            else:
                unknown_count += 1
            continue

        bubble_y_top = point[1]
        bubble_y_bottom = point[1] + size[1]

        # Clamp y_bottom to the next bubble's top to stop tall rows from
        # reaching down into the next message's OCR content.
        for j in range(i + 1, len(metas)):
            next_point, _next_size, next_ident = metas[j]
            if next_ident == _BUBBLE_IDENTIFIER and next_point is not None:
                if next_point[1] > bubble_y_top:
                    bubble_y_bottom = min(bubble_y_bottom, next_point[1])
                break

        in_range_xs: list[float] = []
        for cx, cy in block_centers:
            if not (ml_l <= cx <= ml_r):
                continue
            if bubble_y_top <= cy <= bubble_y_bottom:
                in_range_xs.append(cx)

        if in_range_xs:
            min_x = min(in_range_xs)
            max_x = max(in_range_xs)
            straddles = (
                max_x > midline_x + SENDER_CLASSIFY_WARN_SPAN
                and min_x < midline_x - SENDER_CLASSIFY_WARN_SPAN
            )
            if straddles:
                logger.warning(
                    "sender classification: bubble at screen=(%.0f, %.0f) has "
                    "OCR blocks straddling the midline (min_x=%.0f, max_x=%.0f, "
                    "midline=%.0f) — falling back to name-presence heuristic",
                    point[0],
                    point[1],
                    min_x,
                    max_x,
                    midline_x,
                )
                msg.sender = "OTHER" if msg.sender_name else "UNKNOWN"
            else:
                mean_x = sum(in_range_xs) / len(in_range_xs)
                msg.sender = "OTHER" if mean_x < midline_x else "ME"
                if _verbose_debug():
                    logger.debug(
                        "sender classification: bubble at screen=(%.0f, %.0f) "
                        "mean_x=%.0f midline=%.0f -> %s (n_blocks=%d)",
                        point[0],
                        point[1],
                        mean_x,
                        midline_x,
                        msg.sender,
                        len(in_range_xs),
                    )
        else:
            msg.sender = "OTHER" if msg.sender_name else "UNKNOWN"

        if msg.sender == "ME":
            me_count += 1
        elif msg.sender == "OTHER":
            other_count += 1
        else:
            unknown_count += 1

    # WeChat does not render a sender-name label above the user's own
    # messages, so any sender_name on a ME bubble was either inherited
    # incorrectly from an adjacent OTHER bubble (the AX tree reports the
    # same bubble.x for both columns, defeating x-bucket isolation) or
    # spatially mis-matched to a left-side OCR block. Overwrite to the
    # logged-in account's display name.
    for msg in messages:
        if msg.sender == "ME":
            msg.sender_name = ME_ACCOUNT_DISPLAY_NAME

    total = me_count + other_count + unknown_count
    logger.debug(
        "sender classification: ME=%d OTHER=%d UNKNOWN=%d (of %d bubbles)",
        me_count,
        other_count,
        unknown_count,
        total,
    )


def _save_debug_overlay(
    window_bbox: tuple[int, int, int, int],
    ocr_blocks: list[OcrTextBlock],
    capture_offset: tuple[int, int],
    scale: tuple[float, float],
    messages: list[ChatMessage],
    metas: list[_BubbleMeta],
    chosen_names: list[str | None],
    msg_list_bbox: tuple[float, float, float, float],
    out_path: str = "/tmp/wechat_full.png",
) -> None:
    """Save the WeChat window screenshot annotated with:

    - **Green** rectangle around the messages-list bbox (chrome-exclusion
      boundary used by the matcher).
    - **Blue** rectangles around every OCR text block's bbox.
    - **Yellow** rectangles around each bubble's name-search region.
    - **Red** text label at each bubble's left edge with the chosen name
      (or ``?`` if no match).

    Bubble and msg-list bboxes are in **screen points**; OCR block bboxes
    are in **image-local pixels**. The captured image is at ``scale``x,
    so we multiply point-space coords by ``scale`` before drawing on it.
    """
    try:
        img = ImageGrab.grab(bbox=window_bbox)
    except Exception as exc:  # pragma: no cover - debug-only path
        logger.debug("DEBUG OVERLAY: window grab failed: %s", exc)
        return

    wl, wt = int(window_bbox[0]), int(window_bbox[1])
    sx, sy = scale
    draw = ImageDraw.Draw(img)

    def _points_to_pixels(
        left: float, top: float, right: float, bottom: float
    ) -> tuple[int, int, int, int]:
        return (
            int((left - wl) * sx),
            int((top - wt) * sy),
            int((right - wl) * sx),
            int((bottom - wt) * sy),
        )

    # Green: messages-list bbox (in screen points).
    ml_l, ml_t, ml_r, ml_b = msg_list_bbox
    draw.rectangle(
        _points_to_pixels(ml_l, ml_t, ml_r, ml_b), outline=(0, 200, 0), width=2
    )

    # Blue: every OCR block (already in image-local pixels — draw directly).
    for block in ocr_blocks:
        draw.rectangle(block.bbox, outline=(0, 128, 255), width=1)

    # Yellow search rects + red chosen-name labels for each bubble.
    for i, (msg, (point, _size, identifier)) in enumerate(zip(messages, metas)):
        if identifier != _BUBBLE_IDENTIFIER or point is None:
            continue
        bx, by = point
        draw.rectangle(
            _points_to_pixels(
                bx - SENDER_MATCH_X_LEFT,
                by - SENDER_MATCH_Y_ABOVE,
                bx + SENDER_MATCH_X_RIGHT,
                by + SENDER_MATCH_Y_BELOW,
            ),
            outline=(255, 200, 0),
            width=1,
        )
        label = chosen_names[i] if chosen_names[i] else "?"
        draw.text(
            (int((bx - wl) * sx) + 4, int((by - wt) * sy) + 2),
            str(label),
            fill=(255, 0, 0),
        )

    try:
        img.save(out_path, format="PNG")
        logger.debug(
            "DEBUG OVERLAY saved %s (window_bbox=%s, capture_offset=%s, "
            "scale=%s, ocr_blocks=%d)",
            out_path,
            window_bbox,
            capture_offset,
            scale,
            len(ocr_blocks),
        )
    except Exception as exc:  # pragma: no cover - debug-only path
        logger.debug("DEBUG OVERLAY save failed: %s", exc)


def _ocr_sender_names(
    messages: list[ChatMessage],
    metas: list[_BubbleMeta],
    window_bbox: tuple[int, int, int, int] | None,
    msg_list_bbox: tuple[float, float, float, float] | None,
    *,
    enabled: bool = True,
    batch_label: str = "unspecified",
) -> None:
    """Populate ``sender_name`` on each chat-bubble message by:

      1. Capturing the full WeChat window.
      2. Running Vision OCR once on that capture.
      3. Spatially matching each OCR block back to the bubble it labels.

    When ``enabled`` is ``False``, this function is a no-op. We use that
    for ``new_older`` batches revealed by scrolling — their sender names
    are filled in by :func:`_inherit_sender_names` instead, since they
    correspond to messages whose labels were rendered at a different
    scroll position and therefore are no longer visible in the window we
    would capture now.
    """
    bubble_count = sum(1 for (_p, _s, ident) in metas if ident == _BUBBLE_IDENTIFIER)
    logger.debug(
        "OCR batch enabled=%s, message_count=%d, bubble_count=%d, "
        "scroll_batch=%s",
        enabled,
        len(messages),
        bubble_count,
        batch_label,
    )
    if not enabled:
        return

    if window_bbox is None or msg_list_bbox is None:
        logger.warning(
            "OCR batch skipped: missing window_bbox=%s or msg_list_bbox=%s",
            window_bbox,
            msg_list_bbox,
        )
        return

    ocr_blocks, capture_offset, scale = _ocr_full_window(window_bbox)
    chosen = _match_names_to_bubbles(
        messages, metas, ocr_blocks, capture_offset, scale, msg_list_bbox
    )
    _classify_senders_by_ocr_position(
        messages, metas, ocr_blocks, capture_offset, scale, msg_list_bbox
    )
    if _verbose_debug():
        _save_debug_overlay(
            window_bbox,
            ocr_blocks,
            capture_offset,
            scale,
            messages,
            metas,
            chosen,
            msg_list_bbox,
        )


def _inherit_sender_names(
    messages: list[ChatMessage],
    metas: list[_BubbleMeta],
) -> None:
    """Fill ``sender_name`` for messages that lack one by inheriting from
    nearby same-x-column bubbles.

    Two passes:
      1. **Forward**  — for each gap, look back at previous chat-bubble
         messages in the same x-bucket. Covers the common case where WeChat
         renders the sender name only above the head of a run of messages.
      2. **Backward** — for any remaining gaps, look forward at later
         chat-bubble messages in the same x-bucket. Best-effort attempt to
         label older messages from earlier scroll iterations whose sender-
         name strips were skipped at OCR time. May mislabel if a different
         sender later occupies the same column; that risk is accepted.

    Both passes use the :data:`SENDER_INHERIT_LOOKBACK` budget and stop
    early at the first column change.
    """
    n = len(messages)

    bubble_indices = [
        i for i, (_p, _s, ident) in enumerate(metas) if ident == _BUBBLE_IDENTIFIER
    ]
    nulls_before = sum(1 for i in bubble_indices if messages[i].sender_name is None)

    # Per-direction fill counters keyed by "source_sender→recipient_sender",
    # logged once at the end of both passes for debug visibility.
    fill_counts = {"ME→ME": 0, "OTHER→OTHER": 0, "OTHER→UNKNOWN": 0}

    def _allowed_source(recipient_sender: SenderLabel, source_sender: SenderLabel) -> bool:
        """Stage 2 inheritance gate (Option B):

          - ME  recipient: only ME source
          - OTHER recipient: only OTHER source
          - UNKNOWN recipient: only OTHER source (never ME, never UNKNOWN)

        AX reports identical bubble.x for ME and OTHER rows on this WeChat
        build, so x-bucket alone cannot prevent cross-column leakage;
        sender equality is the authoritative boundary. UNKNOWN→OTHER is
        the one asymmetric exception, restoring inheritance for scroll-
        batch bubbles that the Stage 2 classifier could not see.
        """
        if recipient_sender == "ME":
            return source_sender == "ME"
        if recipient_sender == "OTHER":
            return source_sender == "OTHER"
        if recipient_sender == "UNKNOWN":
            return source_sender == "OTHER"
        return False

    def _try_inherit(i: int, step: int) -> None:
        msg = messages[i]
        point, _size, identifier = metas[i]
        if (
            identifier != _BUBBLE_IDENTIFIER
            or msg.sender_name is not None
            or point is None
        ):
            return
        my_sender = msg.sender
        x_bucket = round(point[0] / SENDER_X_BUCKET)
        considered = 0
        j = i + step
        while 0 <= j < n:
            other_point, _other_size, other_ident = metas[j]
            if other_ident != _BUBBLE_IDENTIFIER:
                j += step
                continue
            # Skip bubbles whose sender classification is not an allowed
            # source for this recipient. Skip rather than stop so that we
            # can still reach a permitted ancestor across an interruption.
            if not _allowed_source(my_sender, messages[j].sender):
                j += step
                continue
            if other_point is None:
                considered += 1
                if considered >= SENDER_INHERIT_LOOKBACK:
                    return
                j += step
                continue
            other_bucket = round(other_point[0] / SENDER_X_BUCKET)
            if other_bucket != x_bucket:
                return
            if messages[j].sender_name is not None:
                msg.sender_name = messages[j].sender_name
                src = messages[j].sender
                key = f"{src}→{my_sender}"
                if key in fill_counts:
                    fill_counts[key] += 1
                return
            considered += 1
            if considered >= SENDER_INHERIT_LOOKBACK:
                return
            j += step

    for i in range(n):
        _try_inherit(i, -1)
    for i in range(n - 1, -1, -1):
        _try_inherit(i, +1)

    nulls_after = sum(1 for i in bubble_indices if messages[i].sender_name is None)
    logger.debug(
        "inheritance pass complete, filled=%d of %d previously-null bubble messages "
        "(remaining null=%d)",
        nulls_before - nulls_after,
        nulls_before,
        nulls_after,
    )
    logger.debug(
        "inheritance: ME→ME=%d, OTHER→OTHER=%d, OTHER→UNKNOWN=%d, filled=%d of %d",
        fill_counts["ME→ME"],
        fill_counts["OTHER→OTHER"],
        fill_counts["OTHER→UNKNOWN"],
        sum(fill_counts.values()),
        nulls_before,
    )


def _is_timestamp_separator(text: str) -> bool:
    """True iff ``text`` looks like one of WeChat's between-group
    timestamp separators (broader than :func:`_looks_like_timestamp`,
    which is intentionally narrower for OCR filtering — see comments
    on :data:`_SEPARATOR_PATTERNS`).
    """
    if not text:
        return False
    return any(p.match(text) for p in _SEPARATOR_PATTERNS)


def _is_separator_message(msg: ChatMessage) -> bool:
    """True iff this :class:`ChatMessage` is a WeChat timestamp separator
    rather than a real chat bubble.

    Triple-conjunction safety net so that a real message whose body
    text happens to be a timestamp string ("11:15", say) doesn't get
    misclassified as a separator: a real bubble would have its
    ``sender`` set to ME/OTHER and ``sender_name`` populated by Stage 1
    OCR, both of which a true separator lacks.
    """
    return (
        msg.sender == "UNKNOWN"
        and msg.sender_name is None
        and _is_timestamp_separator(msg.text.strip())
    )


def _attach_message_timestamps(messages: list[ChatMessage]) -> None:
    """Populate ``timestamp_approximate`` on every message via two passes
    over ``messages`` (in arrival order).

    1. **Forward fill**: walk in order; whenever we hit a separator,
       remember its text; assign it to every subsequent non-separator
       message until the next separator appears. Separator messages
       receive their own text.
    2. **Backward fill**: any messages still ``None`` after the forward
       pass (i.e. the head of the list before the first separator)
       inherit the *first* separator's text. This is an upper-bound
       approximation — those messages were sent at-or-before that
       time. List position still preserves arrival order.

    No-separator fetches leave every message with ``timestamp_approximate
    = None`` (no anchor to propagate from).
    """
    # Pass 1: forward fill. Track the most recent separator's text.
    current_ts: str | None = None
    forward_fills = 0
    separators_seen = 0
    for msg in messages:
        if _is_separator_message(msg):
            current_ts = msg.text.strip()
            msg.timestamp_approximate = current_ts
            separators_seen += 1
            continue
        if current_ts is not None:
            msg.timestamp_approximate = current_ts
            forward_fills += 1

    # Pass 2: backward fill from the first separator we observed.
    first_separator_ts: str | None = None
    for msg in messages:
        if _is_separator_message(msg):
            first_separator_ts = msg.text.strip()
            break

    backward_fills = 0
    if first_separator_ts is not None:
        for msg in messages:
            if msg.timestamp_approximate is None:
                msg.timestamp_approximate = first_separator_ts
                backward_fills += 1

    logger.debug(
        "timestamps: %d separator(s) seen, %d forward-fill(s), "
        "%d backward-fill(s)",
        separators_seen,
        forward_fills,
        backward_fills,
    )


def _log_geometry_diagnostics(ax_app: Any, msg_list: Any) -> None:
    """One-shot diagnostic dump of the AX geometry around the messages list.

    Logs the WeChat window's position/size, the messages list's
    position/size, and the chain of intermediate parent elements with
    their own positions/sizes, so we can reason about which coordinate
    space WeChat is reporting bubble positions in.
    """
    def _pos(el: Any) -> tuple[float, float] | None:
        return axvalue_to_point(ax_get(el, kAXPositionAttribute))

    def _size(el: Any) -> tuple[float, float] | None:
        return axvalue_to_size(ax_get(el, kAXSizeAttribute))

    def _role(el: Any) -> str:
        r = ax_get(el, kAXRoleAttribute)
        return str(r) if isinstance(r, str) else "<no-role>"

    def _ident(el: Any) -> str:
        i = ax_get(el, kAXIdentifierAttribute)
        return str(i) if isinstance(i, str) else ""

    # Walk parents from msg_list up to the window (or until the chain
    # terminates).
    chain: list[str] = []
    el = msg_list
    window_pos: tuple[float, float] | None = None
    window_size: tuple[float, float] | None = None
    for _ in range(20):
        chain.append(
            f"{_role(el)}(id={_ident(el)!r}, pos={_pos(el)}, size={_size(el)})"
        )
        if _role(el) == kAXWindowRole:
            window_pos = _pos(el)
            window_size = _size(el)
            break
        parent = ax_get(el, kAXParentAttribute)
        if parent is None:
            break
        el = parent

    msg_list_pos = _pos(msg_list)
    msg_list_size = _size(msg_list)
    logger.debug(
        "GEOMETRY: window_pos=%s, window_size=%s, msg_list_pos=%s, "
        "msg_list_size=%s",
        window_pos,
        window_size,
        msg_list_pos,
        msg_list_size,
    )

    # Stash the window bbox so the one-shot debug image dump can capture
    # an annotated screenshot of just the WeChat window.
    global _LAST_WINDOW_BBOX
    if window_pos is not None and window_size is not None:
        _LAST_WINDOW_BBOX = (
            int(window_pos[0]),
            int(window_pos[1]),
            int(window_pos[0] + window_size[0]),
            int(window_pos[1] + window_size[1]),
        )
    else:
        _LAST_WINDOW_BBOX = None
    logger.debug("GEOMETRY parent_chain (msg_list -> window): %s", chain)

    # Inspect the first chat-bubble child to compare its raw position with
    # the messages list's reported bounds.
    children = ax_get(msg_list, kAXChildrenAttribute) or []
    for child in children:
        if ax_get(child, kAXIdentifierAttribute) != _BUBBLE_IDENTIFIER:
            continue
        bubble_pos = _pos(child)
        bubble_size = _size(child)
        text = ax_get(child, kAXValueAttribute) or ax_get(child, kAXTitleAttribute)
        delta: tuple[float, float] | None = None
        if bubble_pos is not None and msg_list_pos is not None:
            delta = (
                bubble_pos[0] - msg_list_pos[0],
                bubble_pos[1] - msg_list_pos[1],
            )
        logger.debug(
            "GEOMETRY first_bubble: text=%r, raw_pos=%s, raw_size=%s, "
            "(bubble_pos - msg_list_pos)=%s",
            (str(text)[:40] + "...") if text and len(str(text)) > 40 else text,
            bubble_pos,
            bubble_size,
            delta,
        )
        break
    else:
        logger.debug("GEOMETRY first_bubble: no chat_bubble_item_view found")


def fetch_recent_messages(
    last_n: int = 100, max_scrolls: int | None = None
) -> list[ChatMessage]:
    """
    Fetch the true last N messages from the currently open chat, even
    when the history spans multiple screens.

    Uses a scrolling strategy that involves:
    - Scrolls to the bottom of the chat history.
    - Repeatedly scrolls upwards in small steps.
    - At each position, captures a screenshot of the message area and
      collects all visible messages plus their positions/sizes.
    - Classifies each message as ME/OTHER/UNKNOWN using the same
      screenshot-based heuristic as before.
    - Merges newly revealed older messages at the front of the list by
      aligning on the oldest already-known message text.
    """
    ax_app = get_wechat_ax_app()
    msg_list = get_messages_list(ax_app)
    center = get_list_center(msg_list)
    scroll_to_bottom(msg_list, center)

    _log_geometry_diagnostics(ax_app, msg_list)

    messages: list[ChatMessage] = []
    metas: list[_BubbleMeta] = []
    scrolls = 0
    no_new_counter = 0

    while True:
        image, list_origin, list_size = capture_message_area(msg_list)
        msg_list_bbox = (
            list_origin[0],
            list_origin[1],
            list_origin[0] + list_size[0],
            list_origin[1] + list_size[1],
        )

        children = ax_get(msg_list, kAXChildrenAttribute) or []
        visible: list[ChatMessage] = []
        visible_metas: list[_BubbleMeta] = []

        for child in children:
            text = ax_get(child, kAXValueAttribute) or ax_get(child, kAXTitleAttribute)
            if not text:
                continue

            identifier = ax_get(child, kAXIdentifierAttribute)
            ident_str: str | None = identifier if isinstance(identifier, str) else None

            pos_ref = ax_get(child, kAXPositionAttribute)
            size_ref = ax_get(child, kAXSizeAttribute)
            point = axvalue_to_point(pos_ref)
            size = axvalue_to_size(size_ref)
            if point is None or size is None:
                sender: SenderLabel = "UNKNOWN"
            else:
                sender = classify_sender_for_message(image, list_origin, point, size)

            visible.append(ChatMessage(sender=sender, text=str(text)))
            visible_metas.append((point, size, ident_str))

        if not visible:
            break

        if not messages:
            # First batch (current screen, scrolled to bottom): capture the
            # full window and spatially match OCR blocks to these bubbles.
            _ocr_sender_names(
                visible,
                visible_metas,
                _LAST_WINDOW_BBOX,
                msg_list_bbox,
                enabled=True,
                batch_label="first",
            )
            messages = visible
            metas = visible_metas
        else:
            # Align on the oldest already-known message using its text as anchor.
            anchor_text = messages[0].text
            idx: int | None = None
            for i, msg in enumerate(visible):
                if msg.text == anchor_text:
                    idx = i
                    break

            if idx is None:
                new_older = visible
                new_older_metas = visible_metas
            else:
                new_older = visible[:idx]
                new_older_metas = visible_metas[:idx]

            if new_older:
                # Older messages revealed by scrolling up: their sender
                # labels were rendered at a different scroll position and
                # are no longer visible in the window we would capture now.
                # Skip OCR; the backward inheritance pass fills them in.
                _ocr_sender_names(
                    new_older,
                    new_older_metas,
                    _LAST_WINDOW_BBOX,
                    msg_list_bbox,
                    enabled=False,
                    batch_label="scroll_older",
                )
                messages = new_older + messages
                metas = new_older_metas + metas
                no_new_counter = 0
            else:
                no_new_counter += 1
                if no_new_counter >= 5:
                    break

        if len(messages) >= last_n:
            break

        scroll_up_small(center)

        scrolls += 1
        if max_scrolls is not None and scrolls >= max_scrolls:
            break

    if len(messages) > last_n:
        messages = messages[-last_n:]
        metas = metas[-last_n:]

    # Inherit sender names across runs of consecutive same-sender bubbles.
    _inherit_sender_names(messages, metas)

    # Stage 3: detect file-attachment messages, resolve them to WeChat's
    # on-disk copy, and (when WECHAT_MCP_FILE_ANALYSIS_ENABLED=1) fetch a
    # content summary via Claude. Non-file messages are untouched.
    file_detected = 0
    for msg in messages:
        attachment = enrich_file_attachment(msg.text)
        if attachment is not None:
            msg.file_info = attachment
            file_detected += 1
    if file_detected:
        logger.debug(
            "Stage 3: processed %d file-attachment message(s)", file_detected
        )

    # Stage 4: detect image-placeholder messages ("Image") and, when
    # WECHAT_MCP_IMAGE_ANALYSIS_ENABLED=1, screenshot the bubble rectangle
    # and ask Claude Vision to describe it. Bbox is populated even when
    # analysis is disabled so downstream consumers know which bubble an
    # image occupies on screen.
    image_detected = 0
    for msg, (point, size, ident) in zip(messages, metas):
        if ident != _BUBBLE_IDENTIFIER or not is_image_message(msg.text):
            continue
        msg.image_info = enrich_image_attachment(point, size)
        image_detected += 1
    if image_detected:
        logger.debug(
            "Stage 4: processed %d image message(s)", image_detected
        )

    # Stage 5: pure-text extraction of @mentions and quote-reply context.
    # Zero cost, always on. Reply detection runs first so mentions in a
    # quoted body are not mis-attributed to the current speaker.
    mention_count = 0
    reply_count = 0
    self_mention_count = 0
    for msg in messages:
        mentions, reply, self_flag = enrich_message(
            msg.text, ME_ACCOUNT_DISPLAY_NAME
        )
        msg.mentions = mentions
        msg.reply_to = reply
        msg.is_self_mention = self_flag
        if mentions:
            mention_count += 1
        if reply is not None:
            reply_count += 1
        if self_flag:
            self_mention_count += 1
    logger.debug(
        "Stage 5: %d message(s) with mentions, %d with reply, "
        "%d self-mentions",
        mention_count,
        reply_count,
        self_mention_count,
    )

    # Stage 7: attach approximate timestamps via WeChat's between-group
    # timestamp separators. Runs LAST in the enrichment chain because the
    # separator-detection predicate depends on Stage 1's sender_name and
    # Stage 2's sender field — running earlier would misclassify some
    # bubbles as separators (or vice-versa) before classification was
    # complete.
    _attach_message_timestamps(messages)

    logger.info(
        "Fetched %d messages from current chat (requested last_n=%d)",
        len(messages),
        last_n,
    )
    return messages
