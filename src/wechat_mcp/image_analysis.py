"""Image-attachment detection, bubble-rect screenshot, and Claude Vision
analysis.

When a WeChat message arrives as an image, the AX tree exposes it only
as a ``chat_bubble_item_view`` element whose ``kAXValueAttribute`` /
``kAXTitleAttribute`` equals the placeholder text ``"Image"`` — there
is no file reference, no URL, no alt text. WeChat's underlying file is
an encrypted ``.dat`` blob we can't decrypt (ADR 006 scope).

Our only path to the image content is a visual screenshot of the bubble
as WeChat Desktop is rendering it. Stage 4 captures that rectangle and
sends it to Claude Vision for an operations-log summary.

Trade-offs, documented per ADR 006:

- Resolution is bounded by how large WeChat chooses to display the
  image (typically 300-500 points wide). Fine print, small barcodes,
  and microscopic label text may not be readable.
- Only English-locale WeChat is currently recognised — the placeholder
  text ``"Image"`` is matched exactly. Chinese-locale ``"图片"`` is a
  trivial future addition but not enabled without evidence.
- No caching in Stage 4. A content-hash cache (hash of the captured
  PNG bytes) is a plausible Stage 4b addition if cost becomes an issue.
"""

from __future__ import annotations

import base64
import io
import os
from dataclasses import asdict, dataclass
from typing import Any

from PIL import ImageGrab

from .logging_config import logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# WeChat Desktop (English locale) renders an image-only message as a
# chat_bubble_item_view whose title equals this string exactly.
IMAGE_PLACEHOLDER_TEXTS: frozenset[str] = frozenset({"Image"})

# Below this on either axis the capture is not worth sending — typically
# means the bubble is off-screen, collapsed, or a degenerate AX report.
IMAGE_MIN_DIMENSION = 100

# Minimum fraction of the full bubble rectangle that must remain visible
# after clamping to the primary screen for us to bother capturing.
# Shipping labels typically carry key info (addresses, tracking numbers)
# near the bottom, so a bubble with only the lower third visible is
# still operationally useful — we proceed if at least 30% remains.
IMAGE_MIN_VISIBLE_RATIO = 0.3

_DEFAULT_IMAGE_MODEL = "claude-sonnet-4-6"

_ANALYSIS_PROMPT = (
    "Describe what's visible in this image for an ecommerce 3PL "
    "operations log. Include: visible shipping label details (courier, "
    "tracking numbers, addresses), product identifiers (SKUs, barcodes, "
    "brand names), package condition (damage, seal integrity), and any "
    "quantities or order references you can read. Keep to 2-3 sentences. "
    "Describe only what's visibly present; omit anything unreadable."
)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------


@dataclass
class ImageAttachment:
    """Structured representation of a WeChat image message.

    ``bubble_bbox`` is the screen-point rectangle ``(left, top, right,
    bottom)`` we attempted to capture. Always populated — even when
    analysis failed — so downstream consumers can reason about what
    was on screen. ``analysis`` holds Claude's description when the
    call succeeded; ``error`` holds a short human-readable reason
    otherwise. Exactly one of the two should be non-None per successful
    invocation; both may be None when analysis is disabled.
    """

    bubble_bbox: tuple[int, int, int, int]
    analysis: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def is_image_message(text: str) -> bool:
    """Exact-match gate for the ``"Image"`` placeholder.

    Exact-match (not substring) is deliberate — ``"[Image]"`` and
    ``"I sent an image"`` and ``"Image description below"`` are all
    regular user messages that must not trigger Stage 4.
    """
    if not text:
        return False
    return text.strip() in IMAGE_PLACEHOLDER_TEXTS


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _image_analysis_enabled() -> bool:
    return bool(os.environ.get("WECHAT_MCP_IMAGE_ANALYSIS_ENABLED"))


def _image_model() -> str:
    return (
        os.environ.get("WECHAT_MCP_IMAGE_MODEL", _DEFAULT_IMAGE_MODEL).strip()
        or _DEFAULT_IMAGE_MODEL
    )


# ---------------------------------------------------------------------------
# Bbox + capture
# ---------------------------------------------------------------------------


def _compute_bubble_bbox(
    bubble_pos: tuple[float, float],
    bubble_size: tuple[float, float],
) -> tuple[int, int, int, int]:
    """Strategy A: the full AX-reported row rectangle, no cropping.

    AX bubble coordinates on this WeChat build are screen-point
    absolute and identical between ME and OTHER columns — the row
    width is the full messages-list width for both. A tighter crop
    (skipping avatar, quote-reply gutter) would require hardcoded
    offsets that drift across WeChat redesigns; the extra whitespace
    in a full-row capture is trivial for Claude Vision to ignore.
    """
    bx, by = bubble_pos
    bw, bh = bubble_size
    left = int(bx)
    top = int(by)
    right = int(bx + bw)
    bottom = int(by + bh)
    return (left, top, right, bottom)


def _get_primary_screen_size() -> tuple[int, int] | None:
    """Return the primary display's ``(width, height)`` in screen points,
    or ``None`` if AppKit isn't importable / returns nothing.

    Used to clamp the intended bubble rect against the visible display
    when a bubble has partially scrolled off-screen (AX reports the
    bubble's geometric position regardless of viewport visibility).
    """
    try:
        import AppKit  # type: ignore[import-not-found]

        main = AppKit.NSScreen.mainScreen()
        if main is None:
            return None
        frame = main.frame()
        return (int(frame.size.width), int(frame.size.height))
    except Exception:  # pragma: no cover - defensive
        return None


def _clamp_to_screen(
    bbox: tuple[int, int, int, int],
    screen_size: tuple[int, int] | None,
) -> tuple[int, int, int, int]:
    """Intersect ``bbox`` with the primary display's rect.

    If ``screen_size`` is ``None`` (AppKit missing), we fall back to
    clamping only negative coordinates at zero — we still don't know
    the far edges, so a bubble that's off the right/bottom slips
    through here and gets caught by the later ratio / min-dimension
    checks.
    """
    l, t, r, b = bbox
    cl = max(0, l)
    ct = max(0, t)
    if screen_size is None:
        cr = r
        cb = b
    else:
        sw, sh = screen_size
        cr = min(sw, r)
        cb = min(sh, b)
    return (cl, ct, cr, cb)


def _visible_ratio(
    intended: tuple[int, int, int, int],
    clamped: tuple[int, int, int, int],
) -> float:
    """Fraction of the intended rectangle that survives screen clamping.

    Returns 0 for degenerate intended rects (non-positive area). Returns
    0 for clamped rects that have collapsed to zero-or-negative on
    either axis, which happens when the bubble is entirely off a side
    of the screen.
    """
    il, it, ir, ib = intended
    iw = ir - il
    ih = ib - it
    if iw <= 0 or ih <= 0:
        return 0.0
    cl, ct, cr, cb = clamped
    cw = cr - cl
    ch = cb - ct
    if cw <= 0 or ch <= 0:
        return 0.0
    return (cw * ch) / (iw * ih)


def _capture_bubble_png(
    bbox: tuple[int, int, int, int],
) -> bytes:
    """Grab the bubble rectangle from screen and return PNG-encoded bytes.

    Raises :class:`RuntimeError` on any capture failure. Bbox is
    expected to be pre-validated (positive dimensions, on-screen).
    """
    try:
        img = ImageGrab.grab(bbox=bbox)
    except Exception as exc:  # pragma: no cover - macOS capture failure
        raise RuntimeError(f"could not capture image bubble: {exc}") from exc

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Vision API
# ---------------------------------------------------------------------------


def _analyse_image_with_claude(png_bytes: bytes) -> str:
    """Submit PNG bytes to Claude Vision; return the analysis string.

    Raises :class:`RuntimeError` on any API-side failure (no key,
    network error, malformed response). Caller records in ``.error``.
    """
    import anthropic  # lazy — same pattern as Stage 3

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY env var not set")

    model = _image_model()
    png_b64 = base64.standard_b64encode(png_bytes).decode("ascii")
    client = anthropic.Anthropic()

    try:
        response = client.messages.create(
            model=model,
            max_tokens=256,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_b64,
                            },
                        },
                        {"type": "text", "text": _ANALYSIS_PROMPT},
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        raise RuntimeError(f"vision analysis failed: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"unexpected error calling Anthropic: {exc}") from exc

    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    logger.debug(
        "Vision analysis complete. Tokens: input=%d, output=%d (model=%s)",
        input_tokens,
        output_tokens,
        model,
    )

    try:
        analysis = next(
            block.text for block in response.content if block.type == "text"
        )
    except StopIteration:
        raise RuntimeError("Anthropic response contained no text block")
    return analysis.strip()


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------


def enrich_image_attachment(
    bubble_pos: tuple[float, float] | None,
    bubble_size: tuple[float, float] | None,
) -> ImageAttachment:
    """Compute intended bbox, clamp to screen, capture visible region,
    submit to Vision. Always returns an :class:`ImageAttachment` —
    never raises.

    The returned ``bubble_bbox`` is the **intended** rectangle (where
    the bubble would sit if fully on-screen), matching what the AX
    tree reports. Capture internally uses the **clamped** rectangle;
    partial-capture cases are logged with both boxes for diagnostic
    clarity.
    """
    if bubble_pos is None or bubble_size is None:
        return ImageAttachment(
            bubble_bbox=(0, 0, 0, 0),
            error="bubble position unknown",
        )

    intended_bbox = _compute_bubble_bbox(bubble_pos, bubble_size)
    screen_size = _get_primary_screen_size()
    clamped_bbox = _clamp_to_screen(intended_bbox, screen_size)
    ratio = _visible_ratio(intended_bbox, clamped_bbox)

    cl, ct, cr, cb = clamped_bbox
    clamped_width = cr - cl
    clamped_height = cb - ct

    if ratio <= 0.0:
        return ImageAttachment(
            bubble_bbox=intended_bbox,
            error="bubble region entirely off-screen",
        )
    if ratio < IMAGE_MIN_VISIBLE_RATIO:
        return ImageAttachment(
            bubble_bbox=intended_bbox,
            error=(
                f"bubble region mostly off-screen "
                f"(only {int(ratio * 100)}% visible)"
            ),
        )
    if clamped_width < IMAGE_MIN_DIMENSION or clamped_height < IMAGE_MIN_DIMENSION:
        return ImageAttachment(
            bubble_bbox=intended_bbox,
            error="bubble region too small for meaningful analysis",
        )

    if not _image_analysis_enabled():
        logger.debug(
            "Image bubble at %s detected; analysis disabled "
            "(set WECHAT_MCP_IMAGE_ANALYSIS_ENABLED=1 to enable)",
            intended_bbox,
        )
        return ImageAttachment(bubble_bbox=intended_bbox)

    if clamped_bbox != intended_bbox:
        logger.debug(
            "Image bubble partially visible (%d%% of full bubble); "
            "capturing visible region (intended=%s, clamped=%s)",
            int(ratio * 100),
            intended_bbox,
            clamped_bbox,
        )

    logger.debug(
        "Submitting image bubble (%dx%d, screen=%s) to Claude Vision",
        clamped_width,
        clamped_height,
        clamped_bbox,
    )

    try:
        png_bytes = _capture_bubble_png(clamped_bbox)
    except RuntimeError as exc:
        logger.warning(
            "Image capture failed for bubble at %s (clamped=%s): %s",
            intended_bbox,
            clamped_bbox,
            exc,
        )
        return ImageAttachment(bubble_bbox=intended_bbox, error=str(exc))

    try:
        analysis = _analyse_image_with_claude(png_bytes)
    except RuntimeError as exc:
        logger.warning(
            "Image analysis failed for bubble at %s: %s", intended_bbox, exc
        )
        return ImageAttachment(bubble_bbox=intended_bbox, error=str(exc))

    return ImageAttachment(bubble_bbox=intended_bbox, analysis=analysis)
