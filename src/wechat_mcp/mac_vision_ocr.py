"""Thin wrapper around the macOS Vision framework for text recognition.

Used by WeChat-MCP to OCR screenshots (typically the whole WeChat window
captured once per fetch) and spatially match each detected text block back
to the chat bubble it labels.

Vision text recognition runs in-process on macOS and does not require any
special entitlements; it is the same API exposed by the Photos app and
PDFKit's text recognition. If the framework cannot be imported (e.g. on
non-macOS platforms or older macOS versions), :func:`ocr_image_bytes`
raises :class:`RuntimeError` with a clear message.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

from PIL import Image

try:
    import Vision  # type: ignore[import-not-found]
    from Foundation import NSData  # type: ignore[import-not-found]

    _VISION_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only on broken installs
    Vision = None  # type: ignore[assignment]
    NSData = None  # type: ignore[assignment]
    _VISION_IMPORT_ERROR = exc


# VNRequestTextRecognitionLevel enum values (mirrored from
# <Vision/VNRequest.h>). Hard-coded so we do not depend on whether PyObjC
# exports these as module-level constants on a given install.
_LEVEL_ACCURATE = 0
_LEVEL_FAST = 1

DEFAULT_LANGUAGES: list[str] = ["en-AU", "en-US", "zh-Hans", "zh-Hant"]


@dataclass(frozen=True)
class OcrTextBlock:
    """A single block of recognised text plus its pixel bounding box.

    ``bbox`` is ``(left, top, right, bottom)`` in **image-local pixel
    coordinates**, with the origin at the top-left and y growing downward
    (PIL convention). Vision itself reports normalised bottom-left-origin
    boxes; :func:`ocr_image_bytes` converts.
    """

    text: str
    bbox: tuple[int, int, int, int]


def _resolve_level(recognition_level: str) -> int:
    key = recognition_level.lower().strip()
    if key == "accurate":
        return _LEVEL_ACCURATE
    if key == "fast":
        return _LEVEL_FAST
    raise ValueError(
        f"recognition_level must be 'accurate' or 'fast', got {recognition_level!r}"
    )


def _sort_observations(observations: list[Any]) -> list[Any]:
    """Sort Vision text observations into natural reading order (top-to-
    bottom, then left-to-right).
    """

    def key(obs: Any) -> tuple[float, float]:
        bbox = obs.boundingBox()
        # Vision y origin is bottom-left; negate to get top-first ordering.
        y_top = -round(bbox.origin.y + bbox.size.height, 2)
        return (y_top, bbox.origin.x)

    return sorted(observations, key=key)


def _vision_bbox_to_pixels(
    bbox: Any, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    """Translate a Vision ``boundingBox`` (normalised, bottom-left origin)
    into ``(left, top, right, bottom)`` pixel coords with top-left origin.
    """
    nx = float(bbox.origin.x)
    ny = float(bbox.origin.y)
    nw = float(bbox.size.width)
    nh = float(bbox.size.height)
    left = int(round(nx * image_width))
    right = int(round((nx + nw) * image_width))
    top = int(round((1.0 - (ny + nh)) * image_height))
    bottom = int(round((1.0 - ny) * image_height))
    return (left, top, right, bottom)


def ocr_image_bytes(
    image_bytes: bytes,
    languages: list[str] | None = None,
    recognition_level: str = "accurate",
) -> list[OcrTextBlock]:
    """Run Apple Vision text recognition on raw image bytes.

    Parameters
    ----------
    image_bytes:
        Encoded image data (PNG, JPEG, TIFF, etc.) — anything
        ``CGImageSource`` can read.
    languages:
        Recognition language hints. Defaults to :data:`DEFAULT_LANGUAGES`.
    recognition_level:
        ``"accurate"`` (default) or ``"fast"``.

    Returns
    -------
    list[OcrTextBlock]
        Detected text blocks in spatial reading order (top-to-bottom,
        left-to-right). Empty list if no text was found.
    """
    if Vision is None or NSData is None:
        raise RuntimeError(
            "macOS Vision framework is not available in this Python environment "
            f"(import error: {_VISION_IMPORT_ERROR!r}). mac_vision_ocr requires "
            "PyObjC's Vision binding on macOS."
        )

    if not image_bytes:
        return []

    # Decode just enough of the image to learn pixel dimensions for bbox
    # conversion. PIL returns lazily so this is cheap.
    with Image.open(io.BytesIO(image_bytes)) as im:
        image_width, image_height = im.size

    level = _resolve_level(recognition_level)
    langs = list(languages) if languages else list(DEFAULT_LANGUAGES)

    nsdata = NSData.dataWithBytes_length_(image_bytes, len(image_bytes))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(nsdata, {})

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(level)
    request.setRecognitionLanguages_(langs)
    request.setUsesLanguageCorrection_(True)

    success, error = handler.performRequests_error_([request], None)
    if not success:
        raise RuntimeError(
            f"Vision text recognition failed: "
            f"{error.localizedDescription() if error else 'unknown error'}"
        )

    observations = list(request.results() or [])
    if not observations:
        return []

    blocks: list[OcrTextBlock] = []
    for obs in _sort_observations(observations):
        candidates = obs.topCandidates_(1)
        if not candidates:
            continue
        text = candidates[0].string()
        if not text:
            continue
        pixel_bbox = _vision_bbox_to_pixels(
            obs.boundingBox(), image_width, image_height
        )
        blocks.append(OcrTextBlock(text=str(text), bbox=pixel_bbox))
    return blocks
