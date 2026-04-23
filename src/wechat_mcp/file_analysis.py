"""File-attachment detection, disk lookup, and PDF analysis via Claude.

Handles the ``"File\\n<filename>\\n<size>"``-shaped text that WeChat Desktop
emits for file messages:

- :func:`detect_file_attachment` parses the text into a :class:`FileAttachment`
- :func:`locate_file_on_disk` resolves the filename to the absolute path
  under ``~/Library/Containers/com.tencent.xinWeChat/.../xwechat_files/``
  (WeChat's auto-download store for files)
- :func:`analyse_pdf_with_claude` summarises a PDF via the Anthropic
  Messages API, with prompt caching on the PDF document block and a
  local JSON cache keyed by ``(filename, size_bytes, mtime)``

:func:`enrich_file_attachment` is the top-level orchestrator called from
``fetch_recent_messages`` — does detect → locate → cache lookup → API
call (when enabled) in one call.
"""

from __future__ import annotations

import base64
import glob
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .logging_config import logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# WeChat's per-account file-download directory. Files (PDFs, Excel, Word,
# etc.) whose size is under WeChat's auto-download cap land here, organised
# by month subfolder (YYYY-MM). Filenames are preserved (unlike images,
# which are stored as encrypted .dat blobs).
WECHAT_FILE_STORAGE_PATH = os.path.expanduser(
    "~/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files"
)

# Pattern for WeChat file messages:
#   File\n<filename>\n<size>[K|M|G][B?]\n<optional localized suffix>
# The trailing optional line absorbs the CJK "微信电脑版" watermark that
# WeChat appends to Excel files on the Mac client (and similar suffixes).
FILE_MESSAGE_PATTERN = re.compile(
    r"^File\n"
    r"(?P<filename>[^\n]+)\n"
    r"(?P<size>[\d.]+)\s?(?P<unit>[KMG]B?)"
    r"(?:\n.*)?$",
    re.DOTALL,
)

_UNIT_TO_KB: dict[str, float] = {
    "K": 1.0,
    "KB": 1.0,
    "M": 1024.0,
    "MB": 1024.0,
    "G": 1048576.0,
    "GB": 1048576.0,
}

# Anthropic PDF document-block ceiling. Larger files are rejected before we
# attempt the API call so we log a clear reason instead of a 400.
MAX_PDF_BYTES = 32 * 1024 * 1024

# Minimum prefix size (tokens) for Sonnet 4.6's prompt cache to take
# effect. Below this, cache_control is a no-op: no error, just
# cache_creation_input_tokens == 0 on the first call. Surfaced in the
# per-submission DEBUG line so users can tell at a glance whether caching
# is even possible for a given PDF.
SONNET_MIN_CACHE_TOKENS = 2048

# Rough PDF-bytes → input-tokens heuristic for business documents. Real
# numbers depend on image density, layout, and embedded fonts — this is
# purely for the pre-submission log line. Actual cache behaviour is
# confirmed by the response usage counters.
_TOKENS_PER_PDF_BYTE = 0.25

# Default model — see plan discussion; overridable via env var.
_DEFAULT_PDF_MODEL = "claude-sonnet-4-6"

# Default local-cache path (macOS-idiomatic), overridable via env var.
_DEFAULT_CACHE_PATH = os.path.expanduser(
    "~/Library/Caches/wechat-mcp/pdf_cache.json"
)

_ANALYSIS_PROMPT = (
    "Summarise this PDF in 2-3 sentences focused on what an ecommerce "
    "fulfilment team would need to know (order numbers, products, "
    "quantities, issues, customer impact). Do not speculate."
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class FileAttachment:
    """Structured representation of a file-type WeChat message.

    Returned via :attr:`ChatMessage.file_info` when the message text matches
    :data:`FILE_MESSAGE_PATTERN`. Serialises to JSON through
    :meth:`to_dict` for the MCP response.
    """

    filename: str
    size_kb: float
    local_path: str | None = None
    content_summary: str | None = None
    content_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Detection + disk lookup
# ---------------------------------------------------------------------------


def detect_file_attachment(text: str) -> FileAttachment | None:
    """Parse a WeChat message's text into a :class:`FileAttachment`.

    Returns ``None`` if the text does not match the file-message pattern
    (e.g. normal text, images, timestamp separators).
    """
    if not text or not text.startswith("File\n"):
        return None
    match = FILE_MESSAGE_PATTERN.match(text)
    if match is None:
        return None
    filename = match.group("filename").strip()
    try:
        raw_size = float(match.group("size"))
    except ValueError:
        return None
    unit = match.group("unit").upper()
    if unit not in _UNIT_TO_KB:
        return None
    size_kb = raw_size * _UNIT_TO_KB[unit]
    return FileAttachment(filename=filename, size_kb=round(size_kb, 2))


def locate_file_on_disk(filename: str) -> str | None:
    """Find ``filename`` under any ``wxid_*/msg/file/YYYY-MM/`` folder.

    Returns the most-recently-modified match by mtime, or ``None`` if the
    file is not yet on disk (WeChat downloads asynchronously, so this can
    briefly return ``None`` for a file that will appear seconds later).
    """
    if not filename:
        return None
    pattern = os.path.join(
        WECHAT_FILE_STORAGE_PATH,
        "wxid_*",
        "msg",
        "file",
        "*",
        glob.escape(filename),
    )
    matches = glob.glob(pattern)
    if not matches:
        return None
    matches.sort(key=os.path.getmtime, reverse=True)
    return matches[0]


# ---------------------------------------------------------------------------
# Local summary cache
# ---------------------------------------------------------------------------


def _cache_path() -> Path:
    return Path(os.environ.get("WECHAT_MCP_PDF_CACHE_PATH", _DEFAULT_CACHE_PATH))


def _cache_key(local_path: str) -> str:
    """Key per-file on ``basename | size_bytes | int(mtime)``.

    Size and mtime together fingerprint the file contents — if the file is
    re-downloaded with the same name but different content, the key
    changes automatically and we re-analyse.
    """
    st = os.stat(local_path)
    return f"{os.path.basename(local_path)}|{st.st_size}|{int(st.st_mtime)}"


def _load_cache() -> dict[str, str]:
    path = _cache_path()
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("PDF cache load failed (%s: %s); starting empty", path, exc)
        return {}
    if not isinstance(data, dict):
        logger.debug("PDF cache at %s is not a dict; ignoring", path)
        return {}
    return {str(k): str(v) for k, v in data.items()}


def _save_cache(cache: dict[str, str]) -> None:
    """Atomic write: temp file in same directory then ``os.replace``."""
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.debug("Failed to mkdir %s for PDF cache: %s", path.parent, exc)
        return
    try:
        fd, tmp = tempfile.mkstemp(
            prefix=".pdf_cache.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as exc:
        logger.debug("Failed to write PDF cache to %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Claude PDF analysis
# ---------------------------------------------------------------------------


def _file_analysis_enabled() -> bool:
    return bool(os.environ.get("WECHAT_MCP_FILE_ANALYSIS_ENABLED"))


def _pdf_model() -> str:
    return os.environ.get("WECHAT_MCP_PDF_MODEL", _DEFAULT_PDF_MODEL).strip() or _DEFAULT_PDF_MODEL


def analyse_pdf_with_claude(pdf_bytes: bytes, filename: str) -> str:
    """Submit ``pdf_bytes`` to Anthropic and return the summary text.

    Uses a PDF document content block with ``cache_control: ephemeral`` on
    the document (the large, stable part) so repeat analyses of the same
    PDF within the 5-minute TTL are served from Anthropic's prompt cache
    at ~0.1x input price. Response text is extracted defensively in case
    future models prepend thinking or tool-use blocks.

    Raises :class:`RuntimeError` with a human-readable message on any
    failure — the caller is expected to catch and record in
    ``content_error``.
    """
    import anthropic  # lazy import so tests and non-analysis paths do not pay import cost

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY env var not set")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise RuntimeError(
            f"pdf exceeds {MAX_PDF_BYTES // (1024 * 1024)} MB cap "
            f"({len(pdf_bytes) / (1024 * 1024):.1f} MB)"
        )

    estimated_tokens = int(len(pdf_bytes) * _TOKENS_PER_PDF_BYTE)
    cache_eligible = estimated_tokens >= SONNET_MIN_CACHE_TOKENS
    logger.debug(
        "Submitting PDF %r (%.1fKB) to Claude for analysis. "
        "Estimated tokens: ~%d. Cache-eligible: %s",
        filename,
        len(pdf_bytes) / 1024.0,
        estimated_tokens,
        "yes" if cache_eligible else f"no, below {SONNET_MIN_CACHE_TOKENS} token minimum",
    )

    model = _pdf_model()
    pdf_b64 = base64.standard_b64encode(pdf_bytes).decode("ascii")
    client = anthropic.Anthropic()

    try:
        response = client.messages.create(
            model=model,
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_b64,
                            },
                            "title": filename,
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": _ANALYSIS_PROMPT},
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        raise RuntimeError(f"Anthropic API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"unexpected error calling Anthropic: {exc}") from exc

    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) if usage else 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    cache_hit = bool(cache_read and cache_read > 0)
    logger.debug(
        "PDF analysis complete. Tokens: input=%d, cached=%d, output=%d. "
        "Cache hit: %s (model=%s, cache_creation=%d)",
        input_tokens,
        cache_read,
        output_tokens,
        "yes" if cache_hit else "no",
        model,
        cache_creation,
    )

    try:
        summary = next(
            block.text for block in response.content if block.type == "text"
        )
    except StopIteration:
        raise RuntimeError("Anthropic response contained no text block")
    return summary.strip()


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------


def enrich_file_attachment(text: str) -> FileAttachment | None:
    """Detect a file message, locate on disk, and (if enabled) analyse.

    Returns a :class:`FileAttachment` with as many fields populated as
    possible given the current state (file present / missing / analysis
    enabled / API key set / cache hit). Returns ``None`` only when the
    text is not a file message at all.
    """
    attachment = detect_file_attachment(text)
    if attachment is None:
        return None

    attachment.local_path = locate_file_on_disk(attachment.filename)
    if attachment.local_path is None:
        attachment.content_error = (
            "file not yet downloaded or not auto-downloaded by WeChat"
        )
        logger.debug(
            "File %r detected in message but not found on disk under %s",
            attachment.filename,
            WECHAT_FILE_STORAGE_PATH,
        )
        return attachment

    ext = os.path.splitext(attachment.filename)[1].lower()
    is_pdf = ext == ".pdf"

    if not _file_analysis_enabled():
        logger.debug(
            "File %r located at %s; analysis disabled "
            "(set WECHAT_MCP_FILE_ANALYSIS_ENABLED=1 to enable)",
            attachment.filename,
            attachment.local_path,
        )
        return attachment

    if not is_pdf:
        attachment.content_summary = (
            f"File: {ext} attachment. Content analysis deferred to Stage 3b."
        )
        return attachment

    # PDF path: local cache → API → store.
    try:
        key = _cache_key(attachment.local_path)
    except OSError as exc:
        attachment.content_error = f"failed to stat local file: {exc}"
        return attachment

    cache = _load_cache()
    if key in cache:
        attachment.content_summary = cache[key]
        logger.debug(
            "PDF %r served from local cache (key=%s)", attachment.filename, key
        )
        return attachment

    try:
        with open(attachment.local_path, "rb") as f:
            pdf_bytes = f.read()
    except OSError as exc:
        attachment.content_error = f"failed to read local file: {exc}"
        return attachment

    try:
        summary = analyse_pdf_with_claude(pdf_bytes, attachment.filename)
    except RuntimeError as exc:
        attachment.content_error = str(exc)
        logger.warning("PDF analysis failed for %r: %s", attachment.filename, exc)
        return attachment

    attachment.content_summary = summary
    cache[key] = summary
    _save_cache(cache)
    return attachment
