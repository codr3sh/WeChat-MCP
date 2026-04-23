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
import collections
import csv
import glob
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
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
# TODO(stage3-cleanup): rename pdf_cache.json → file_analysis_cache.json
# in a future cleanup PR — the cache now holds summaries for PDFs AND
# tabular files (Stage 3.5) and the filename is misleading. Keeping the
# old name for now to avoid orphaning existing cache entries on upgrade.
_DEFAULT_CACHE_PATH = os.path.expanduser(
    "~/Library/Caches/wechat-mcp/pdf_cache.json"
)

# Stage 3.5 — tabular file analysis.
_TABULAR_EXTENSIONS: frozenset[str] = frozenset(
    {".xlsx", ".xls", ".csv", ".tsv", ".txt"}
)

# Hard size gate. Files larger than this get a metadata-only summary and
# skip both the read and the API call — keeps memory and cost bounded.
MAX_TABULAR_BYTES = 5 * 1024 * 1024

# Sample-window sizes. First N rows + last M rows of the file, so Claude
# sees both the schema/header area and any tail-only trends.
TABULAR_FIRST_ROWS = 100
TABULAR_LAST_ROWS = 10

# Column cap — files with more than THRESHOLD columns have middle columns
# dropped from the sample, keeping FIRST identifying columns and LAST
# derived/status columns. Header announces what was omitted.
COLUMN_CAP_THRESHOLD = 30
COLUMN_CAP_FIRST = 15
COLUMN_CAP_LAST = 5

# Per-cell character cap. Stops a single blob (long description field,
# pasted JSON) from dominating the sample token budget.
CELL_MAX_CHARS = 80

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


# ---------------------------------------------------------------------------
# Stage 3.5 — Tabular file analysis
# ---------------------------------------------------------------------------


@dataclass
class _TabularSample:
    """Intermediate representation decoupling extraction from rendering.

    ``total_rows`` counts non-blank rows only (blank rows are skipped
    during extraction and not counted toward the total). ``total_cols``
    is 0 for plain text. ``headers`` is ``None`` for ``.txt``. When
    ``col_indices_shown`` is not ``None``, only those columns appear in
    ``headers`` / ``first_rows`` / ``last_rows`` — the dropped middle
    columns are already gone.
    """

    file_type: str
    total_rows: int
    total_cols: int
    headers: list[str] | None
    first_rows: list[list[Any]]
    last_rows: list[list[Any]]
    col_indices_shown: list[int] | None = None
    sheets: list[str] = field(default_factory=list)
    active_sheet: str | None = None


def _row_is_blank(row: tuple[Any, ...] | list[Any]) -> bool:
    return all(cell is None or str(cell).strip() == "" for cell in row)


def _apply_column_cap(
    headers: list[str] | None,
    first_rows: list[list[Any]],
    last_rows: list[list[Any]],
) -> tuple[list[str] | None, list[list[Any]], list[list[Any]], list[int] | None]:
    """If the row has > COLUMN_CAP_THRESHOLD columns, keep only the first
    COLUMN_CAP_FIRST + last COLUMN_CAP_LAST. Applies column-wise to every
    row so each row's pipe-delimited rendering stays aligned with headers.
    """
    if headers is None:
        return headers, first_rows, last_rows, None
    n_cols = len(headers)
    if n_cols <= COLUMN_CAP_THRESHOLD:
        return headers, first_rows, last_rows, None
    indices = list(range(COLUMN_CAP_FIRST)) + list(
        range(n_cols - COLUMN_CAP_LAST, n_cols)
    )

    def _project(row: list[Any]) -> list[Any]:
        return [row[i] if i < len(row) else "" for i in indices]

    return (
        [headers[i] for i in indices],
        [_project(r) for r in first_rows],
        [_project(r) for r in last_rows],
        indices,
    )


def _extract_xlsx_sample(local_path: str) -> _TabularSample:
    """Read an xlsx workbook's active sheet into a bounded sample.

    Uses openpyxl ``read_only=True`` + ``data_only=True`` so the whole
    workbook is not loaded and formula cells return their last-cached
    value (not the formula text). Legacy .xls binaries raise
    ``InvalidFileException`` — caller translates to a user-facing error.
    """
    from openpyxl import load_workbook

    try:
        wb = load_workbook(local_path, read_only=True, data_only=True)
    except Exception as exc:
        raise RuntimeError(f"could not read xlsx: {exc}") from exc

    sheet_names = list(wb.sheetnames)
    ws = wb.active
    active_sheet = ws.title if ws is not None else None
    if len(sheet_names) > 1:
        others = [s for s in sheet_names if s != active_sheet]
        logger.warning(
            "xlsx %s has %d sheets; analysing active sheet %r only. "
            "Other sheets omitted: %s. Multi-sheet support deferred to Stage 3b.",
            os.path.basename(local_path),
            len(sheet_names),
            active_sheet,
            others,
        )

    if ws is None:
        raise RuntimeError("xlsx has no active worksheet")

    rows_iter = ws.iter_rows(values_only=True)
    try:
        header_row = next(rows_iter)
    except StopIteration:
        raise RuntimeError("xlsx file is empty")

    # Skip leading blank header row(s) — some files have formatting cruft.
    while _row_is_blank(header_row):
        try:
            header_row = next(rows_iter)
        except StopIteration:
            raise RuntimeError("xlsx contains only blank rows")

    headers = [str(c) if c is not None else "" for c in header_row]

    first_rows: list[list[Any]] = []
    last_buffer: collections.deque[list[Any]] = collections.deque(
        maxlen=TABULAR_LAST_ROWS
    )
    total = 0
    for raw in rows_iter:
        if _row_is_blank(raw):
            continue
        total += 1
        row = list(raw)
        if len(first_rows) < TABULAR_FIRST_ROWS:
            first_rows.append(row)
        last_buffer.append(row)

    last_rows = (
        list(last_buffer) if total > TABULAR_FIRST_ROWS + TABULAR_LAST_ROWS else []
    )

    return _TabularSample(
        file_type="xlsx",
        total_rows=total,
        total_cols=len(headers),
        headers=headers,
        first_rows=first_rows,
        last_rows=last_rows,
        sheets=sheet_names,
        active_sheet=active_sheet,
    )


def _extract_delimited_sample(local_path: str, ext: str) -> _TabularSample:
    """Read a .csv or .tsv file into a bounded sample via ``csv.reader``.

    ``errors="replace"`` absorbs non-UTF-8 byte sequences so files saved
    as cp1252 / latin-1 still parse (garbled cells rather than a crash).
    """
    delim = "\t" if ext == ".tsv" else ","
    try:
        f = open(local_path, "r", encoding="utf-8", errors="replace", newline="")
    except OSError as exc:
        raise RuntimeError(f"could not open {ext}: {exc}") from exc

    with f:
        reader = csv.reader(f, delimiter=delim)
        try:
            header_row = next(reader)
        except StopIteration:
            raise RuntimeError(f"{ext} file is empty")
        while _row_is_blank(header_row):
            try:
                header_row = next(reader)
            except StopIteration:
                raise RuntimeError(f"{ext} contains only blank rows")

        headers = list(header_row)
        first_rows: list[list[Any]] = []
        last_buffer: collections.deque[list[Any]] = collections.deque(
            maxlen=TABULAR_LAST_ROWS
        )
        total = 0
        for row in reader:
            if _row_is_blank(row):
                continue
            total += 1
            if len(first_rows) < TABULAR_FIRST_ROWS:
                first_rows.append(row)
            last_buffer.append(row)

    last_rows = (
        list(last_buffer) if total > TABULAR_FIRST_ROWS + TABULAR_LAST_ROWS else []
    )

    return _TabularSample(
        file_type=ext.lstrip("."),
        total_rows=total,
        total_cols=len(headers),
        headers=headers,
        first_rows=first_rows,
        last_rows=last_rows,
    )


def _extract_text_sample(local_path: str) -> _TabularSample:
    """Read a .txt file line-by-line, no column structure."""
    try:
        with open(local_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as exc:
        raise RuntimeError(f"could not read txt: {exc}") from exc

    non_blank = [line for line in lines if line.strip()]
    total = len(non_blank)
    if total == 0:
        raise RuntimeError("txt file is empty")

    # Wrap each line in a single-element list so the renderer can treat
    # .txt uniformly with tabular formats (one "cell" per row).
    first_rows = [[line] for line in non_blank[:TABULAR_FIRST_ROWS]]
    last_rows = (
        [[line] for line in non_blank[-TABULAR_LAST_ROWS:]]
        if total > TABULAR_FIRST_ROWS + TABULAR_LAST_ROWS
        else []
    )

    return _TabularSample(
        file_type="txt",
        total_rows=total,
        total_cols=0,
        headers=None,
        first_rows=first_rows,
        last_rows=last_rows,
    )


def _format_cell(value: Any) -> str:
    """Stringify a cell for the pipe-delimited sample.

    - ``None`` → empty string.
    - ``bool`` → lowercase ``true``/``false`` (checked before numeric to
      avoid Python's ``isinstance(True, int)`` quirk).
    - ``datetime`` / ``date`` → ISO 8601.
    - Literal ``|`` → ``/`` (one-way lossy, keeps the delimiter unambiguous).
    - Strings > CELL_MAX_CHARS → truncated with an ellipsis suffix.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        # openpyxl hands back a datetime at 00:00:00 for plain-date cells.
        # Render those as date only, so a spreadsheet column of dates
        # doesn't burn tokens on ``00:00:00`` noise.
        if value.hour == 0 and value.minute == 0 and value.second == 0:
            text = value.date().isoformat()
        else:
            text = value.isoformat(sep=" ")
    elif isinstance(value, date):
        text = value.isoformat()
    else:
        text = str(value)
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    text = text.replace("|", "/")
    if len(text) > CELL_MAX_CHARS:
        text = text[: CELL_MAX_CHARS - 1] + "…"
    return text


def _render_sample(sample: _TabularSample, filename: str) -> tuple[str, int, int]:
    """Render the bounded sample as a pipe-delimited text block + header.

    Returns ``(rendered, first_count, last_count)`` so the caller can
    interpolate exact row counts into the natural-language prompt.
    """
    lines: list[str] = [f"File: {filename}", f"Type: {sample.file_type}"]

    if sample.sheets:
        if len(sample.sheets) == 1:
            lines.append(f"Sheets: 1 ({sample.active_sheet!r})")
        else:
            others = [s for s in sample.sheets if s != sample.active_sheet]
            lines.append(
                f"Sheets: {len(sample.sheets)} (analysing active sheet "
                f"{sample.active_sheet!r}; {len(others)} other sheet(s) "
                f"{others!r} omitted)"
            )

    lines.append(f"Total rows: {sample.total_rows}")

    if sample.headers is not None:
        if sample.col_indices_shown is not None:
            dropped = sample.total_cols - len(sample.col_indices_shown)
            lines.append(
                f"Columns: {sample.total_cols} "
                f"(showing first {COLUMN_CAP_FIRST} and last {COLUMN_CAP_LAST}; "
                f"middle {dropped} omitted)"
            )
        else:
            lines.append(f"Columns: {sample.total_cols}")
        lines.append("")
        lines.append("Header:")
        lines.append(" | ".join(_format_cell(h) for h in sample.headers))

    def _fmt_row(row: list[Any]) -> str:
        return " | ".join(_format_cell(v) for v in row)

    first_count = len(sample.first_rows)
    last_count = len(sample.last_rows)

    lines.append("")
    if sample.total_rows <= TABULAR_FIRST_ROWS:
        lines.append(f"--- All {sample.total_rows} rows ---")
    else:
        lines.append(
            f"--- FIRST {first_count} rows of {sample.total_rows} total ---"
        )
    for row in sample.first_rows:
        lines.append(_fmt_row(row))

    if last_count:
        lines.append("")
        lines.append(f"--- LAST {last_count} rows ---")
        for row in sample.last_rows:
            lines.append(_fmt_row(row))

    return "\n".join(lines), first_count, last_count


_TABULAR_PROMPT_TEMPLATE = (
    "This is a {total_rows}-row {file_type} file. Below is a sample showing "
    "the first {first_count} rows and last {last_count} rows. Summarise the "
    "structure and content in 2-3 sentences focused on what an ecommerce 3PL "
    "team would need to know (column meanings, data type, date range, "
    "notable patterns, order counts, products).\n\n{sample}"
)


def analyse_tabular_file(local_path: str, ext: str) -> str:
    """Read a tabular file, build a bounded pipe-delimited sample, and
    submit it to Claude for a 2-3 sentence operational summary.

    Raises :class:`RuntimeError` on any failure (legacy .xls, empty file,
    unreadable, API error). Caller records the message in ``content_error``.
    """
    import anthropic  # lazy import to match the PDF path

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY env var not set")

    size_bytes = os.path.getsize(local_path)
    if size_bytes > MAX_TABULAR_BYTES:
        return (
            f"File too large for automatic analysis "
            f"({size_bytes / (1024 * 1024):.1f} MB). "
            f"Download manually for review."
        )

    filename = os.path.basename(local_path)
    logger.debug(
        "Analysing tabular file %s (%.1fKB, ext=%s)",
        filename,
        size_bytes / 1024.0,
        ext,
    )

    if ext == ".xls":
        raise RuntimeError(
            "legacy .xls format not supported — resave as .xlsx"
        )
    if ext == ".xlsx":
        sample = _extract_xlsx_sample(local_path)
    elif ext in (".csv", ".tsv"):
        sample = _extract_delimited_sample(local_path, ext)
    elif ext == ".txt":
        sample = _extract_text_sample(local_path)
    else:
        raise RuntimeError(f"unsupported tabular extension: {ext}")

    (
        sample.headers,
        sample.first_rows,
        sample.last_rows,
        sample.col_indices_shown,
    ) = _apply_column_cap(sample.headers, sample.first_rows, sample.last_rows)

    rendered, first_count, last_count = _render_sample(sample, filename)
    prompt = _TABULAR_PROMPT_TEMPLATE.format(
        total_rows=sample.total_rows,
        file_type=sample.file_type,
        first_count=first_count,
        last_count=last_count,
        sample=rendered,
    )
    logger.debug(
        "Tabular sample built: total_rows=%d, cols=%d (shown=%s), "
        "first=%d, last=%d",
        sample.total_rows,
        sample.total_cols,
        len(sample.headers) if sample.headers else 0,
        first_count,
        last_count,
    )

    model = _pdf_model()
    client = anthropic.Anthropic()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        )
    except anthropic.APIError as exc:
        raise RuntimeError(f"Anthropic API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"unexpected error calling Anthropic: {exc}") from exc

    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    logger.debug(
        "Tabular analysis complete. Tokens: input=%d, output=%d (model=%s)",
        input_tokens,
        output_tokens,
        model,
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
    is_tabular = ext in _TABULAR_EXTENSIONS

    if not _file_analysis_enabled():
        logger.debug(
            "File %r located at %s; analysis disabled "
            "(set WECHAT_MCP_FILE_ANALYSIS_ENABLED=1 to enable)",
            attachment.filename,
            attachment.local_path,
        )
        return attachment

    if not is_pdf and not is_tabular:
        attachment.content_summary = (
            f"File: {ext} attachment. Content analysis deferred."
        )
        return attachment

    # Cache lookup first — key is shared across PDF + tabular paths because
    # (filename, size, mtime) uniquely identifies a file regardless of
    # which analyser produced the summary.
    try:
        key = _cache_key(attachment.local_path)
    except OSError as exc:
        attachment.content_error = f"failed to stat local file: {exc}"
        return attachment

    cache = _load_cache()
    if key in cache:
        attachment.content_summary = cache[key]
        logger.debug(
            "File %r served from local cache (key=%s)", attachment.filename, key
        )
        return attachment

    if is_pdf:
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
            logger.warning(
                "PDF analysis failed for %r: %s", attachment.filename, exc
            )
            return attachment
    else:
        # Tabular path. analyse_tabular_file opens the file itself (it
        # needs the path for openpyxl read_only mode), size-gates, and
        # returns either a real summary or a "too large" sentinel string.
        try:
            summary = analyse_tabular_file(attachment.local_path, ext)
        except RuntimeError as exc:
            attachment.content_error = str(exc)
            logger.warning(
                "Tabular analysis failed for %r: %s", attachment.filename, exc
            )
            return attachment

    attachment.content_summary = summary
    cache[key] = summary
    _save_cache(cache)
    return attachment
