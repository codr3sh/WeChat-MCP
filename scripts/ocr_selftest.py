#!/usr/bin/env python3
"""Self-test for :mod:`wechat_mcp.mac_vision_ocr`.

Usage:
    python scripts/ocr_selftest.py <input_image> [<output_path>]

Reads ``input_image`` from disk, runs Apple Vision text recognition on it,
prints each detected line to stdout, and (if ``output_path`` is given) also
writes the same lines to that file for later diff comparison while iterating
on strip geometry / language settings.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow ``python scripts/ocr_selftest.py ...`` to find the package without
# requiring an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from wechat_mcp.mac_vision_ocr import ocr_image_bytes  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in {"-h", "--help"}:
        print(__doc__, file=sys.stderr)
        return 1

    image_path = Path(argv[1]).expanduser().resolve()
    output_path = Path(argv[2]).expanduser().resolve() if len(argv) >= 3 else None

    if not image_path.is_file():
        print(f"error: image not found: {image_path}", file=sys.stderr)
        return 2

    image_bytes = image_path.read_bytes()
    blocks = ocr_image_bytes(image_bytes)

    print(f"# OCR result for {image_path}")
    print(f"# {len(blocks)} block(s) detected")
    for i, block in enumerate(blocks):
        print(f"{i:>3}\t{block.bbox}\t{block.text}")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{b.bbox}\t{b.text}" for b in blocks]
        output_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        print(f"# wrote {len(blocks)} block(s) to {output_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
