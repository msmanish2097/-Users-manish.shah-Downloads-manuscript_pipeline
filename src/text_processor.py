"""
Verse-aware chunking for Devanagari manuscript text.
Sanskrit shlokas average ~64 chars; we target ~3 verses per chunk.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CHUNK_SIZE = 300    # chars; ~3-4 Sanskrit verses
OVERLAP_LINES = 1   # keep last N lines for context continuity


def _page_number(stem: str) -> int:
    parts = stem.rsplit("_", 1)
    try:
        return int(parts[-1])
    except ValueError:
        return 0


def chunk_page(text: str, page_stem: str, chunk_size: int = CHUNK_SIZE) -> list[dict[str, Any]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    chunks: list[dict[str, Any]] = []
    buf: list[str] = []
    buf_len = 0
    idx = 0

    for line in lines:
        ll = len(line)
        if buf_len + ll > chunk_size and buf:
            chunk_text = "\n".join(buf)
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "page_name": page_stem,
                    "page_number": _page_number(page_stem),
                    "chunk_index": idx,
                    "char_count": len(chunk_text),
                    "source": "manuscript",
                },
            })
            idx += 1
            buf = buf[-OVERLAP_LINES:] if OVERLAP_LINES else []
            buf_len = sum(len(l) for l in buf)

        buf.append(line)
        buf_len += ll

    if buf:
        chunk_text = "\n".join(buf)
        chunks.append({
            "text": chunk_text,
            "metadata": {
                "page_name": page_stem,
                "page_number": _page_number(page_stem),
                "chunk_index": idx,
                "char_count": len(chunk_text),
                "source": "manuscript",
            },
        })

    return chunks


def process(ocr_dir: str, output_path: str) -> list[dict[str, Any]]:
    txt_files = sorted(Path(ocr_dir).glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files in {ocr_dir}")

    all_chunks: list[dict[str, Any]] = []
    for f in txt_files:
        text = f.read_text(encoding="utf-8")
        chunks = chunk_page(text, f.stem)
        all_chunks.extend(chunks)
        log.info("%s -> %d chunks", f.stem, len(chunks))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(all_chunks, fh, ensure_ascii=False, indent=2)

    log.info("Total: %d chunks saved to %s", len(all_chunks), output_path)
    return all_chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sys.path.insert(0, str(Path(__file__).parent.parent))

    parser = argparse.ArgumentParser()
    parser.add_argument("ocr_dir", nargs="?", default="output/ocr")
    parser.add_argument("output_path", nargs="?", default="output/chunks.json")
    args = parser.parse_args()

    process(args.ocr_dir, args.output_path)
