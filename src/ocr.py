"""
OCR pipeline using Anthropic Vision API.
Handles Devanagari script (Sanskrit/Hindi/Marathi) manuscript images.
"""

import argparse
import base64
import logging
import os
import sys
import time
from pathlib import Path

import anthropic

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

_SYSTEM = (
    "You are an expert OCR system specialising in Devanagari script manuscripts. "
    "Extract all text exactly as written, preserving line breaks. "
    "Do not translate, explain, or add commentary — output only the extracted text."
)

_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _load_image_b64(path: str) -> tuple[str, str]:
    ext = Path(path).suffix.lower()
    media_type = _MEDIA_TYPES.get(ext, "image/png")
    with open(path, "rb") as fh:
        data = base64.standard_b64encode(fh.read()).decode("utf-8")
    return data, media_type


def extract_text(client: anthropic.Anthropic, image_path: str, retries: int = 5) -> str:
    data, media_type = _load_image_b64(image_path)
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=2048,
                system=_SYSTEM,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": data},
                        },
                        {
                            "type": "text",
                            "text": "Extract all text from this manuscript image.",
                        },
                    ],
                }],
            )
            return resp.content[0].text.strip()
        except anthropic.RateLimitError:
            wait = 2 ** attempt * 3
            log.warning("Rate limited, retrying in %ds ...", wait)
            time.sleep(wait)
    raise RuntimeError(f"OCR failed after {retries} retries: {image_path}")


def run(images_dir: str, output_dir: str, skip_existing: bool = True) -> dict[str, str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic(api_key=api_key)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in Path(images_dir).iterdir()
        if p.suffix.lower() in _MEDIA_TYPES
    )
    if not images:
        log.warning("No images found in %s", images_dir)
        return {}

    results: dict[str, str] = {}
    for img in images:
        page = img.stem
        out_file = out_dir / f"{page}.txt"

        if skip_existing and out_file.exists():
            log.info("Skipping %s (cached)", page)
            results[page] = out_file.read_text(encoding="utf-8")
            continue

        log.info("OCR: %s", img.name)
        try:
            text = extract_text(client, str(img))
            out_file.write_text(text, encoding="utf-8")
            results[page] = text
            log.info("  %d chars", len(text))
            time.sleep(2)   # stay inside rate limits
        except Exception as exc:
            log.error("Failed on %s: %s", page, exc)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR on manuscript images")
    parser.add_argument("images_dir", nargs="?", default="data/images")
    parser.add_argument("output_dir", nargs="?", default="output/ocr")
    parser.add_argument("--no-cache", action="store_true", help="Re-run OCR even if output exists")
    args = parser.parse_args()

    # allow running from project root
    sys.path.insert(0, str(Path(__file__).parent.parent))

    run(args.images_dir, args.output_dir, skip_existing=not args.no_cache)
    log.info("Done.")
