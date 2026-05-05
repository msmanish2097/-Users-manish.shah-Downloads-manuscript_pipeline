"""
Full pipeline runner — OCR → chunk → index → evaluate.

Usage:
    python run_pipeline.py                  # full run
    python run_pipeline.py --skip-ocr       # skip OCR (use existing output/ocr/)
    python run_pipeline.py --skip-eval      # skip evaluation
"""

import argparse
import logging
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))


def step_ocr(images_dir: str, ocr_dir: str, no_cache: bool) -> None:
    log.info("Step 1/4: OCR")
    from src.ocr import run
    run(images_dir, ocr_dir, skip_existing=not no_cache)


def step_chunk(ocr_dir: str, chunks_path: str) -> None:
    log.info("Step 2/4: Chunking")
    from src.text_processor import process
    chunks = process(ocr_dir, chunks_path)
    log.info("  %d chunks created", len(chunks))


def step_index(chunks_path: str) -> None:
    log.info("Step 3/4: Building search index")
    from src.rag import HybridRAG
    rag = HybridRAG(chunks_path=chunks_path)
    rag.build()


def step_evaluate(ocr_dir: str, ref_dir: str, chunks_path: str) -> None:
    log.info("Step 4/4: Evaluation")
    from src.evaluate import evaluate_ocr, evaluate_retrieval, EVAL_QUERIES
    from src.rag import HybridRAG
    import json

    result = {}

    if Path(ref_dir).exists():
        result["ocr"] = evaluate_ocr(ocr_dir, ref_dir)
        log.info("  OCR avg CER: %.4f", result["ocr"]["avg_cer"])
    else:
        log.warning("  No reference text at %s, skipping CER", ref_dir)

    rag = HybridRAG(chunks_path=chunks_path)
    rag.load()
    result["retrieval"] = evaluate_retrieval(rag, EVAL_QUERIES)
    log.info(
        "  Retrieval P@5=%.3f  R@5=%.3f",
        result["retrieval"]["avg_precision_at_k"],
        result["retrieval"]["avg_recall_at_k"],
    )

    with open("evaluation_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    log.info("  Saved evaluation_results.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir",   default="data/images")
    parser.add_argument("--ocr-dir",      default="output/ocr")
    parser.add_argument("--ref-dir",      default="data/reference_text")
    parser.add_argument("--chunks-path",  default="output/chunks.json")
    parser.add_argument("--skip-ocr",     action="store_true")
    parser.add_argument("--skip-eval",    action="store_true")
    parser.add_argument("--no-cache",     action="store_true", help="Re-run OCR even if cached")
    args = parser.parse_args()

    if not args.skip_ocr:
        step_ocr(args.images_dir, args.ocr_dir, args.no_cache)
    else:
        log.info("Step 1/4: OCR skipped")

    step_chunk(args.ocr_dir, args.chunks_path)
    step_index(args.chunks_path)

    if not args.skip_eval:
        step_evaluate(args.ocr_dir, args.ref_dir, args.chunks_path)
    else:
        log.info("Step 4/4: Evaluation skipped")

    log.info("Pipeline complete.")
    log.info("  Chat:  python src/chat.py")
    log.info("  UI:    streamlit run src/app.py")


if __name__ == "__main__":
    main()
