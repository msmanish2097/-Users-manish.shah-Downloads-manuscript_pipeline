"""
CLI chat interface for the manuscript RAG system.

Usage:
    python src/chat.py
    python src/chat.py --lang hindi
    python src/chat.py --rebuild
"""

import argparse
import logging
import sys
from pathlib import Path

# support both `python src/chat.py` and `python -m src.chat`
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag import HybridRAG
from src.text_processor import process as process_chunks

log = logging.getLogger(__name__)

LANG_MAP = {"en": "english", "hi": "hindi", "mr": "marathi", "sa": "sanskrit"}
HELP_TEXT = (
    "Commands:\n"
    "  quit / exit / q    - exit\n"
    "  reset              - clear conversation history\n"
    "  lang <en|hi|mr|sa> - switch response language\n"
    "  help               - show this\n"
)


def _ensure_index(rag: HybridRAG, chunks_path: str, rebuild: bool) -> None:
    index_exists = Path("output/vector_store/index.pkl").exists()
    chunks_exist = Path(chunks_path).exists()

    if rebuild or not index_exists:
        if not chunks_exist:
            log.info("Chunks not found, generating from output/ocr/ ...")
            process_chunks("output/ocr", chunks_path)
        log.info("Building search index ...")
        rag.build()
    else:
        rag.load()


def main() -> None:
    logging.basicConfig(level=logging.WARNING)

    parser = argparse.ArgumentParser(description="Chat with your manuscript")
    parser.add_argument(
        "--lang",
        default="english",
        choices=["english", "hindi", "marathi", "sanskrit"],
        help="Response language (default: english)",
    )
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild indices")
    parser.add_argument("--chunks", default="output/chunks.json")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    rag = HybridRAG(chunks_path=args.chunks)
    _ensure_index(rag, args.chunks, args.rebuild)

    lang = args.lang
    print("\nManuscript Q&A System")
    print(f"Language: {lang}  |  type 'help' for commands\n")

    while True:
        try:
            raw = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not raw:
            continue

        low = raw.lower()

        if low in ("quit", "exit", "q"):
            break

        if low == "help":
            print(HELP_TEXT)
            continue

        if low == "reset":
            rag.reset()
            print("History cleared.")
            continue

        if low.startswith("lang "):
            token = low.split(None, 1)[1]
            lang = LANG_MAP.get(token, token)
            print(f"Language -> {lang}")
            continue

        result = rag.query(raw, lang=lang, top_k=args.top_k)
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources: {result['sources']}\n")


if __name__ == "__main__":
    main()
