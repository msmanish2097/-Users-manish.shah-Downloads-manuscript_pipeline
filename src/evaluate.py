"""
Evaluation suite: OCR (CER) + RAG (Precision@k, Recall@k, topic coverage).
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OCR evaluation
# ---------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[lb]


def cer(hypothesis: str, reference: str) -> float:
    h = "".join(hypothesis.split())
    r = "".join(reference.split())
    if not r:
        return 0.0
    return levenshtein(h, r) / len(r)


def evaluate_ocr(ocr_dir: str, reference_dir: str) -> dict:
    ocr_path = Path(ocr_dir)
    ref_path = Path(reference_dir)

    page_results = {}
    for ref_file in sorted(ref_path.glob("*.txt")):
        page = ref_file.stem
        ocr_file = ocr_path / f"{page}.txt"
        if not ocr_file.exists():
            log.warning("Missing OCR output for %s", page)
            continue

        reference = ref_file.read_text(encoding="utf-8")
        hypothesis = ocr_file.read_text(encoding="utf-8")
        score = cer(hypothesis, reference)
        ref_chars = len("".join(reference.split()))
        page_results[page] = {"cer": round(score, 4), "ref_chars": ref_chars}
        log.info("  %s  CER=%.4f  (%d chars)", page, score, ref_chars)

    if not page_results:
        return {"error": "No matching pages found"}

    avg_cer = np.mean([v["cer"] for v in page_results.values()])
    return {
        "pages": page_results,
        "avg_cer": round(float(avg_cer), 4),
        "num_pages": len(page_results),
    }


# ---------------------------------------------------------------------------
# RAG evaluation queries
# ---------------------------------------------------------------------------

EVAL_QUERIES = [
    {
        "query": "What is this manuscript about?",
        "relevant_pages": ["page_1"],
        "expected_topics": ["ayurveda", "life", "health", "body", "soul"],
    },
    {
        "query": "What are the three doshas?",
        "relevant_pages": ["page_2"],
        "expected_topics": ["vata", "pitta", "kapha", "balance", "movement"],
    },
    {
        "query": "What does the manuscript say about diet and food?",
        "relevant_pages": ["page_3"],
        "expected_topics": ["diet", "food", "health", "disease", "strength"],
    },
    {
        "query": "What is the prescribed daily routine?",
        "relevant_pages": ["page_4"],
        "expected_topics": ["morning", "exercise", "bathing", "hygiene", "strength"],
    },
    {
        "query": "What causes disease according to this manuscript?",
        "relevant_pages": ["page_5"],
        "expected_topics": ["dosha", "imbalance", "diet", "lifestyle"],
    },
    {
        "query": "How can disease be cured?",
        "relevant_pages": ["page_5"],
        "expected_topics": ["treatment", "balance", "dosha", "proper"],
    },
    {
        "query": "Explain the concept of Ayurveda as defined in the first section",
        "relevant_pages": ["page_1"],
        "expected_topics": ["life", "knowledge", "body", "senses", "soul"],
    },
]


def precision_at_k(retrieved_pages: list[str], relevant_pages: list[str]) -> float:
    if not retrieved_pages:
        return 0.0
    hits = sum(1 for p in retrieved_pages if p in relevant_pages)
    return hits / len(retrieved_pages)


def recall_at_k(retrieved_pages: list[str], relevant_pages: list[str]) -> float:
    if not relevant_pages:
        return 1.0
    hits = sum(1 for p in relevant_pages if p in retrieved_pages)
    return hits / len(relevant_pages)


def topic_coverage(answer: str, topics: list[str]) -> float:
    ans_lower = answer.lower()
    found = sum(1 for t in topics if t.lower() in ans_lower)
    return found / len(topics) if topics else 0.0


def evaluate_retrieval(rag, queries: list[dict], top_k: int = 5) -> dict:
    results = []
    for item in queries:
        chunks = rag.retrieve(item["query"], top_k=top_k)
        retrieved_pages = [c["metadata"]["page_name"] for c in chunks]

        p_at_k = precision_at_k(retrieved_pages, item["relevant_pages"])
        r_at_k = recall_at_k(retrieved_pages, item["relevant_pages"])

        results.append({
            "query": item["query"],
            "relevant_pages": item["relevant_pages"],
            "retrieved_pages": retrieved_pages,
            "precision_at_k": round(p_at_k, 3),
            "recall_at_k": round(r_at_k, 3),
        })

    avg_p = np.mean([r["precision_at_k"] for r in results])
    avg_r = np.mean([r["recall_at_k"] for r in results])

    return {
        "per_query": results,
        "avg_precision_at_k": round(float(avg_p), 3),
        "avg_recall_at_k": round(float(avg_r), 3),
    }


def evaluate_answers(rag, queries: list[dict], lang: str = "english") -> dict:
    results = []
    for item in queries:
        result = rag.query(item["query"], lang=lang)
        coverage = topic_coverage(result["answer"], item["expected_topics"])
        results.append({
            "query": item["query"],
            "answer": result["answer"],
            "sources": result["sources"],
            "topic_coverage": round(coverage, 3),
            "expected_topics": item["expected_topics"],
        })

    avg_cov = np.mean([r["topic_coverage"] for r in results])
    return {
        "per_query": results,
        "avg_topic_coverage": round(float(avg_cov), 3),
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_full_evaluation(
    ocr_dir: str = "output/ocr",
    reference_dir: str = "data/reference_text",
    chunks_path: str = "output/chunks.json",
    output_path: str = "evaluation_results.json",
) -> dict:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.rag import HybridRAG

    full: dict = {}

    log.info("--- OCR Evaluation ---")
    if Path(reference_dir).exists():
        full["ocr"] = evaluate_ocr(ocr_dir, reference_dir)
        log.info("Avg CER: %.4f", full["ocr"].get("avg_cer", -1))
    else:
        log.warning("No reference text found at %s, skipping OCR eval", reference_dir)

    log.info("--- RAG Evaluation ---")
    rag = HybridRAG(chunks_path=chunks_path)
    try:
        rag.load()
    except FileNotFoundError:
        log.info("Index not found, building ...")
        rag.build()

    full["retrieval"] = evaluate_retrieval(rag, EVAL_QUERIES)
    log.info(
        "P@5=%.3f  R@5=%.3f",
        full["retrieval"]["avg_precision_at_k"],
        full["retrieval"]["avg_recall_at_k"],
    )

    log.info("--- Answer Quality ---")
    full["answer_quality"] = evaluate_answers(rag, EVAL_QUERIES)
    log.info("Avg topic coverage: %.3f", full["answer_quality"]["avg_topic_coverage"])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(full, fh, ensure_ascii=False, indent=2)
    log.info("Results saved to %s", output_path)

    return full


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_full_evaluation()
