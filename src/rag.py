"""
Hybrid RAG pipeline: TF-IDF (char n-gram dense) + BM25 (sparse) fused via RRF.

Dense embeddings use character bigrams/trigrams which naturally capture
Devanagari morphology without needing a multilingual sentence encoder.
For production with cross-lingual queries, swap in voyage-multilingual-2.
"""

import argparse
import json
import logging
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import time

import anthropic
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from rank_bm25 import BM25Okapi
    _HAS_BM25 = True
except ImportError:
    _HAS_BM25 = False

log = logging.getLogger(__name__)

INDEX_FILE = "output/vector_store/index.pkl"

_SYSTEM = """You are a scholar of Ayurvedic texts and Sanskrit manuscripts.
Answer questions using only the provided manuscript context.
If the manuscript does not address the question, say so explicitly.
Always cite which page(s) your answer draws from.
When asked to respond in Hindi or Marathi, use Devanagari script."""


def _tokenize(text: str) -> list[str]:
    """Character bigrams — better than whitespace for Devanagari sandhi."""
    tokens = text.split()
    out: list[str] = []
    for tok in tokens:
        if len(tok) >= 2:
            out.extend(tok[i:i+2] for i in range(len(tok) - 1))
        else:
            out.append(tok)
    return out or tokens.split()


class HybridRAG:
    def __init__(
        self,
        chunks_path: str = "output/chunks.json",
        index_path: str = INDEX_FILE,
    ):
        self.chunks_path = chunks_path
        self.index_path = Path(index_path)
        self.chunks: list[dict[str, Any]] = []
        self.texts: list[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.bm25 = None
        self.history: list[dict[str, str]] = []
        self._client: Optional[anthropic.Anthropic] = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise EnvironmentError("ANTHROPIC_API_KEY not set")
            self._client = anthropic.Anthropic(api_key=key)
        return self._client

    # ------------------------------------------------------------------ build

    def build(self) -> None:
        with open(self.chunks_path, encoding="utf-8") as fh:
            self.chunks = json.load(fh)

        self.texts = [c["text"] for c in self.chunks]
        log.info("Building index on %d chunks ...", len(self.texts))

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 3),
            max_features=50_000,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        if _HAS_BM25:
            tokenized = [_tokenize(t) for t in self.texts]
            self.bm25 = BM25Okapi(tokenized)
        else:
            log.warning("rank-bm25 not available; using TF-IDF only")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "wb") as fh:
            pickle.dump({
                "chunks": self.chunks,
                "texts": self.texts,
                "vectorizer": self.vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
                "bm25": self.bm25,
            }, fh)
        log.info("Index saved to %s", self.index_path)

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"No index at {self.index_path}. Run: python src/rag.py build"
            )
        with open(self.index_path, "rb") as fh:
            data = pickle.load(fh)
        self.chunks = data["chunks"]
        self.texts = data["texts"]
        self.vectorizer = data["vectorizer"]
        self.tfidf_matrix = data["tfidf_matrix"]
        self.bm25 = data.get("bm25")
        log.info("Loaded index: %d chunks", len(self.chunks))

    # --------------------------------------------------------------- retrieval

    def _dense(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        qv = self.vectorizer.transform([query])
        scores = cosine_similarity(qv, self.tfidf_matrix).flatten()
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]

    def _sparse(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]

    def _rrf(
        self,
        dense: list[tuple[int, float]],
        sparse: list[tuple[int, float]],
        k: int = 60,
        w_dense: float = 0.6,
        w_sparse: float = 0.4,
    ) -> list[tuple[int, float]]:
        acc: dict[int, float] = defaultdict(float)
        for rank, (doc_id, _) in enumerate(dense):
            acc[doc_id] += w_dense / (k + rank + 1)
        for rank, (doc_id, _) in enumerate(sparse):
            acc[doc_id] += w_sparse / (k + rank + 1)
        return sorted(acc.items(), key=lambda x: x[1], reverse=True)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        dense_res = self._dense(query, k=min(10, len(self.chunks)))
        sparse_res = self._sparse(query, k=min(10, len(self.chunks)))

        if sparse_res:
            ranked = self._rrf(dense_res, sparse_res)
        else:
            ranked = dense_res

        results = []
        for doc_id, score in ranked[:top_k]:
            chunk = dict(self.chunks[doc_id])
            chunk["_score"] = round(score, 6)
            results.append(chunk)
        return results

    # --------------------------------------------------------------- generation

    def _lang_instruction(self, lang: str) -> str:
        return {
            "hindi":   "Respond in Hindi using Devanagari script.",
            "marathi": "Respond in Marathi using Devanagari script.",
            "english": "Respond in English.",
            "sanskrit": "Respond in Sanskrit with an English translation.",
        }.get(lang.lower(), "Respond in English.")

    def generate(self, query: str, chunks: list[dict], lang: str = "english", retries: int = 6) -> str:
        ctx_parts = [f"[{c['metadata']['page_name']}]\n{c['text']}" for c in chunks]
        context = "\n\n---\n\n".join(ctx_parts)

        user_msg = (
            f"Manuscript context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"{self._lang_instruction(lang)}"
        )
        self.history.append({"role": "user", "content": user_msg})

        for attempt in range(retries):
            try:
                resp = self.client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=1024,
                    system=_SYSTEM,
                    messages=self.history,
                )
                break
            except anthropic.RateLimitError:
                wait = 2 ** attempt * 4
                log.warning("Rate limited (attempt %d/%d), waiting %ds ...", attempt + 1, retries, wait)
                time.sleep(wait)
        else:
            raise RuntimeError("Generation failed after all retries")

        answer = resp.content[0].text
        self.history.append({"role": "assistant", "content": answer})

        if len(self.history) > 20:
            self.history = self.history[-20:]

        return answer

    # ------------------------------------------------------------------- query

    def query(
        self,
        question: str,
        lang: str = "english",
        top_k: int = 5,
    ) -> dict[str, Any]:
        chunks = self.retrieve(question, top_k=top_k)
        answer = self.generate(question, chunks, lang=lang)
        sources = sorted({c["metadata"]["page_name"] for c in chunks})
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "chunks_used": len(chunks),
        }

    def reset(self) -> None:
        self.history.clear()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sys.path.insert(0, str(Path(__file__).parent.parent))

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("build", help="Build search index from output/chunks.json")

    qp = sub.add_parser("query", help="Run a single query")
    qp.add_argument("question")
    qp.add_argument("--lang", default="english")
    qp.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    rag = HybridRAG()
    if args.cmd == "build":
        rag.build()
    elif args.cmd == "query":
        rag.load()
        result = rag.query(args.question, lang=args.lang, top_k=args.top_k)
        print(f"\nAnswer:\n{result['answer']}\n\nSources: {result['sources']}")
    else:
        parser.print_help()
