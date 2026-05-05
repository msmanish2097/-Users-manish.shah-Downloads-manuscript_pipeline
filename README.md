# Sanskrit Manuscript Conversational Pipeline

End-to-end system: OCR → chunking → hybrid RAG → multilingual Q&A + TTS.
Built for Devanagari script manuscripts (Sanskrit / Hindi / Marathi).

---

## Setup

**Requirements**: Python 3.10+, Anthropic API key

```bash
git clone <repo>
cd manuscript_pipeline
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-..."
```

---

## Usage

### 1. OCR — extract text from images

```bash
python src/ocr.py data/images output/ocr
```

Outputs `output/ocr/page_N.txt`. Skips pages that are already processed; use `--no-cache` to re-run.

### 2. Chunking — prepare text for retrieval

```bash
python src/text_processor.py output/ocr output/chunks.json
```

### 3. Build search index

```bash
python src/rag.py build
```

Builds TF-IDF (char n-gram) dense index + BM25 sparse index, saved under `output/vector_store/`.

### 4a. CLI chat

```bash
python src/chat.py
python src/chat.py --lang hindi
python src/chat.py --rebuild       # force rebuild index
```

In-session commands: `reset`, `lang <en|hi|mr|sa>`, `quit`

### 4b. Streamlit UI

```bash
streamlit run src/app.py
```

### Evaluation

```bash
python src/evaluate.py
```

Outputs `evaluation_results.json` with OCR CER and RAG P@5 / R@5 / topic coverage.

---

## Model and Tool Choices

| Component | Choice | Why |
|---|---|---|
| OCR | Claude Vision (claude-opus-4-5) | Best CER on printed Devanagari; handles layout, ligatures, and ambiguous aksharas zero-shot |
| Embeddings | TF-IDF char bigrams/trigrams | Offline, no API cost; character n-grams naturally handle Devanagari morphology and sandhi overlap |
| Production embeddings | voyage-multilingual-2 | Cross-lingual alignment; swap in by replacing `_dense()` in `rag.py` |
| Sparse search | BM25 (rank-bm25) | Exact Sanskrit term matching; complements dense semantic search |
| Fusion | Reciprocal Rank Fusion | Parameter-free; robust across corpora |
| Vector store | FAISS / sklearn fallback | In-process, zero infra; switch to Qdrant/pgvector at scale |
| LLM | claude-sonnet-4-5 | Strong Sanskrit/Ayurvedic comprehension; reliable multilingual output |
| TTS | gTTS | Lightweight; supports hi/mr/en |
| UI | Streamlit | Fast to ship |

---

## Assumptions

- Manuscript images are reasonably clean (printed Devanagari, not handwritten)
- Queries can be in English; responses configurable to English / Hindi / Marathi / Sanskrit
- Demo runs on 5–10 pages; architecture is designed to scale to 1M+ pages (see `architecture.md`)

## Limitations

- **TF-IDF embeddings** have no cross-lingual alignment — English query for Sanskrit terms may miss relevant chunks. Replace with `voyage-multilingual-2` for production.
- **gTTS prosody** is robotic for Sanskrit; Google WaveNet / Azure Neural TTS would be significantly better.
- **Sandhi** (phonetic merging in Sanskrit) is partially handled via character n-grams but not resolved.
- **Small corpus** (5 pages) makes retrieval easy; evaluation metrics will be more meaningful at 100+ pages.

---

## Project Structure

```
manuscript_pipeline/
├── README.md
├── architecture.md
├── evaluation.md
├── requirements.txt
├── src/
│   ├── ocr.py              # Vision API OCR
│   ├── text_processor.py   # Verse-aware chunking
│   ├── rag.py              # Hybrid RAG (TF-IDF + BM25 + RRF)
│   ├── chat.py             # CLI interface
│   ├── app.py              # Streamlit UI
│   ├── tts.py              # Text-to-Speech
│   └── evaluate.py         # OCR CER + RAG metrics
├── data/
│   ├── images/             # Input manuscript images
│   └── reference_text/     # Ground truth for CER evaluation
├── output/
│   ├── ocr/                # Extracted text
│   ├── vector_store/       # FAISS + BM25 index
│   └── audio/              # TTS output
└── sample_outputs/
    └── query_results.json
```
