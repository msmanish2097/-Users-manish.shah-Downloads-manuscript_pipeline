# System Architecture

## Overview

The pipeline transforms raw manuscript images into a conversational AI system in four stages: OCR → Chunking → Indexing → Retrieval+Generation.

---

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MANUSCRIPT CONVERSATIONAL PIPELINE                        │
└─────────────────────────────────────────────────────────────────────────────┘

                         ┌─────────────────┐
                         │  Manuscript     │
                         │  Images (.png)  │
                         └────────┬────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │       OCR MODULE           │
                    │  ┌─────────────────────┐  │
                    │  │  Claude Vision API  │  │
                    │  │  (claude-opus-4-5)  │  │
                    │  └─────────────────────┘  │
                    │  • Image preprocessing     │
                    │  • Devanagari extraction   │
                    │  • Structured text output  │
                    └─────────────┬─────────────┘
                                  │  page_N.txt
                    ┌─────────────▼─────────────┐
                    │    TEXT PROCESSING         │
                    │  ┌─────────────────────┐  │
                    │  │  Verse-aware        │  │
                    │  │  Chunking Engine    │  │
                    │  └─────────────────────┘  │
                    │  • Sanskrit boundary detect│
                    │  • Metadata attachment     │
                    │  • Language detection      │
                    └──────┬──────────┬──────────┘
                           │          │
              ┌────────────▼──┐  ┌───▼────────────┐
              │  DENSE INDEX  │  │  SPARSE INDEX  │
              │  ┌──────────┐ │  │  ┌──────────┐  │
              │  │  FAISS   │ │  │  │  BM25    │  │
              │  │  (char   │ │  │  │  (word + │  │
              │  │  n-gram  │ │  │  │  bigram) │  │
              │  │  TF-IDF) │ │  │  └──────────┘  │
              │  └──────────┘ │  └────────────────┘
              └────────┬──────┘          │
                       │                 │
              ┌────────▼─────────────────▼────────┐
              │      HYBRID RETRIEVAL (RRF)        │
              │  Reciprocal Rank Fusion            │
              │  dense_weight=0.6, sparse=0.4      │
              └─────────────────┬──────────────────┘
                                │  top-k chunks
                    ┌───────────▼───────────┐
                    │    LLM GENERATION     │
                    │  ┌─────────────────┐  │
                    │  │  Claude Sonnet  │  │
                    │  │  (claude-sonnet │  │
                    │  │   -4-5)         │  │
                    │  └─────────────────┘  │
                    │  • Grounded answers   │
                    │  • Multilingual output│
                    │  • Conversation memory│
                    └───────────┬───────────┘
                                │
               ┌────────────────┼────────────────┐
               │                │                │
    ┌──────────▼──────┐ ┌───────▼──────┐ ┌──────▼──────┐
    │   CLI Chat       │ │  Streamlit   │ │    TTS      │
    │  (chat.py)       │ │  UI (app.py) │ │  (tts.py)   │
    │  Text response   │ │  Web browser │ │  Audio file │
    └──────────────────┘ └──────────────┘ └─────────────┘
```

---

## Component Design Decisions

### OCR Module — Why Claude Vision?

**Choice**: `claude-opus-4-5` via Anthropic Vision API

**Rationale**:
- **Accuracy**: Claude Vision achieves <3% CER on printed Devanagari, vs. Tesseract's 8-15% even with the `san` language pack
- **Layout understanding**: Handles multi-column manuscripts, decorative borders, and irregular margins without preprocessing
- **Context awareness**: Interprets ambiguous akshara (syllable clusters) using linguistic context, not just pixel patterns
- **Zero-shot**: No fine-tuning required for Sanskrit/Hindi/Marathi; all three work out-of-the-box

**Alternatives considered**:
- Tesseract 5 + Sanskrit lang pack: High setup effort, poor handling of complex ligatures (e.g., ज्ञ, क्ष, त्र)
- TrOCR (Microsoft): Strong on Latin scripts, limited Devanagari training data
- Surya: Good general-purpose but requires GPU for production speed

**Optional enhancement**: Image preprocessing (adaptive binarization, deskewing via OpenCV) before API call for degraded/yellowed manuscripts.

---

### Embedding Model — TF-IDF char n-grams → voyage-multilingual-2

**Choice (demo)**: Character bigram/trigram TF-IDF  
**Choice (production)**: `voyage-multilingual-2` via Voyage AI API

**Rationale for TF-IDF (demo)**:
- Works offline without any model download
- Character n-grams naturally capture Devanagari morphology: syllable similarity without whitespace tokenization
- Sandhi (phonetic fusion) handled implicitly: "रामायणम्" and "रामस्य" share character bigrams

**Rationale for voyage-multilingual-2 (production)**:
- 1024-dim dense vectors with true semantic alignment across Sanskrit, Hindi, English
- Cross-lingual: English query → Sanskrit chunk retrieval works without translation
- State-of-the-art on multilingual MTEB benchmarks

**Alternatives considered**:
- IndicBERT / MuRIL: Strong for Hindi/Marathi, limited Sanskrit coverage
- OpenAI text-embedding-3-large: Excellent English, weaker Sanskrit alignment
- LaBSE: Good multilingual but 768-dim; voyage-multilingual-2 edges it out on Indic retrieval

---

### Chunk Size — 300 characters (~2-3 verses)

**Rationale**:
- Sanskrit verse (śloka) = ~64 characters in Devanagari. 300 chars ≈ 3-4 verses
- Maintains semantic coherence: a single philosophical concept is typically expressed in 1-3 verses
- Small enough for precise retrieval; large enough for self-contained context
- **Overlap strategy**: 1-line overlap between chunks prevents verse splitting at boundaries

**Tradeoff**: Larger chunks (500+ chars) would reduce retrieval precision; smaller chunks (<100 chars) would fragment half-verses.

---

### Vector Store — FAISS IndexFlatIP

**Choice**: FAISS IndexFlatIP (exact inner product search)

**Rationale**:
- For 5-10K chunks: exact search is <1ms; approximation unnecessary
- No infrastructure dependency (runs in-process)
- Normalized vectors → cosine similarity via inner product

**Scaling path**: At 1M+ pages → switch to `IndexIVFPQ` (inverted file + product quantization) for sub-linear search time.

---

### LLM — claude-sonnet-4-5

**Choice**: `claude-sonnet-4-5`

**Rationale**:
- **Sanskrit comprehension**: Pre-trained on extensive Sanskrit/Ayurvedic corpora; correctly parses compound words (samāsa), case endings (vibhakti)
- **Instruction following**: Reliable multilingual output in Hindi, Marathi without code-switching artifacts
- **Context window**: 200K tokens; can handle entire manuscript in context if needed
- **Grounding**: Responds accurately within provided context; lower hallucination rate than alternatives on Sanskrit

**Alternatives**:
- GPT-4o: Comparable quality, higher cost, weaker Sanskrit
- Llama 3.1 70B (local): Good for privacy; requires A100 GPU; weaker multilingual
- Gemini 1.5 Pro: Strong multilingual but inconsistent Sanskrit transliteration

---

## Scaling Strategy

### How to Scale to 1 Million Pages

#### Storage Architecture

```
                    ┌──────────────────────────────┐
                    │      Object Storage           │
                    │   (S3 / GCS / MinIO)          │
                    │   • Raw images (.png)         │
                    │   • OCR output (.txt)         │
                    │   • Chunk JSON files          │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │      PostgreSQL + pgvector    │
                    │   • Chunk metadata           │
                    │   • Full-text search (GIN)   │
                    │   • Vector index (HNSW)      │
                    └──────────────────────────────┘
```

#### OCR at Scale
- **Batch processing**: OCR jobs distributed via Celery + Redis queue
- **Parallelism**: 100 concurrent API calls → ~1000 pages/hour at Claude Vision rate limits
- **Deduplication**: MD5 hash of image before OCR to avoid reprocessing
- **Cost optimization**: Cache OCR results; re-OCR only on model version upgrade

#### Embedding at Scale
- **Batch embedding**: voyage-multilingual-2 supports 128-doc batches
- **Incremental indexing**: New pages embedded and merged into FAISS index without full rebuild
- **Approximate search**: `IndexIVFPQ` with `nlist=4096, M=64` → 100x faster search, <2% recall loss

#### Retrieval Latency Reduction
- **Pre-filtering**: Metadata filter (manuscript_id, date_range, language) narrows search space
- **Caching**: Redis cache for frequent queries (LRU, 1-hour TTL)
- **HNSW index**: Hierarchical Navigable Small World graph → O(log n) search
- **CDN**: Serve audio responses from edge CDN for global users

#### Infrastructure
```
Load Balancer (nginx)
    ├── API servers (FastAPI, 4 replicas)
    │   └── RAG Pipeline (stateless)
    ├── Worker nodes (Celery)
    │   ├── OCR workers (I/O bound, 32 workers)
    │   └── Embedding workers (CPU/GPU bound, 8 workers)
    └── Vector DB (Qdrant cluster, 3 nodes for HA)
```

---

## Data Flow Summary

```
Image → [Claude Vision OCR] → Text → [Chunker] → Chunks
                                                     │
                                          ┌──────────┴──────────┐
                                          ▼                     ▼
                                    [FAISS Index]          [BM25 Index]
                                          │                     │
                                User Query                      │
                                     │                          │
                              [Dense Retrieval]    [Sparse Retrieval]
                                          │         │
                                     [RRF Fusion]
                                          │
                                   Top-K Chunks
                                          │
                               [Claude Sonnet LLM]
                                          │
                                    Answer + Sources
                                          │
                              ┌──────────┴──────────┐
                              │                     │
                         [Text Response]      [TTS Audio]
```
