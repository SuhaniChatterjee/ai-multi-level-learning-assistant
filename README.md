---
title: Concept Tutor
emoji: 📚
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.31.0
app_file: app.py
pinned: false
license: mit
short_description: RAG tutor with hybrid search, reranking and citations
---

# Concept Tutor — Production RAG for Multi-Level Concept Explanation

Upload documents, ask questions, and get an explanation at the level you choose —
**Explain Like I'm Five**, **School**, **College**, **Interview**, **Research**,
**Teacher**, or **Coding Mentor** — grounded in your sources, with citations.

**Live demo:** [concept-tutor.streamlit.app](https://concept-tutor.streamlit.app)

**Stack:** Python · LangChain · FAISS · sentence-transformers · Streamlit,
with a hosted Gemini model (through LangChain) for generation.

| Component | Implementation |
|---|---|
| Chunking | Context-aware: heading/section-aware, semantic (topic-shift) boundaries, tables and code kept whole, parent-child linking; LangChain `RecursiveCharacterTextSplitter` for size-bounded splits |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector index | FAISS (`IndexFlatIP` over normalised vectors = exact cosine) |
| Hybrid retrieval | BM25 (implemented from scratch) + dense FAISS search, fused with Reciprocal Rank Fusion |
| Reranking | sentence-transformers cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Query rewriting | History-aware rewriting, expansion, multi-query, HyDE |
| Generation | LangChain `ChatOpenAI` against Gemini's OpenAI-compatible API; 7 explanation levels from ELI5 to Interview and beyond |
| Grounding | Enforced `[n]` citations to document/page/section, groundedness score, extractive fallback |

| Measured | Value |
|---|---|
| Retrieval latency (hybrid BM25 + FAISS + RRF), 1k–5k chunks | **p50 ~5 ms** |
| Retrieval + cross-encoder rerank, 1k–5k chunks | **p50 ~38 ms, p95 < 300 ms** |
| Live app, full question including rerank (warm) | **~190 ms** |
| Seed-corpus retrieval eval | Recall@5 0.97 · MRR 1.0 · NDCG@5 1.0 |
| Tests | 201, run in CI on every push and pull request |

(`python scripts/benchmark.py`, `python scripts/evaluate.py`. The seed corpus is
small, so the eval numbers show the pipeline works rather than how it ranks at
scale; the benchmark measures latency at scale.)

---

## Why this is not a toy RAG

Most RAG demos are: split text every 500 characters → embed → cosine search →
stuff into a prompt. That breaks in predictable ways. This system addresses each
failure mode explicitly:

| Failure mode | What this does about it |
|---|---|
| Fixed-size chunking cuts sentences in half, destroying embedding semantics | **Context-aware chunking** — respects section, paragraph and sentence boundaries; tables and code blocks are never split |
| Dense search misses exact tokens (error codes, function names, acronyms) | **Hybrid retrieval** — BM25 + dense, fused with Reciprocal Rank Fusion |
| Bi-encoder ranking is imprecise because query and document never interact | **Cross-encoder reranking** — retrieve 20 cheaply, rerank to 5 precisely |
| Follow-up questions ("why is that?") retrieve nothing useful | **Query rewriting** into standalone questions, plus multi-query fusion and HyDE |
| Irrelevant sentences in retrieved chunks dilute the context window | **Contextual compression** — sentence-level relevance filtering |
| A chunk in isolation has no idea what it is about | **Parent-child retrieval** — search small, read big; every chunk carries its heading breadcrumb |
| The model invents facts and you cannot tell | **Groundedness scoring** — measured per answer; unsupported answers are flagged |
| The model cites nothing, so answers are unverifiable | **Enforced citations** — `[n]` markers resolved to document, page, section, confidence |
| A malicious PDF says "ignore previous instructions" | **Prompt-injection defence** — retrieved text is fenced, instruction-like spans neutralised |
| A weak local model emits fluent nonsense | **Extractive fallback** — when groundedness collapses, the answer is composed from source sentences instead |

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingestion (write path)"]
        A[PDF · DOCX · PPTX · MD · HTML · CSV · TXT · Images · URLs] --> B[Loader registry]
        B --> C[Validation<br/>size · extension · magic bytes]
        C --> D[Context-aware chunking<br/>section → sentence → semantic]
        D --> E[Parent-child linking]
        E --> F[Batch embedding + cache]
        F --> G[(Vector store<br/>FAISS · NumPy · Chroma)]
    end

    subgraph Query["Query (read path)"]
        Q[User question] --> R[Adaptive gate]
        R --> S[Query transform<br/>rewrite · expand · multi-query · HyDE · self-query]
        S --> T1[Dense retrieval]
        S --> T2[BM25 retrieval]
        T1 --> U[Reciprocal Rank Fusion]
        T2 --> U
        U --> V[Cross-encoder rerank<br/>MMR fallback]
        V --> W[Injection sanitisation]
        W --> X[Contextual compression]
        X --> Y[Prompt builder<br/>7 explanation modes]
        Y --> Z[LLM<br/>Ollama · Gemini/OpenAI-compatible · transformers]
        Z --> AA{Grounded?}
        AA -- yes --> AB[Answer + citations]
        AA -- no --> AC[Extractive fallback] --> AB
    end

    G -.-> T1
    G -.-> T2
    AB --> AD[Sources · confidence · pipeline trace]
```

### Module layout

```
backend/
  config/       dataclass config + YAML + RAG_* env overrides
  utils/        domain types, structured logging & tracing, text, security
  ingestion/    loaders (8 formats), context-aware chunking, write-path service
  embeddings/   batching, on-disk cache, asymmetric query/doc prefixes
  vectorstore/  FAISS (default) · NumPy (no deps) · Chroma, one interface
  retriever/    Okapi BM25 (from scratch), dense, hybrid + RRF
  reranker/     sentence-transformers cross-encoder; ONNX and MMR fallbacks
  llm/          Ollama · hosted OpenAI-compatible API · local transformers · HF endpoint, auto-detected
  prompts/      7 modes, citation enforcement, injection-hardened templates
  memory/       window + summary-buffer conversation memory
  pipelines/    orchestration, query transforms, compression, citations, extractive
  evaluation/   Precision@K, Recall@K, MRR, NDCG, faithfulness, groundedness
  api/          FastAPI service
frontend/       Streamlit UI with retrieval inspector and pipeline trace
```

---

## Quickstart

```bash
pip install -r requirements.txt
```

Run the UI:

```bash
streamlit run frontend/app.py
```

Or the API:

```bash
uvicorn backend.api.main:app --reload
```

Index documents from the command line:

```bash
python scripts/ingest.py data/seed --stats
```

Ask a question from the command line:

```bash
python scripts/ask.py "Why combine BM25 with dense search?" --mode Interview
```

No API keys are required. On first run the embedding model (~90 MB) and the
local LLM download automatically; after that the system works fully offline.

---

## Using a stronger LLM (recommended)

The default local model, `google/flan-t5-base`, is small enough to run anywhere
but produces weak prose — when its output fails the groundedness check, the
pipeline falls back to composing the answer from source sentences, which is
correct and cited but less fluent.

For genuinely good answers, run [Ollama](https://ollama.com) locally:

```bash
ollama pull llama3.1:8b
```

Or use a hosted model with a free API key (Google AI Studio for Gemini, or any
OpenAI-compatible endpoint):

```bash
export GEMINI_API_KEY=...                       # or LLM_API_KEY
export RAG_LLM__API_MODEL=auto                  # default: newest Flash model the key can use
export RAG_LLM__API_BASE_URL=https://...        # optional, for non-Gemini APIs
```

The provider layer auto-detects a running Ollama daemon first, then a hosted
API key, then the local transformers model. To pin Ollama explicitly:

```bash
export RAG_LLM__PROVIDER=ollama
export RAG_LLM__OLLAMA_MODEL=llama3.1:8b
```

---

## Configuration

Every parameter is configurable, with precedence
`argument > environment variable > config.yaml > default`.

Environment variables use `RAG_<SECTION>__<FIELD>`:

```bash
export RAG_RETRIEVAL__TOP_K=30
export RAG_CHUNKING__CHUNK_SIZE=1200
export RAG_EMBEDDING__MODEL_NAME=BAAI/bge-base-en-v1.5
export RAG_VECTOR_STORE__BACKEND=numpy     # default is faiss
export RAG_LLM__TEMPERATURE=0.2
```

Or `config.yaml` at the repo root:

```yaml
chunking:
  chunk_size: 900
  chunk_overlap: 150
  strategy: auto          # recursive | markdown | sentence | semantic | auto
retrieval:
  top_k: 20               # candidates per retriever
  final_k: 5              # chunks sent to the LLM
  hybrid_enabled: true
  rrf_k: 60
reranker:
  model_name: BAAI/bge-reranker-base
llm:
  provider: auto          # auto | ollama | transformers | hf_endpoint
  temperature: 0.3
```

Key sections: `paths`, `ingestion`, `chunking`, `embedding`, `vector_store`,
`retrieval`, `reranker`, `query_transform`, `compression`, `llm`, `memory`,
`observability`, `security`.

---

## Supported formats

PDF · DOCX · PPTX · Markdown · HTML · TXT · CSV/TSV · PNG/JPG/WEBP/BMP/TIFF · Web URLs

DOCX and PPTX are parsed with the standard library only (OOXML is ZIP + XML), so
no extra dependency is needed. Images use OCR and vision captioning when
available and degrade to an indexed metadata stub when not.

---

## Evaluation

```bash
python scripts/evaluate.py --dataset data/eval/golden.json
```

Reports retrieval metrics (Precision@K, Recall@K, MRR, NDCG, Hit Rate) and
generation metrics (context precision, faithfulness, answer relevancy,
groundedness). All metrics are computed with local embeddings and heuristics —
there is no LLM-judge API bill.

---

## Deployment

Deploy free to **Streamlit Community Cloud**. The deployed app runs the same
stack as local runs (sentence-transformers embeddings and cross-encoder, FAISS,
LangChain) on CPU PyTorch, at about 0.75 GB resident memory. The only thing it
cannot hold is a local LLM, so:

- **LLM:** a hosted Gemini model when `GEMINI_API_KEY` is set in the app's
  Secrets, so each explanation level genuinely rewrites the answer. Without a
  key, answers are composed extractively from source sentences (grounded and
  cited).

Every generated answer still passes the groundedness gate; if the hosted model
fails or drifts from the sources, the pipeline falls back to an extractive,
cited answer.

(HuggingFace Spaces now requires a paid plan for anything but Static Spaces, so
it is no longer a free option — the Spaces config is still in the repo if you
have PRO.)

Full instructions: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

---

## Testing

```bash
pip install -r requirements.txt pytest httpx PyYAML python-dotenv
pytest -q
```

201 tests cover ingestion (formats, chunking, security limits), retrieval (BM25,
fusion, vector store), reranking, the hosted LLM client, the RAG pipeline and
security (prompt-injection filtering, SSRF, upload validation). CI runs them on
Python 3.11 and 3.12, then indexes the seed corpus and runs the retrieval eval.

## History

Version 1 (Feb–Apr 2026) was a small group project: a FAISS + LangChain
pipeline with three explanation levels. Version 2 is a ground-up rebuild into
the modular system described here.

---

## Security

Uploads are validated by size, extension allow-list and magic-byte sniffing
before any parser runs. HTML is sanitised. URL fetching blocks private and
loopback addresses (SSRF). OOXML archives are checked against a decompression
budget (zip bombs). Retrieved document text is treated as untrusted:
instruction-like spans are neutralised and credential-shaped strings redacted
before anything reaches the model.

---

## License

MIT — see [LICENSE](LICENSE).
