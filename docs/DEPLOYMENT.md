# Deployment

## Which host is actually free (as of this writing)

| Host | Free tier | Verdict |
|---|---|---|
| **Streamlit Community Cloud** | ~1 GB RAM, always free, public GitHub repo required | **Recommended.** The app is tuned to fit. |
| HuggingFace Spaces | Only **Static** Spaces are free; Gradio and Docker now require PRO | Not usable for free — a Streamlit/Python app needs compute |
| Render / Railway free tiers | 512 MB, spins down aggressively | Too small for PyTorch |

HuggingFace changed its pricing so that Spaces running compute need a paid plan.
The Spaces frontmatter and `app.py` entrypoint are still in this repo, so if you
ever take a PRO plan it deploys there unchanged — but the free path is
Streamlit Community Cloud.

---

## Keeping the build green

Free-tier deployments fail during **dependency install** more often than at
runtime, so `requirements.txt` is deliberately minimal: it lists only the
packages the Streamlit app imports unconditionally.

| File | Purpose |
|---|---|
| `requirements.txt` | Minimal set — what the UI and pipeline actually need |
| `requirements-api.txt` | Adds FastAPI / uvicorn / pydantic for the API service |
| `requirements-optional.txt` | Optional accelerators: FAISS, Chroma, PyMuPDF, lxml, OCR, YAML |

Everything in the optional file sits behind `try/except ImportError` and
degrades gracefully. This is verified: with FastAPI, lxml, LangChain splitters,
FAISS, Chroma, PyMuPDF and pytesseract all blocked at import time, the app still
boots in 0.7 s, seeds its index, and answers with citations at 430 MB RSS.

Two specific things that break free-tier builds, both avoided here:

* **PyTorch.** Even the CPU-only wheel is 427 MB, and it is the single most
  common cause of a failed free-tier install. The deployed app does not use it
  at all: the ONNX Runtime embedding backend runs the same MiniLM network in a
  17 MB runtime with a 23 MB int8 model. Measured side by side, retrieval
  results are **identical**, ingestion is 6x faster, and resident memory drops
  from 430 MB to 156 MB. Install `requirements-torch.txt` locally if you want
  sentence-transformers, cross-encoder reranking, or a local transformers LLM.
* **apt packages.** A `packages.txt` (for Tesseract OCR) adds an apt step that
  can itself return a non-zero exit code and fail the entire build. It has been
  removed — OCR is optional and unnecessary for the demo.

If the installer still returns a non-zero exit code, set the Python version to
**3.11** under the app's **Advanced settings**; the newest interpreters
occasionally lack wheels for a transitive dependency.

---

## The cloud profile

A free 1 GB container cannot hold a local LLM. When the app detects a managed
host (`CONCEPT_TUTOR_CLOUD=1`, or `SPACE_ID` on Spaces) it switches to a
**cloud profile**:

| Setting | Local default | Cloud profile | Why |
|---|---|---|---|
| LLM | `google/flan-t5-base` | **hosted Gemini** if `GEMINI_API_KEY` is in Secrets, else **extractive** | A local LLM needs ~1 GB. A hosted model lets the explanation levels genuinely rewrite answers; without a key, answers are composed from source sentences |
| Embeddings | sentence-transformers | **ONNX Runtime**, same MiniLM | No PyTorch: 17 MB runtime vs a 427 MB wheel, identical retrieval |
| Reranker | cross-encoder (torch) | **same cross-encoder on ONNX Runtime** | ~23 MB model, no torch; MMR only if it cannot be downloaded |
| Upload cap | 50 MB (CLI/API), 10 MB (web UI) | 10 MB | One visitor cannot exhaust the container |
| Index | persisted | seeded from `data/seed/` on boot | Managed storage is ephemeral |

Measured on this profile: **159 MB peak RSS, 1.0 s cold boot, 9-74 ms per query.**

### Secrets for the hosted model

In the app's **Settings → Secrets** on Streamlit Cloud:

```toml
GEMINI_API_KEY = "..."          # free key from aistudio.google.com/apikey
# RAG_LLM__API_MODEL = "gemini-2.5-flash"   # optional override
```

Without the key the app still works, in extractive mode.

This is a deliberate trade: the demo showcases the retrieval engineering —
hybrid search, RRF, cross-encoder reranking, citations, groundedness — which is
the substantive part, without pretending a 1 GB box can host a good generator.
Anyone running it locally with Ollama gets paraphrased answers too.

---

## Deploy to Streamlit Community Cloud

**1. Get the code onto `main`**

The work is on `feat/production-rag-upgrade`. Open a PR and merge:

```bash
open https://github.com/SuhaniChatterjee/ai-multi-level-learning-assistant/pull/new/feat/production-rag-upgrade
```

Or merge locally:

```bash
git checkout main && git merge feat/production-rag-upgrade && git push
```

The repo must be **public** for the free tier.

**2. Create the app**

Go to <https://share.streamlit.io>, sign in with GitHub, then **Create app**:

- **Repository**: `SuhaniChatterjee/ai-multi-level-learning-assistant`
- **Branch**: `main`
- **Main file path**: `frontend/app.py`

**3. Set the cloud profile**

Before deploying, open **Advanced settings → Secrets** and paste:

```toml
CONCEPT_TUTOR_CLOUD = "1"
```

That single variable activates everything in the table above.

**4. Deploy**

First build takes 5–10 minutes (PyTorch). Your public URL will be:

```
https://<app-name>.streamlit.app
```

That is the link for your resume.

> Free Streamlit apps sleep after ~7 days of inactivity and wake on the next
> visit. Uploaded documents reset on restart; the seed corpus re-indexes
> automatically so the demo always works.

---

## If the build runs out of memory

Symptoms: the build succeeds but the app crashes on first load, or the logs
show `Killed`. Try these in order, in **Secrets**:

```toml
CONCEPT_TUTOR_CLOUD = "1"

# 1. Disable the cross-encoder (saves ~90 MB; MMR reranking still runs)
RAG_RERANKER__ENABLED = "false"

# 2. Use the smaller embedding model
RAG_EMBEDDING__MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# 3. Retrieve fewer candidates
RAG_RETRIEVAL__TOP_K = "10"
```

---

## Running locally with a real LLM

For a live demo in an interview, running locally is often better than a
sleeping free-tier container — and you get real generated prose:

```bash
ollama pull llama3.1:8b
streamlit run frontend/app.py
```

The provider layer auto-detects the Ollama daemon and uses it instead of the
extractive path.

---

## Verifying a deployment

1. Sidebar shows **Indexed — 1 docs, 8 chunks** (seeding worked).
2. Ask *"Why combine BM25 with dense vector search?"* — you get a cited answer.
3. **Sources** expander shows per-chunk dense / BM25 / rerank scores.
4. **Pipeline trace** expander shows per-stage latency.
5. **System** expander shows `rerank: cross-encoder` and `llm: extractive`.

---

## What to write on your resume

> **Concept Tutor** — Production-grade local RAG system (Python, FastAPI,
> Streamlit, Sentence-Transformers). Hybrid BM25 + dense retrieval with
> Reciprocal Rank Fusion, cross-encoder reranking, context-aware chunking,
> query rewriting and HyDE, contextual compression, enforced citations with
> groundedness scoring, and prompt-injection defence. Fully open source, no
> paid APIs. *[live demo]* · *[source]*
