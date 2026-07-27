# Deployment

The app is a single Streamlit process with no database and no external
services, so it runs on any free container host. Everything needed is already
in the repository:

| File | Purpose |
|---|---|
| `app.py` | Root entrypoint (HuggingFace Spaces runs this by default) |
| `README.md` | Contains the Spaces YAML frontmatter that configures the Space |
| `requirements.txt` | Runtime dependencies |
| `packages.txt` | apt packages (installs Tesseract so OCR works) |
| `.streamlit/config.toml` | Theme and upload limits |
| `data/seed/` | Demo document auto-indexed on first boot |

When it detects a managed host (via the `SPACE_ID` environment variable, or
`CONCEPT_TUTOR_CLOUD=1`), the app automatically:

- writes its index under `data/` (the only writable path),
- upgrades embeddings to `BAAI/bge-small-en-v1.5`,
- enables the real cross-encoder reranker (network is available there),
- caps uploads at 15 MB so one visitor cannot exhaust the container,
- seeds the index from `data/seed/` so the demo is never empty.

---

## Option A — HuggingFace Spaces (recommended)

Best fit: free CPU tier gives ~16 GB RAM, which comfortably holds PyTorch plus
the models, and model downloads come from HF's own infrastructure so they are
fast.

**1. Push this branch to GitHub**

```bash
git add -A
git commit -m "feat: production RAG upgrade"
git push -u origin feat/production-rag-upgrade
```

Merge to `main` when you are ready.

**2. Create the Space**

Go to <https://huggingface.co/new-space> and set:

- **Owner**: your account
- **Space name**: `concept-tutor`
- **License**: MIT
- **SDK**: **Streamlit**
- **Hardware**: CPU basic (free)
- **Visibility**: Public

**3. Push the code to the Space**

```bash
git remote add space https://huggingface.co/spaces/<your-username>/concept-tutor
git push space main
```

If prompted for a password, use a HuggingFace **access token** with write scope
(<https://huggingface.co/settings/tokens>), not your account password.

**4. Wait for the build**

First build takes 5–10 minutes (PyTorch is large). Watch the **Logs** tab. When
it finishes your public URL is:

```
https://huggingface.co/spaces/<your-username>/concept-tutor
```

That is the link for your resume.

> **Note on the free tier:** Spaces sleep after ~48 h of inactivity and take
> ~30 s to wake. Storage is ephemeral, so uploaded documents reset on restart —
> the seed document is re-indexed automatically, so the demo always works.

---

## Option B — Streamlit Community Cloud

Free, and the URL reads nicely (`<app>.streamlit.app`), but the free tier is
memory-constrained and PyTorch plus a local LLM may exceed it.

If you use it, reduce memory first by setting these in the app's
**Advanced settings → Secrets**:

```toml
CONCEPT_TUTOR_CLOUD = "1"
RAG_LLM__MODEL_NAME = "google/flan-t5-small"
RAG_EMBEDDING__MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAG_RERANKER__ENABLED = "false"
```

Then:

1. Push to a **public** GitHub repo.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **New app** → pick the repo and branch → main file path `frontend/app.py`.
4. Deploy.

---

## Option C — Run locally and share

For a live demo during an interview, running locally is often better than a
sleeping free-tier container — and it lets you use a real LLM via Ollama:

```bash
ollama pull llama3.1:8b        # much better answers
streamlit run frontend/app.py
```

---

## Verifying a deployment

Once it is live, check:

1. The sidebar shows **Indexed — 1 docs** (seeding worked).
2. Ask *"Why combine BM25 with dense vector search?"* — you should get a cited
   answer.
3. Open **Sources** — chunks show dense/BM25/rerank scores.
4. Open **Pipeline trace** — per-stage latency is listed.
5. The **System** expander should show `rerank: cross-encoder` (not `mmr`),
   confirming the cloud upgrade path took effect.

---

## What to write on your resume

> **Concept Tutor** — Production-grade local RAG system (Python, FastAPI,
> Streamlit, Sentence-Transformers). Hybrid BM25 + dense retrieval with
> Reciprocal Rank Fusion, cross-encoder reranking, context-aware chunking,
> query rewriting/HyDE, contextual compression, enforced citations with
> groundedness scoring, and prompt-injection defence. Fully open source, no
> paid APIs. *[live demo]* · *[source]*
