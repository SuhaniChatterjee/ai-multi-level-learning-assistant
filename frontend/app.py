"""Concept Tutor — Streamlit interface.

Runs the RAG pipeline in-process (no API server required), which is what makes
the app deployable as a single free container on Streamlit Community Cloud or
HuggingFace Spaces.

Beyond the original chat UI this exposes the parts of the pipeline that make a
RAG system explainable: which chunks were retrieved, what each retriever scored
them, how reranking reordered them, per-stage latency, and whether the answer is
actually grounded in its sources.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Make the repo root importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import load_config  # noqa: E402
from backend.prompts.templates import list_modes  # noqa: E402
from backend.utils.security import ValidationError  # noqa: E402

st.set_page_config(
    page_title="Concept Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero-title {
    font-size: 2.4rem; font-weight: 800; letter-spacing: -0.03em;
    background: linear-gradient(135deg, #1D4ED8 0%, #7C3AED 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.1rem;
}
.hero-sub { color: #64748B; font-size: 0.98rem; margin-bottom: 1.2rem; }

.badge {
    display: inline-block; padding: 2px 9px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600; margin-right: 5px; margin-bottom: 3px;
}
.badge-ok    { background: #DCFCE7; color: #166534; }
.badge-warn  { background: #FEF3C7; color: #92400E; }
.badge-info  { background: #DBEAFE; color: #1E40AF; }
.badge-muted { background: #F1F5F9; color: #475569; }

.chunk-card {
    border: 1px solid rgba(148,163,184,0.35); border-left: 3px solid #3B82F6;
    border-radius: 8px; padding: 0.7rem 0.9rem; margin-bottom: 0.6rem;
    background: rgba(248,250,252,0.6);
}
.chunk-meta { font-size: 0.75rem; color: #64748B; margin-bottom: 0.35rem; }
.chunk-text { font-size: 0.86rem; line-height: 1.5; }

.cite-chip {
    display: inline-block; background: #EEF2FF; color: #3730A3;
    border: 1px solid #C7D2FE; border-radius: 6px;
    padding: 1px 7px; font-size: 0.75rem; font-weight: 600; margin-right: 4px;
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Bootstrap (cached across reruns so models load once)
# --------------------------------------------------------------------------- #
def on_managed_host() -> bool:
    """Whether we are running on a managed host with a tight memory budget.

    Detection must not depend on a secret being configured correctly: if it did,
    a missing secret would silently load a 1 GB local LLM and the container
    would be OOM-killed with an unhelpful "Error running app" page. So we check
    several independent signals, any one of which is sufficient.
    """
    if os.environ.get("SPACE_ID") or os.environ.get("CONCEPT_TUTOR_CLOUD"):
        return True
    # Streamlit Community Cloud checks the repo out under /mount/src.
    if Path.cwd().as_posix().startswith("/mount/src"):
        return True
    if os.environ.get("STREAMLIT_RUNTIME_ENV") or os.environ.get("STREAMLIT_SHARING_MODE"):
        return True
    # Secrets are normally mirrored into os.environ, but reading st.secrets
    # directly covers the case where they are not.
    try:
        if str(st.secrets.get("CONCEPT_TUTOR_CLOUD", "")).strip():
            return True
    except Exception:  # noqa: BLE001 - no secrets file configured
        pass
    return False


CLOUD = on_managed_host()


@st.cache_resource(show_spinner="Loading models… (the first run downloads them)")
def bootstrap(cloud: bool):
    """Build the shared Application once per Streamlit process.

    The cloud profile is deliberately minimal. A free container has roughly
    1 GB of RAM, and every optional model is a download plus a resident
    allocation, so the profile keeps exactly one small encoder in memory:

    * no LLM (extractive answering)   — saves ~1 GB
    * no cross-encoder (MMR reranking) — saves ~90 MB and a download
    * MiniLM rather than BGE           — smallest solid embedder

    Everything else in the pipeline still runs. Local runs get the full stack.
    """
    from backend.pipelines.app import Application

    overrides: dict = {}
    if cloud:
        overrides = {
            "paths": {
                "store_dir": "data/store",
                "cache_dir": "data/cache",
                "upload_dir": "data/uploads",
            },
            "embedding": {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                # ONNX Runtime instead of PyTorch: same network, 17 MB runtime
                # rather than a 427 MB wheel. Measured identical retrieval.
                "backend": "onnx",
                "batch_size": 16,
            },
            "llm": {"provider": "extractive"},
            # Cross-encoder needs torch; MMR reranking uses the embedder we
            # already loaded, so it costs nothing extra.
            "reranker": {"enabled": True},
            "retrieval": {"top_k": 10},
            # Public demo: one visitor must not be able to exhaust the container.
            "ingestion": {"max_file_size_mb": 5.0, "summarize_on_ingest": False},
            "observability": {"trace_file": None},
        }
    application = Application(load_config(overrides=overrides or None))
    application.seed_if_empty()
    return application


try:
    app = bootstrap(CLOUD)
except Exception as exc:  # noqa: BLE001
    import traceback

    st.error(f"Failed to start Concept Tutor: {type(exc).__name__}: {exc}")
    with st.expander("Traceback"):
        st.code(traceback.format_exc())
    st.info(
        "If this is a memory limit on a free tier, reduce the footprint via the "
        "app's Secrets: `RAG_RERANKER__ENABLED = \"false\"` and "
        "`RAG_RETRIEVAL__TOP_K = \"10\"`."
    )
    st.stop()

health = app.health()
components = health["components"]


def escape_html(text: str) -> str:
    """Escape document text so its content cannot inject markup into the page."""
    return (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace("\n", "<br/>"))


def render_sources(contexts, citations) -> None:
    """Show retrieved chunks with per-retriever scores and provenance."""
    if not contexts:
        return
    cited_ids = {c.chunk_id for c in citations if c.marker}
    with st.expander(f"Sources — {len(contexts)} chunks retrieved"):
        for index, scored in enumerate(contexts, start=1):
            chunk = scored.chunk
            location = " · ".join(
                bit for bit in (
                    chunk.filename,
                    f"page {chunk.page}" if chunk.page is not None else "",
                    chunk.section or "",
                ) if bit
            )
            scores = [f"confidence {scored.confidence:.2f}"]
            if scored.dense_score is not None:
                scores.append(f"dense {scored.dense_score:.3f}")
            if scored.sparse_score is not None:
                scores.append(f"bm25 {scored.sparse_score:.2f}")
            if scored.rerank_score is not None:
                scores.append(f"rerank {scored.rerank_score:.2f}")
            if scored.retriever:
                scores.append(scored.retriever)
            used = "✓ cited" if chunk.chunk_id in cited_ids else ""

            st.markdown(
                f"<div class='chunk-card'>"
                f"<div class='chunk-meta'><b>[{index}]</b> {escape_html(location)} "
                f"&nbsp;|&nbsp; {' · '.join(scores)} {used}</div>"
                f"<div class='chunk-text'>{escape_html(chunk.context_text[:900])}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_trace(trace: dict) -> None:
    """Show per-stage latency and retrieval statistics."""
    if not trace:
        return
    with st.expander(f"Pipeline trace — {trace.get('total_ms', 0):.0f} ms total"):
        stages = trace.get("stages", [])
        if stages:
            total = max(sum(s["ms"] for s in stages), 1e-6)
            for stage in stages:
                bar = "▇" * max(1, int((stage["ms"] / total) * 28))
                st.markdown(f"`{stage['name']:<22}` {stage['ms']:>8.1f} ms {bar}")
        if trace.get("stats"):
            st.json(trace["stats"], expanded=False)


def citation_chips(citations) -> str:
    """Render citation markers as inline chips."""
    return " ".join(
        f"<span class='cite-chip'>{c.marker} {escape_html(c.document)}"
        f"{f' p.{c.page}' if c.page else ''}</span>"
        for c in citations if c.marker
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown("<div class='hero-title'>Concept Tutor</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-sub'>Ask about your documents and get an explanation at the "
    "level you choose — grounded in sources, with citations.</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Documents")

    uploaded = st.file_uploader(
        "Upload",
        type=[e.lstrip(".") for e in app.config.ingestion.allowed_extensions],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help=f"Up to {app.config.ingestion.max_file_size_mb:.0f} MB per file.",
    )
    # Streamlit's own dropzone caption reports server.maxUploadSize, which is a
    # transport limit and can be larger than what the ingestion layer accepts.
    # State the effective limit so an upload is never advertised then rejected.
    st.caption(
        f"Limit {app.config.ingestion.max_file_size_mb:.0f} MB per file · "
        f"{len(app.config.ingestion.allowed_extensions)} formats supported"
    )
    if uploaded and st.button("Process documents", use_container_width=True, type="primary"):
        progress = st.progress(0.0)
        for index, file in enumerate(uploaded, start=1):
            with st.spinner(f"Processing {file.name}…"):
                result = app.ingestion.ingest_bytes(file.name, file.getvalue())
            if result.ok and result.skipped:
                st.info(f"{file.name}: already indexed.")
            elif result.ok:
                st.success(f"{file.name}: {result.chunks} chunks ({result.duration_ms:.0f} ms)")
            else:
                st.error(f"{file.name}: {result.error}")
            progress.progress(index / len(uploaded))
        app.refresh()
        st.rerun()

    with st.expander("Add a web page"):
        url = st.text_input("URL", placeholder="https://en.wikipedia.org/wiki/…",
                            label_visibility="collapsed")
        if st.button("Fetch and index", use_container_width=True) and url:
            with st.spinner("Fetching…"):
                result = app.ingestion.ingest_url(url)
            if result.ok:
                st.success(f"Indexed {result.chunks} chunks from {result.filename}")
                app.refresh()
                st.rerun()
            else:
                st.error(result.error)

    documents = app.store.documents()
    if documents:
        st.markdown(f"**Indexed** — {len(documents)} docs, {app.store.count()} chunks")
        for doc in documents:
            columns = st.columns([5, 1])
            columns[0].caption(f"{doc['filename']} — {doc['chunks']} chunks")
            if columns[1].button("✕", key=f"del_{doc['document_id']}",
                                 help="Remove from index"):
                app.ingestion.delete_document(doc["document_id"])
                app.refresh()
                st.rerun()
    else:
        st.info("No documents indexed yet. Upload one to begin.")

    st.divider()
    st.markdown("### Explanation level")
    modes = list_modes()
    mode_keys = [m["key"] for m in modes]
    mode = st.selectbox(
        "Level",
        mode_keys,
        index=mode_keys.index("College") if "College" in mode_keys else 0,
        format_func=lambda k: next(m["label"] for m in modes if m["key"] == k),
        label_visibility="collapsed",
    )
    st.caption(next(m["description"] for m in modes if m["key"] == mode))

    st.divider()
    with st.expander("Retrieval settings"):
        app.config.reranker.top_n = st.slider(
            "Chunks sent to the model", 1, 12, app.config.reranker.top_n
        )
        app.config.retrieval.final_k = app.config.reranker.top_n
        app.config.retrieval.top_k = st.slider(
            "Candidates per retriever", 5, 50, app.config.retrieval.top_k
        )
        app.config.retrieval.hybrid_enabled = st.checkbox(
            "Hybrid search (dense + BM25)", app.config.retrieval.hybrid_enabled
        )
        app.config.query_transform.multi_query_enabled = st.checkbox(
            "Multi-query retrieval", app.config.query_transform.multi_query_enabled
        )
        app.config.compression.enabled = st.checkbox(
            "Contextual compression", app.config.compression.enabled
        )

    with st.expander("System"):
        st.markdown(
            f"<span class='badge badge-info'>embed: "
            f"{components['embedder'].split('/')[-1]}</span>"
            f"<span class='badge badge-info'>store: {components['vector_store']}</span>"
            f"<span class='badge {'badge-ok' if components['llm_available'] else 'badge-warn'}'>"
            f"llm: {components['llm_provider']}</span>"
            f"<span class='badge badge-muted'>rerank: {components['reranker']}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Model: `{components['llm_model']}`")
        if components["reranker"] == "mmr":
            st.caption("Cross-encoder not available here — using MMR reranking.")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            chips = citation_chips(message.get("citations", []))
            if chips:
                st.markdown(chips, unsafe_allow_html=True)
            render_sources(message.get("contexts", []), message.get("citations", []))
            render_trace(message.get("trace", {}))

if prompt := st.chat_input("Ask about a concept in your documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        try:
            with st.spinner("Retrieving and reasoning…"):
                result = app.pipeline.answer(prompt, mode=mode, history=history)
        except ValidationError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()

        st.markdown(result.answer)

        if not result.grounded:
            st.warning(
                "This answer may not be fully supported by the retrieved sources. "
                "Check the citations below."
            )
        stats = result.trace.get("stats", {})
        if stats.get("extractive_mode"):
            st.caption(
                "Extractive mode — this answer is composed from sentences taken "
                "verbatim from your documents, so it cannot hallucinate. Run with "
                "Ollama locally for paraphrased answers."
            )
        elif stats.get("extractive_fallback"):
            st.caption(
                f"The local model's output was rejected ({stats['extractive_fallback']}); "
                "this answer was composed directly from the source sentences instead."
            )

        chips = citation_chips(result.citations)
        if chips:
            st.markdown(chips, unsafe_allow_html=True)
        render_sources(result.contexts, result.citations)
        render_trace(result.trace)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result.answer,
            "citations": result.citations,
            "contexts": result.contexts,
            "trace": result.trace,
        })
