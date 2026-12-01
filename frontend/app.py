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
from frontend.theme import confidence_pill, stylesheet  # noqa: E402

st.set_page_config(
    page_title="Concept Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(stylesheet(), unsafe_allow_html=True)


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

    The cloud profile keeps the full retrieval stack and drops only what a
    free ~1 GB container cannot hold, a local LLM:

    * LLM: a hosted chat model through LangChain when GEMINI_API_KEY /
      LLM_API_KEY is set, so the difficulty levels genuinely rewrite the
      explanation; without a key, extractive answering (grounded, cited)
    * embeddings: sentence-transformers MiniLM (CPU PyTorch)
    * vector index: FAISS
    * reranking: sentence-transformers cross-encoder (ms-marco MiniLM)

    Everything else in the pipeline still runs.
    """
    from backend.llm import hosted_api_key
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
                "backend": "sentence_transformers",
                "batch_size": 16,
                "device": "cpu",
            },
            "vector_store": {"backend": "faiss"},
            "llm": {"provider": "hosted" if hosted_api_key() else "extractive"},
            # sentence-transformers cross-encoder; ONNX/MMR only as fallbacks.
            "reranker": {"enabled": True, "backend": "auto"},
            "retrieval": {"top_k": 10},
            # Public demo: one visitor must not be able to exhaust the container.
            "ingestion": {"max_file_size_mb": 10.0, "summarize_on_ingest": False},
            "observability": {"trace_file": None},
        }
    application = Application(load_config(overrides=overrides or None))
    application.seed_if_empty()
    # Choose the hosted model during startup (probing happens behind the
    # loading spinner) instead of on the first visitor's question.
    warm_up = getattr(application.pipeline.llm, "warm_up", None)
    if callable(warm_up):
        warm_up()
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
    """Retrieved chunks as scored document cards.

    Mirrors the design's document cards: a source identifier, the relevance
    score as a pill, an excerpt, and a bar showing relative confidence.
    """
    if not contexts:
        return
    cited_ids = {c.chunk_id for c in citations if c.marker}
    with st.expander(f"Retrieved context — {len(contexts)} chunks"):
        for index, scored in enumerate(contexts, start=1):
            chunk = scored.chunk
            source_id = (chunk.filename or chunk.document_id).rsplit(".", 1)[0]
            locator = " · ".join(
                bit for bit in (
                    f"p.{chunk.page}" if chunk.page is not None else "",
                    chunk.section or "",
                ) if bit
            )
            detail = []
            if scored.dense_score is not None:
                detail.append(f"dense {scored.dense_score:.3f}")
            if scored.sparse_score is not None:
                detail.append(f"bm25 {scored.sparse_score:.2f}")
            if scored.rerank_score is not None:
                detail.append(f"rerank {scored.rerank_score:.2f}")
            if scored.retriever:
                detail.append(scored.retriever)

            st.markdown(
                f"<div class='chunk-card{' cited' if chunk.chunk_id in cited_ids else ''}'>"
                f"  <div class='chunk-head'>"
                f"    <span class='chunk-id'>[{index}] {escape_html(source_id)}</span>"
                f"    <span class='chunk-score'>{scored.confidence:.2f}</span>"
                f"  </div>"
                f"  <div class='chunk-text'>{escape_html(chunk.context_text[:520])}</div>"
                f"  <div class='score-bar'><span style='width:{scored.confidence * 100:.0f}%'></span></div>"
                f"  <div class='chunk-meta'>{escape_html(locator)}"
                f"{' &nbsp;·&nbsp; ' + escape_html(' · '.join(detail)) if detail else ''}"
                f"{' &nbsp;·&nbsp; CITED' if chunk.chunk_id in cited_ids else ''}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_answer(result) -> None:
    """Render the answer as the design's 'Synthesized Insight' card."""
    stats = result.trace.get("stats", {})
    score = stats.get("groundedness")
    confidence = float(score) if isinstance(score, (int, float)) else (
        1.0 if result.grounded else 0.0
    )
    sources = len({c.chunk_id for c in result.citations if c.marker}) or len(result.contexts)

    body = escape_html(result.answer)
    st.markdown(
        f"<div class='insight-card'>"
        f"  {confidence_pill(confidence)}"
        f"  <div class='insight-head'>"
        f"    <div class='insight-icon'>✦</div>"
        f"    <div><div class='insight-title'>Synthesized Insight</div>"
        f"    <div class='insight-meta'>Generated from {sources} document "
        f"source{'s' if sources != 1 else ''}</div></div>"
        f"  </div>"
        f"  <div class='insight-body'>{body}</div>"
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
        f"<span class='cite-chip'><span class='n'>{c.marker}</span> "
        f"{escape_html(c.document)}{f' p.{c.page}' if c.page else ''}</span>"
        for c in citations if c.marker
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    "<div class='hero-wrap'>"
    "  <div class='hero-mark'>⚡</div>"
    "  <div class='hero-title'>Concept <span class='accent'>Tutor</span></div>"
    "</div>",
    unsafe_allow_html=True,
)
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
        if message["role"] == "assistant" and message.get("result") is not None:
            render_answer(message["result"])
        else:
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

        render_answer(result)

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
                f"The model's output was rejected ({stats['extractive_fallback']}); "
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
            "result": result,
        })
