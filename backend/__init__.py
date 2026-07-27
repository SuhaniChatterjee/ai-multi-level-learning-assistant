"""Concept Tutor — a local, open-source Retrieval-Augmented Generation system.

Package layout::

    backend/
        config/       configuration (dataclasses + YAML + env overrides)
        utils/        shared types, logging/tracing, text, security
        ingestion/    loaders, context-aware chunking, write-path service
        embeddings/   embedding models with batching and caching
        vectorstore/  NumPy (default), FAISS and Chroma backends
        retriever/    BM25, dense and hybrid retrieval with RRF fusion
        reranker/     cross-encoder reranking with MMR fallback
        llm/          transformers / Ollama / HF-endpoint providers
        prompts/      explanation modes and prompt construction
        memory/       conversation memory
        pipelines/    orchestration, query transforms, compression, citations
        evaluation/   retrieval and generation metrics
        api/          FastAPI service

The modules ``document_processor``, ``vector_store``, ``rag_pipeline``,
``llm_engine`` and ``prompt_templates`` remain as thin compatibility shims over
the new packages so existing imports keep working.
"""

__version__ = "2.0.0"
