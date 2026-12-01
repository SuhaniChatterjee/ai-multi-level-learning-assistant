"""The RAG pipeline.

Full flow::

    question
      -> validate
      -> adaptive gate (skip retrieval for chit-chat)
      -> query transform (rewrite / expand / multi-query / HyDE / self-query)
      -> hybrid search (dense + BM25)
      -> RRF fusion
      -> cross-encoder rerank (or MMR fallback)
      -> sanitise retrieved text (prompt-injection defence)
      -> contextual compression
      -> prompt build
      -> LLM
      -> citation extraction + groundedness check
      -> answer + sources + trace

Every stage is timed into a :class:`~backend.utils.observability.Trace`, and
every stage degrades rather than raising, so a failure in reranking or query
rewriting produces a worse answer, not a 500.
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from backend.config.settings import AppConfig, get_config
from backend.embeddings.embedder import Embedder, build_embedder
from backend.llm.base import LLMProvider, Message
from backend.llm import build_llm
from backend.pipelines.citations import (
    build_citations,
    groundedness,
    renumber_answer,
)
from backend.pipelines.compression import ContextCompressor
from backend.pipelines.extractive import ExtractiveAnswerer, is_degenerate
from backend.pipelines.query_transform import QueryTransformer
from backend.prompts.templates import (
    DEFAULT_MODE,
    REFUSAL,
    build_messages,
    get_mode,
)
from backend.reranker import build_reranker
from backend.retriever import HybridRetriever
from backend.utils.observability import Trace, get_logger
from backend.utils.security import ValidationError, sanitize_context, validate_question
from backend.utils.types import RAGAnswer, ScoredChunk
from backend.vectorstore import build_vector_store
from backend.vectorstore.base import VectorStore

logger = get_logger(__name__)

# Below this groundedness score the answer is flagged as unsupported.
GROUNDEDNESS_THRESHOLD = 0.45


def grounding_threshold(mode: str | None) -> float:
    """The groundedness bar for an explanation mode (see Mode.grounding_threshold)."""
    if mode:
        try:
            custom = get_mode(mode).grounding_threshold
        except Exception:  # noqa: BLE001 - unknown mode -> default bar
            custom = None
        if custom is not None:
            return custom
    return GROUNDEDNESS_THRESHOLD

NO_CONTEXT_MESSAGE = (
    "I couldn't find anything relevant in the uploaded documents. "
    "Try rephrasing, or upload a document that covers this topic."
)
EMPTY_INDEX_MESSAGE = (
    "No documents have been indexed yet. Upload a document first, "
    "then ask your question."
)


class RAGPipeline:
    """End-to-end retrieval-augmented generation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.config = config or get_config()
        self.embedder = embedder or build_embedder(
            self.config.embedding, self.config.paths.cache_dir
        )
        self.store = store or build_vector_store(
            self.config.vector_store, self.config.paths.store_dir
        )
        self.llm = llm or build_llm(self.config.llm)

        self.retriever = HybridRetriever(self.store, self.embedder, self.config.retrieval)
        self.reranker = build_reranker(self.config.reranker, self.embedder)
        self.transformer = QueryTransformer(self.config.query_transform, self.llm)
        self.compressor = ContextCompressor(self.config.compression, self.embedder)
        self.extractive = ExtractiveAnswerer(self.embedder)

    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """Rebuild derived indexes after ingestion."""
        self.retriever.refresh()

    # ------------------------------------------------------------------ #
    # Retrieval only (used by evaluation and the UI's inspector)
    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        question: str,
        history: Sequence[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
        trace: Trace | None = None,
    ) -> tuple[list[ScoredChunk], dict[str, Any]]:
        """Run the retrieval half of the pipeline."""
        trace = trace or self._new_trace()
        info: dict[str, Any] = {}

        with trace.stage("query_transform") as stage:
            transformed = self.transformer.transform(question, history)
            merged_filters = {**transformed.filters, **(filters or {})}
            stage.meta.update(
                variants=len(transformed.queries), notes=transformed.notes or None
            )
        info["rewritten"] = transformed.rewritten
        info["sub_queries"] = transformed.queries
        info["filters"] = merged_filters

        with trace.stage("retrieval") as stage:
            if len(transformed.queries) > 1:
                candidates = self.retriever.retrieve_multi(
                    transformed.queries, self.config.retrieval.top_k, merged_filters or None
                )
            else:
                candidates = self.retriever.retrieve(
                    transformed.primary, self.config.retrieval.top_k, merged_filters or None
                )
            stage.meta.update(candidates=len(candidates))

        # A filtered search that returns nothing is usually an over-eager
        # self-query filter; retry unfiltered rather than failing the request.
        if not candidates and merged_filters:
            logger.info("No results with filters %s; retrying unfiltered.", merged_filters)
            with trace.stage("retrieval_retry") as stage:
                candidates = self.retriever.retrieve(
                    transformed.primary, self.config.retrieval.top_k
                )
                stage.meta.update(candidates=len(candidates))
            info["filters_relaxed"] = True

        with trace.stage("rerank", reranker=self.reranker.name) as stage:
            reranked = self.reranker.rerank(
                transformed.primary, candidates, self.config.reranker.top_n
            )
            stage.meta.update(kept=len(reranked))

        trace.set(
            retrieved=len(candidates),
            reranked=len(reranked),
            top_score=round(reranked[0].score, 4) if reranked else None,
        )
        return reranked, info

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #
    def answer(
        self,
        question: str,
        mode: str = DEFAULT_MODE,
        history: Sequence[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RAGAnswer:
        """Answer a question with citations."""
        trace = self._new_trace()

        try:
            question = validate_question(question, self.config.security.max_question_chars)
        except ValidationError as exc:
            return RAGAnswer(answer=str(exc), question=question, mode=mode,
                             grounded=False, trace=trace.to_dict())

        # Adaptive retrieval: greetings need no documents.
        if self.config.retrieval.adaptive_enabled and self.transformer.is_chitchat(question):
            trace.set(adaptive="skipped_retrieval")
            return RAGAnswer(
                answer="Hello. Ask me about any concept in your uploaded documents, "
                       "and pick an explanation level that suits you.",
                question=question, mode=mode, grounded=True, trace=trace.to_dict(),
            )

        if self.store.count() == 0:
            return RAGAnswer(answer=EMPTY_INDEX_MESSAGE, question=question, mode=mode,
                             grounded=False, trace=trace.to_dict())

        contexts, info = self.retrieve(question, history, filters, trace)

        if not contexts:
            trace.persist(self.config.observability.trace_file)
            return RAGAnswer(
                answer=NO_CONTEXT_MESSAGE, question=question, mode=mode,
                rewritten_question=info.get("rewritten"), grounded=False,
                trace=trace.to_dict(),
            )

        contexts = self._sanitize(contexts, trace)

        with trace.stage("compression") as stage:
            before = sum(len(c.chunk.context_text) for c in contexts)
            compressed = self.compressor.compress(info.get("rewritten") or question, contexts)
            after = sum(len(c.chunk.context_text) for c in compressed)
            stage.meta.update(chars_before=before, chars_after=after,
                              ratio=round(after / before, 3) if before else 1.0)

        resolved_mode = get_mode(mode)
        with trace.stage("prompt_build") as stage:
            messages = build_messages(
                question=question,
                chunks=compressed,
                mode=resolved_mode.key,
                history=list(history or []),
                max_context_chars=self._context_budget(),
            )
            stage.meta.update(messages=len(messages))

        # Extractive mode: skip generation entirely rather than calling a
        # provider that exists only to report failure.
        if self.llm.name == "extractive":
            with trace.stage("extractive_answer"):
                answer_text = self.extractive.answer(question, compressed, resolved_mode.key)
            trace.set(extractive_mode=True)
            return self._finalize(answer_text, question, resolved_mode.key,
                                  compressed, info, trace)

        with trace.stage("generation", provider=self.llm.name, model=self.llm.model) as stage:
            result = self.llm.generate(
                [Message(role=m["role"], content=m["content"]) for m in messages],  # type: ignore[arg-type]
                temperature=resolved_mode.temperature
                if resolved_mode.temperature is not None else self.config.llm.temperature,
                max_new_tokens=resolved_mode.max_new_tokens or self.config.llm.max_new_tokens,
            )
            stage.meta.update(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                error=result.error,
            )

        answer_text = result.text
        fallback_reason = self._rejection_reason(answer_text, question, compressed,
                                                 result.error, resolved_mode.key)

        # The local model produced nothing usable — answer extractively instead
        # of surfacing gibberish. Still grounded, still cited.
        if fallback_reason and self.config.llm.extractive_fallback:
            with trace.stage("extractive_fallback", reason=fallback_reason):
                answer_text = self.extractive.answer(
                    question, compressed, resolved_mode.key
                )
            logger.warning("Falling back to extractive answer (%s)", fallback_reason)
            trace.set(extractive_fallback=fallback_reason)
        elif fallback_reason:
            trace.persist(self.config.observability.trace_file)
            return RAGAnswer(
                answer=f"Generation failed: {fallback_reason}", question=question,
                mode=resolved_mode.key, contexts=compressed, grounded=False,
                rewritten_question=info.get("rewritten"), trace=trace.to_dict(),
            )

        return self._finalize(answer_text, question, resolved_mode.key, compressed,
                              info, trace)

    # ------------------------------------------------------------------ #
    def stream(
        self,
        question: str,
        mode: str = DEFAULT_MODE,
        history: Sequence[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream an answer.

        Yields ``{"type": "sources"|"token"|"done", ...}`` events. Sources are
        emitted first so the UI can render them while tokens arrive.
        """
        trace = self._new_trace()
        try:
            question = validate_question(question, self.config.security.max_question_chars)
        except ValidationError as exc:
            yield {"type": "error", "message": str(exc)}
            return

        if self.store.count() == 0:
            yield {"type": "token", "text": EMPTY_INDEX_MESSAGE}
            yield {"type": "done", "answer": EMPTY_INDEX_MESSAGE, "citations": [],
                   "grounded": False, "trace": trace.to_dict()}
            return

        contexts, info = self.retrieve(question, history, filters, trace)
        if not contexts:
            yield {"type": "token", "text": NO_CONTEXT_MESSAGE}
            yield {"type": "done", "answer": NO_CONTEXT_MESSAGE, "citations": [],
                   "grounded": False, "trace": trace.to_dict()}
            return

        contexts = self._sanitize(contexts, trace)
        compressed = self.compressor.compress(info.get("rewritten") or question, contexts)

        yield {
            "type": "sources",
            "contexts": [c.to_dict() for c in compressed],
            "rewritten": info.get("rewritten"),
        }

        resolved_mode = get_mode(mode)
        messages = build_messages(
            question=question, chunks=compressed, mode=resolved_mode.key,
            history=list(history or []),
            max_context_chars=self._context_budget(),
        )

        parts: list[str] = []
        with trace.stage("generation_stream", provider=self.llm.name):
            try:
                for token in self.llm.stream(
                    [Message(role=m["role"], content=m["content"]) for m in messages],  # type: ignore[arg-type]
                    temperature=resolved_mode.temperature
                    if resolved_mode.temperature is not None else self.config.llm.temperature,
                    max_new_tokens=resolved_mode.max_new_tokens
                    or self.config.llm.max_new_tokens,
                ):
                    parts.append(token)
                    yield {"type": "token", "text": token}
            except Exception as exc:  # noqa: BLE001
                logger.error("Streaming failed: %s", exc)
                yield {"type": "error", "message": str(exc)}
                return

        streamed = "".join(parts)
        reason = self._rejection_reason(streamed, question, compressed,
                                        mode=resolved_mode.key)
        if reason and self.config.llm.extractive_fallback:
            with trace.stage("extractive_fallback", reason=reason):
                streamed = self.extractive.answer(question, compressed, resolved_mode.key)
            trace.set(extractive_fallback=reason)
            # Tell the client to discard the streamed tokens and use this instead.
            yield {"type": "replace", "text": streamed, "reason": reason}

        final = self._finalize(streamed, question, resolved_mode.key,
                               compressed, info, trace)
        yield {
            "type": "done",
            "answer": final.answer,
            "citations": [c.to_dict() for c in final.citations],
            "grounded": final.grounded,
            "trace": final.trace,
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _rejection_reason(self, answer: str, question: str,
                          contexts: list[ScoredChunk],
                          error: str | None = None,
                          mode: str | None = None) -> str | None:
        """Why this generated answer should be rejected, or ``None`` to keep it.

        Two gates, in order of reliability:

        1. **Groundedness** — the fraction of the answer's content words that
           actually occur in the retrieved context. This is the decisive check.
           A small model that hallucinates fluently scores near zero here even
           though the text *looks* like a real answer, which surface heuristics
           cannot detect.
        2. **Surface degeneracy** — empty output, two-word replies, repetition
           loops, question echoes.

        This is the pipeline's self-correction step: when the generator cannot
        be trusted, we answer from the sources instead of shipping its output.
        """
        if error:
            return f"generation error: {error}"

        degenerate, reason = is_degenerate(answer, question)
        if degenerate:
            return reason

        # An explicit refusal is a correct answer, not a failure.
        if REFUSAL.lower() in answer.lower():
            return None

        score = groundedness(answer, contexts)
        threshold = grounding_threshold(mode)
        if score < threshold:
            return f"ungrounded (groundedness={score:.2f} < {threshold})"
        return None

    def _context_budget(self) -> int:
        """Character budget for context, capped by the model's real input window.

        Without this, a 6000-character context is silently truncated by a model
        whose encoder only accepts 512 tokens — destroying exactly the evidence
        the answer depends on.
        """
        configured = self.config.compression.max_context_chars
        max_tokens = getattr(self.llm, "max_input_tokens", None)
        if not isinstance(max_tokens, int):
            return configured
        # ~3.6 characters per token for English prose, less ~700 tokens of
        # system rules, question and formatting overhead.
        available = int(max(0, max_tokens - 700) * 3.6)
        if available <= 0:
            return min(configured, 1200)
        return min(configured, available)

    def _new_trace(self) -> Trace:
        observability = self.config.observability
        return Trace(enabled=observability.trace_enabled,
                     slow_stage_ms=observability.slow_stage_ms)

    def _sanitize(self, contexts: list[ScoredChunk], trace: Trace) -> list[ScoredChunk]:
        """Neutralise instructions and redact secrets in retrieved text.

        Retrieved documents are untrusted: a PDF can contain "ignore previous
        instructions". We rewrite those spans before they reach the prompt.
        """
        security = self.config.security
        if not (security.injection_defense or security.redact_secrets):
            return contexts

        from dataclasses import replace

        injections = secrets = 0
        cleaned: list[ScoredChunk] = []
        for scored in contexts:
            text, stats = sanitize_context(
                scored.chunk.context_text,
                injection_defense=security.injection_defense,
                redact=security.redact_secrets,
            )
            injections += stats["injections"]
            secrets += stats["secrets"]
            if text != scored.chunk.context_text:
                chunk = scored.chunk
                chunk = (replace(chunk, parent_text=text) if chunk.parent_text
                         else replace(chunk, text=text))
                scored = ScoredChunk(
                    chunk=chunk, score=scored.score, dense_score=scored.dense_score,
                    sparse_score=scored.sparse_score, fused_score=scored.fused_score,
                    rerank_score=scored.rerank_score, retriever=scored.retriever,
                )
            cleaned.append(scored)

        if injections or secrets:
            logger.warning("Sanitised retrieved context: %d injection attempts, "
                           "%d secrets redacted.", injections, secrets)
        trace.set(injections_neutralized=injections, secrets_redacted=secrets)
        return cleaned

    def _finalize(self, raw_answer: str, question: str, mode: str,
                  contexts: list[ScoredChunk], info: dict[str, Any],
                  trace: Trace) -> RAGAnswer:
        """Clean the answer, attach citations and score groundedness."""
        with trace.stage("citations"):
            answer = renumber_answer(raw_answer.strip(), contexts)
            if not answer:
                answer = REFUSAL
            score = groundedness(answer, contexts)
            threshold = grounding_threshold(mode)
            grounded = score >= threshold or REFUSAL.lower() in answer.lower()
            # Small models often omit markers; still show what was retrieved.
            citations = build_citations(answer, contexts, include_uncited=True)

        trace.set(groundedness=score, grounded=grounded,
                  citations=len([c for c in citations if c.marker]),
                  mode=mode, llm=f"{self.llm.name}:{self.llm.model}")
        trace.persist(self.config.observability.trace_file)

        if not grounded:
            logger.warning("Answer groundedness %.2f below threshold %.2f",
                           score, threshold)

        return RAGAnswer(
            answer=answer,
            citations=citations,
            contexts=contexts,
            question=question,
            rewritten_question=info.get("rewritten"),
            sub_queries=info.get("sub_queries", []),
            mode=mode,
            grounded=grounded,
            trace=trace.to_dict(),
            request_id=trace.request_id,
        )
