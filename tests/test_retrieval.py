"""Tests for BM25, RRF fusion and the vector store."""

from __future__ import annotations

import pytest

from backend.retriever.bm25 import BM25Index
from backend.retriever.fusion import RankedList, deduplicate, reciprocal_rank_fusion
from backend.utils.types import Chunk, ScoredChunk
from backend.vectorstore.base import matches_filters
from backend.vectorstore.numpy_store import NumpyVectorStore


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class TestBM25:
    def test_finds_exact_rare_token(self, sample_chunks):
        """The case dense retrieval fails at: a rare literal identifier."""
        index = BM25Index()
        index.build(sample_chunks)
        results = index.search("E-4471", k=3)
        assert results, "BM25 returned nothing for an exact token present in the corpus"
        assert "E-4471" in results[0][0].text

    def test_ranks_by_relevance(self, sample_chunks):
        index = BM25Index()
        index.build(sample_chunks)
        results = index.search("gradient descent learning rate", k=3)
        assert results
        assert "gradient" in results[0][0].text.lower()

    def test_empty_index_returns_empty(self):
        assert BM25Index().search("anything", k=5) == []

    def test_unknown_terms_return_empty(self, sample_chunks):
        index = BM25Index()
        index.build(sample_chunks)
        assert index.search("zzzzz qqqqq", k=5) == []

    def test_stopword_only_query_returns_empty(self, sample_chunks):
        index = BM25Index()
        index.build(sample_chunks)
        assert index.search("the and of", k=5) == []

    def test_idf_is_non_negative(self, sample_chunks):
        """The ln(1+x) form must not yield negative IDF for common terms."""
        index = BM25Index()
        index.build(sample_chunks)
        assert all(v >= 0 for v in index._idf.values())

    def test_scores_descend(self, sample_chunks):
        index = BM25Index()
        index.build(sample_chunks)
        scores = [s for _, s in index.search("gradient weight network", k=5)]
        assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #
class TestRRF:
    @staticmethod
    def _chunk(cid: str) -> Chunk:
        return Chunk(chunk_id=cid, document_id="d", text=f"text {cid}")

    def test_agreement_outranks_single_retriever(self):
        """A chunk both retrievers rank first must beat one only dense ranks first."""
        shared, dense_only = self._chunk("shared"), self._chunk("dense_only")
        fused = reciprocal_rank_fusion([
            RankedList("dense", [(shared, 0.9), (dense_only, 0.8)]),
            RankedList("sparse", [(shared, 5.0)]),
        ])
        assert fused[0].chunk.chunk_id == "shared"
        assert fused[0].fused_score > fused[1].fused_score

    def test_records_both_retrievers(self):
        chunk = self._chunk("a")
        fused = reciprocal_rank_fusion([
            RankedList("dense", [(chunk, 0.9)]),
            RankedList("sparse", [(chunk, 3.0)]),
        ])
        assert "dense" in fused[0].retriever and "sparse" in fused[0].retriever
        assert fused[0].dense_score == 0.9
        assert fused[0].sparse_score == 3.0

    def test_score_matches_formula(self):
        """RRF(d) = sum of weight / (k + rank)."""
        chunk = self._chunk("a")
        fused = reciprocal_rank_fusion(
            [RankedList("dense", [(chunk, 0.5)], weight=1.0)], k=60
        )
        assert fused[0].fused_score == pytest.approx(1 / 61)

    def test_weights_are_applied(self):
        a, b = self._chunk("a"), self._chunk("b")
        fused = reciprocal_rank_fusion([
            RankedList("dense", [(a, 0.5)], weight=0.1),
            RankedList("sparse", [(b, 0.5)], weight=10.0),
        ])
        assert fused[0].chunk.chunk_id == "b"

    def test_empty_input(self):
        assert reciprocal_rank_fusion([]) == []

    def test_top_n_truncates(self):
        chunks = [self._chunk(str(i)) for i in range(10)]
        fused = reciprocal_rank_fusion(
            [RankedList("dense", [(c, 1.0) for c in chunks])], top_n=3
        )
        assert len(fused) == 3


class TestDeduplicate:
    def test_removes_near_duplicates(self):
        text = "the quick brown fox jumps over the lazy dog every single morning"
        items = [
            ScoredChunk(chunk=Chunk(chunk_id="a", document_id="d", text=text)),
            ScoredChunk(chunk=Chunk(chunk_id="b", document_id="d", text=text)),
            ScoredChunk(chunk=Chunk(chunk_id="c", document_id="d",
                                    text="completely unrelated content about biology")),
        ]
        assert len(deduplicate(items)) == 2

    def test_keeps_distinct(self, sample_chunks):
        items = [ScoredChunk(chunk=c) for c in sample_chunks]
        assert len(deduplicate(items)) == len(sample_chunks)


# --------------------------------------------------------------------------- #
# Metadata filtering
# --------------------------------------------------------------------------- #
class TestFilters:
    def test_equality(self, sample_chunks):
        assert matches_filters(sample_chunks[0], {"filename": "ml.pdf"})
        assert not matches_filters(sample_chunks[0], {"filename": "other.pdf"})

    def test_membership(self, sample_chunks):
        assert matches_filters(sample_chunks[0], {"filename": ["ml.pdf", "x.pdf"]})

    def test_range(self, sample_chunks):
        assert matches_filters(sample_chunks[3], {"page": {"gte": 3}})
        assert not matches_filters(sample_chunks[0], {"page": {"gte": 3}})

    def test_contains_is_case_insensitive(self, sample_chunks):
        assert matches_filters(sample_chunks[0], {"section": {"contains": "guide"}})

    def test_empty_filters_match_everything(self, sample_chunks):
        assert matches_filters(sample_chunks[0], None)
        assert matches_filters(sample_chunks[0], {})

    def test_type_mismatch_does_not_raise(self, sample_chunks):
        assert not matches_filters(sample_chunks[0], {"page": {"gte": "not-a-number"}})


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
class TestNumpyVectorStore:
    def test_add_and_search(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        vectors = fake_embedder.embed_documents([c.text for c in sample_chunks])
        assert store.add(sample_chunks, vectors) == len(sample_chunks)
        assert store.count() == len(sample_chunks)
        assert len(store.search(fake_embedder.embed_query("gradient"), k=3)) == 3

    def test_persistence_round_trip(self, tmp_path, sample_chunks, fake_embedder):
        """The bug that np.save's .npy suffix behaviour originally caused."""
        vectors = fake_embedder.embed_documents([c.text for c in sample_chunks])
        NumpyVectorStore(tmp_path).add(sample_chunks, vectors)

        reloaded = NumpyVectorStore(tmp_path)
        assert reloaded.count() == len(sample_chunks)
        assert {c.chunk_id for c in reloaded.get_all()} == {c.chunk_id for c in sample_chunks}

    def test_upsert_is_idempotent(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        vectors = fake_embedder.embed_documents([c.text for c in sample_chunks])
        store.add(sample_chunks, vectors)
        store.add(sample_chunks, vectors)
        assert store.count() == len(sample_chunks)

    def test_delete_document(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks, fake_embedder.embed_documents([c.text for c in sample_chunks]))
        assert store.delete_document("doc1") == 3
        assert store.count() == 2
        assert all(c.document_id == "doc2" for c in store.get_all())

    def test_delete_survives_reload(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks, fake_embedder.embed_documents([c.text for c in sample_chunks]))
        store.delete_document("doc1")
        assert NumpyVectorStore(tmp_path).count() == 2

    def test_search_respects_filters(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks, fake_embedder.embed_documents([c.text for c in sample_chunks]))
        results = store.search(fake_embedder.embed_query("anything"), k=5,
                               filters={"filename": "ops.pdf"})
        assert results
        assert all(c.filename == "ops.pdf" for c, _ in results)

    def test_dimension_mismatch_raises(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks[:1], fake_embedder.embed_documents([sample_chunks[0].text]))
        with pytest.raises(ValueError, match="dimension"):
            store.add(sample_chunks[1:2], [[0.1, 0.2, 0.3]])

    def test_mismatched_lengths_raise(self, tmp_path, sample_chunks):
        with pytest.raises(ValueError):
            NumpyVectorStore(tmp_path).add(sample_chunks, [[0.1] * 64])

    def test_empty_search_returns_empty(self, tmp_path):
        assert NumpyVectorStore(tmp_path).search([0.1] * 64, k=5) == []

    def test_documents_summary(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks, fake_embedder.embed_documents([c.text for c in sample_chunks]))
        summary = {d["document_id"]: d["chunks"] for d in store.documents()}
        assert summary == {"doc1": 3, "doc2": 2}

    def test_clear(self, tmp_path, sample_chunks, fake_embedder):
        store = NumpyVectorStore(tmp_path)
        store.add(sample_chunks, fake_embedder.embed_documents([c.text for c in sample_chunks]))
        store.clear()
        assert store.count() == 0
        assert NumpyVectorStore(tmp_path).count() == 0
