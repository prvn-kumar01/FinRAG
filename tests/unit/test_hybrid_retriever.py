"""Unit tests for BM25 and Hybrid retrievers."""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import SearchResult
from src.retrieval.bm25_retriever import BM25Retriever, tokenize_for_bm25
from src.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


class TestBM25Retriever:
    """Test suite for BM25Retriever."""

    def test_tokenize_for_bm25_financial_terms(self):
        text = "Apple's net sales were $391,035 million, up 2.0% in FY2024."
        tokens = tokenize_for_bm25(text)
        assert "$391,035" in tokens or "391,035" in tokens
        assert "2.0%" in tokens
        assert "apple" in tokens
        assert "sales" in tokens

    def test_bm25_build_and_retrieve(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            persist_dir = Path(tmpdir) / "bm25"
            retriever = BM25Retriever(collection_name="test_bm25", persist_dir=persist_dir)

            chunks = [
                Chunk(
                    chunk_id="chunk_aapl",
                    text="Apple reports net sales of $391,035 million for fiscal 2024.",
                    metadata={"company": "AAPL", "filing_period": "FY2024"},
                ),
                Chunk(
                    chunk_id="chunk_tsla",
                    text="Tesla automotive revenues reached $77,100 million with Megapack expansion.",
                    metadata={"company": "TSLA", "filing_period": "FY2024"},
                ),
                Chunk(
                    chunk_id="chunk_msft",
                    text="Microsoft Cloud revenue crossed $105,000 million driven by Azure AI.",
                    metadata={"company": "MSFT", "filing_period": "FY2024"},
                ),
            ]

            retriever.build_index(chunks)
            assert retriever.load_index() is True

            # Query for exact financial term "$391,035"
            results = retriever.retrieve("$391,035", top_k=2)
            assert len(results) >= 1
            assert results[0].chunk_id == "chunk_aapl"
            assert results[0].metadata["company"] == "AAPL"

            # Query with company metadata filter
            filtered = retriever.retrieve(
                "revenue", top_k=5, filter_metadata={"company": "TSLA"}
            )
            assert len(filtered) == 1
            assert filtered[0].chunk_id == "chunk_tsla"


class TestReciprocalRankFusion:
    """Test suite for RRF scoring algorithm."""

    def test_rrf_scoring_and_ranking(self):
        # Retriever 1 ranked list
        res_list_1 = [
            SearchResult(chunk_id="doc_a", text="Doc A", score=0.95, metadata={}, rank=1),
            SearchResult(chunk_id="doc_b", text="Doc B", score=0.80, metadata={}, rank=2),
        ]
        # Retriever 2 ranked list
        res_list_2 = [
            SearchResult(chunk_id="doc_b", text="Doc B", score=10.0, metadata={}, rank=1),
            SearchResult(chunk_id="doc_c", text="Doc C", score=5.0, metadata={}, rank=2),
        ]

        fused = reciprocal_rank_fusion([res_list_1, res_list_2], k=60)
        assert len(fused) == 3

        # doc_b is rank 2 in list 1 (1/(60+2) = 1/62) and rank 1 in list 2 (1/(60+1) = 1/61)
        # doc_a is rank 1 in list 1 (1/61) only
        # doc_c is rank 2 in list 2 (1/62) only
        # doc_b must have the highest combined score!
        assert fused[0].chunk_id == "doc_b"
        assert fused[0].rank == 1
        expected_score_b = (1.0 / 62.0) + (1.0 / 61.0)
        assert abs(fused[0].score - expected_score_b) < 1e-6


class TestHybridRetriever:
    """Test suite for HybridRetriever with mocked components."""

    def test_hybrid_retrieve_merges_dense_and_bm25(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            hybrid = HybridRetriever(
                collection_name="test_hybrid",
                persist_dir=Path(tmpdir) / "hybrid",
            )

            # Mock both retrievers
            dense_results = [
                SearchResult(chunk_id="dense_1", text="Dense text 1", score=0.88, metadata={"company": "AAPL"}, rank=1),
                SearchResult(chunk_id="shared_1", text="Shared text", score=0.82, metadata={"company": "AAPL"}, rank=2),
            ]
            bm25_results = [
                SearchResult(chunk_id="bm25_1", text="BM25 text 1", score=0.90, metadata={"company": "AAPL"}, rank=1),
                SearchResult(chunk_id="shared_1", text="Shared text", score=0.75, metadata={"company": "AAPL"}, rank=2),
            ]

            hybrid.dense_retriever.retrieve = MagicMock(return_value=dense_results)
            hybrid.bm25_retriever.retrieve = MagicMock(return_value=bm25_results)

            fused = hybrid.retrieve("query", top_k=3)

            assert len(fused) == 3
            # shared_1 appears in both lists (rank 2 in both), so its RRF is 1/62 + 1/62 = 2/62 = ~0.03225
            # dense_1 and bm25_1 have rank 1 in one list: 1/61 = ~0.01639
            # shared_1 should be ranked #1
            assert fused[0].chunk_id == "shared_1"
            assert fused[0].rank == 1
