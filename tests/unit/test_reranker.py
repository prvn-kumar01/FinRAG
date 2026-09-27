"""Unit tests for Cross-Encoder Reranker."""
from unittest.mock import MagicMock, patch
import pytest

from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import SearchResult
from src.retrieval.reranker import CrossEncoderReranker


class TestCrossEncoderReranker:
    """Test suite for CrossEncoderReranker."""

    def test_reranker_empty_candidates(self):
        reranker = CrossEncoderReranker()
        results = reranker.rerank("What is Apple revenue?", [])
        assert results == []

    def test_reranker_scoring_and_ranking_mock(self):
        reranker = CrossEncoderReranker()

        candidates = [
            SearchResult(
                chunk_id="c_tsla",
                text="Tesla delivered 1.8 million vehicles in fiscal 2023.",
                score=0.45,
                metadata={"company": "TSLA"},
            ),
            SearchResult(
                chunk_id="c_aapl",
                text="Apple iPhone revenue was $201,183 million in fiscal 2024.",
                score=0.40,
                metadata={"company": "AAPL"},
            ),
        ]

        # Mock model predict to return higher score for the Apple excerpt
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.12, 0.95]  # c_tsla=0.12, c_aapl=0.95
        reranker._model = mock_model

        results = reranker.rerank("What was Apple's iPhone revenue?", candidates, top_k=2)

        assert len(results) == 2
        assert results[0].chunk_id == "c_aapl"
        assert results[0].rank == 1
        assert pytest.approx(results[0].score, 0.01) == 0.95
        assert results[0].metadata["original_score"] == 0.40
        assert results[0].metadata["rerank_score"] == 0.95

        assert results[1].chunk_id == "c_tsla"
        assert results[1].rank == 2
        assert pytest.approx(results[1].score, 0.01) == 0.12

    def test_reranker_with_chunks_input(self):
        reranker = CrossEncoderReranker()

        chunks = [
            Chunk(
                chunk_id="chk_1",
                text="Microsoft Azure growth accelerated to 29% in constant currency.",
                metadata={"company": "MSFT"},
            )
        ]

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.88]
        reranker._model = mock_model

        results = reranker.rerank("Azure growth", chunks, top_k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "chk_1"
        assert results[0].rank == 1
        assert pytest.approx(results[0].score, 0.01) == 0.88

    def test_reranker_handles_prediction_exception_gracefully(self):
        reranker = CrossEncoderReranker()

        candidates = [
            SearchResult(
                chunk_id="c1",
                text="Text 1",
                score=0.9,
                metadata={"company": "AAPL"},
            ),
            SearchResult(
                chunk_id="c2",
                text="Text 2",
                score=0.8,
                metadata={"company": "MSFT"},
            ),
        ]

        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("Inference memory fault")
        reranker._model = mock_model

        # Should not crash; gracefully fall back to original ordering
        results = reranker.rerank("test query", candidates, top_k=2)
        assert len(results) == 2
        assert results[0].chunk_id == "c1"
        assert results[1].chunk_id == "c2"
