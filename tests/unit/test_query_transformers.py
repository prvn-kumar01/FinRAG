"""Unit tests for HyDE and Multi-Query transformers."""
from unittest.mock import MagicMock
import pytest

from src.query.hyde import HyDEQueryTransformer
from src.query.multi_query import MultiQueryRewriter
from src.retrieval.base_retriever import BaseRetriever, SearchResult


class MockRetriever(BaseRetriever):
    """Simple mock retriever for multi-query integration testing."""

    def build_index(self, chunks):
        pass

    def load_index(self):
        return True

    def retrieve(self, query, top_k=10, filter_metadata=None):
        q = query.lower()
        results = []
        if "apple" in q or "net sales" in q or "iphone" in q:
            results.append(
                SearchResult(
                    chunk_id="chunk_aapl_1",
                    text="Apple net sales iPhone was $201B.",
                    score=0.9,
                    metadata={"company": "AAPL"},
                )
            )
        if "cloud" in q or "azure" in q:
            results.append(
                SearchResult(
                    chunk_id="chunk_msft_1",
                    text="Microsoft Cloud and Azure revenue grew 29%.",
                    score=0.85,
                    metadata={"company": "MSFT"},
                )
            )
        if not results:
            results.append(
                SearchResult(
                    chunk_id="chunk_generic",
                    text="General disclosure item.",
                    score=0.1,
                    metadata={},
                )
            )
        return results[:top_k]


class TestHyDEQueryTransformer:
    """Test suite for HyDEQueryTransformer."""

    def test_hyde_fallback_generation(self):
        # Without API key, falls back to deterministic financial excerpt
        transformer = HyDEQueryTransformer(api_key="")
        hypo = transformer.generate_hypothetical_document("What was Apple's total revenue?")

        assert "Item 7" in hypo
        assert "Management's Discussion" in hypo
        assert "Apple's total revenue" in hypo or "total revenue" in hypo
        assert len(hypo) > 50

    def test_hyde_transform_method(self):
        transformer = HyDEQueryTransformer(api_key="")
        result = transformer.transform("Tesla vehicle deliveries 2024")
        assert len(result) > 40
        assert "Tesla vehicle deliveries 2024" in result


class TestMultiQueryRewriter:
    """Test suite for MultiQueryRewriter."""

    def test_multi_query_heuristic_expansion(self):
        rewriter = MultiQueryRewriter(api_key="", num_variants=3)
        question = "What was Apple's revenue growth in FY2024?"
        variants = rewriter.rewrite_query(question)

        # First item must be original query
        assert variants[0] == question
        assert len(variants) >= 2
        # Check that financial synonym "net sales" was generated
        assert any("net sales" in v.lower() for v in variants)

    def test_multi_query_retrieve_and_fuse(self):
        rewriter = MultiQueryRewriter(api_key="", num_variants=2)
        retriever = MockRetriever()

        fused = rewriter.retrieve_and_fuse(
            retriever=retriever,
            question="What is Apple's revenue?",
            top_k=5,
        )

        assert len(fused) >= 1
        # The Apple chunk should be #1 with high RRF score
        assert fused[0].chunk_id == "chunk_aapl_1"
        assert fused[0].score > 0
        assert fused[0].rank == 1
