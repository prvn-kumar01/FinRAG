"""Unit tests for retrieval module."""
import tempfile
from pathlib import Path
import pytest

from src.chunking.base_chunker import Chunk
from src.retrieval.dense_retriever import DenseRetriever


class TestDenseRetriever:
    """Test suite for DenseRetriever."""

    def test_dense_retriever_indexing_and_retrieval(self):
        """Verify building index and querying returns scored results."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            persist_dir = Path(tmpdir) / "test_store"
            retriever = DenseRetriever(collection_name="test_collection", persist_dir=persist_dir)

            sample_chunks = [
                Chunk(
                    chunk_id="c1",
                    text="Apple Inc. reports record revenue for fiscal year 2024 driven by iPhone 16 sales.",
                    metadata={"company": "AAPL", "filing_period": "FY2024"},
                ),
                Chunk(
                    chunk_id="c2",
                    text="Tesla expands its Megapack and Powerwall energy storage deployments globally.",
                    metadata={"company": "TSLA", "filing_period": "FY2024"},
                ),
                Chunk(
                    chunk_id="c3",
                    text="Microsoft Cloud and Azure revenue grew substantially over the fiscal period.",
                    metadata={"company": "MSFT", "filing_period": "FY2024"},
                ),
            ]

            retriever.build_index(sample_chunks)
            assert retriever.load_index() is True

            # Query regarding Apple
            results = retriever.retrieve("What was Apple's revenue?", top_k=2)
            assert len(results) >= 1
            assert results[0].metadata["company"] == "AAPL"
            assert results[0].score >= 0.0 and results[0].score <= 1.0

            # Test company isolation filter
            tsla_results = retriever.retrieve(
                "cloud revenue",
                top_k=2,
                filter_metadata={"company": "TSLA"},
            )
            for r in tsla_results:
                assert r.metadata["company"] == "TSLA"

            retriever.close()
