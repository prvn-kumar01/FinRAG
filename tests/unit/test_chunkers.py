"""Unit tests for chunking module."""
import pytest
from src.chunking.base_chunker import Chunk
from src.chunking.naive_chunker import NaiveChunker


class TestNaiveChunker:
    """Test suite for NaiveChunker."""

    def test_chunker_initialization_validation(self):
        """Verify chunk_overlap >= chunk_size raises ValueError."""
        with pytest.raises(ValueError):
            NaiveChunker(chunk_size=500, chunk_overlap=500)

        with pytest.raises(ValueError):
            NaiveChunker(chunk_size=500, chunk_overlap=600)

        chunker = NaiveChunker(chunk_size=1000, chunk_overlap=200)
        assert chunker.chunk_size == 1000
        assert chunker.chunk_overlap == 200

    def test_chunk_document_metadata_preservation(self):
        """Verify chunker attaches document-level metadata to all generated chunks."""
        doc = {
            "doc_id": "TEST_10K_FY2024",
            "company": "TEST",
            "company_name": "Test Corporation",
            "filing_type": "10-K",
            "filing_period": "FY2024",
            "sections": [
                {
                    "title": "Item 1 - Business",
                    "item_id": "Item 1",
                    "content": "The company operates in cloud computing and enterprise software. " * 30,
                },
                {
                    "title": "Item 1A - Risk Factors",
                    "item_id": "Item 1A",
                    "content": "Currency risk, interest rates, and cybersecurity incidents could harm business. " * 30,
                },
            ],
        }

        chunker = NaiveChunker(chunk_size=500, chunk_overlap=100)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 2
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.metadata["doc_id"] == "TEST_10K_FY2024"
            assert chunk.metadata["company"] == "TEST"
            assert chunk.metadata["filing_period"] == "FY2024"
            assert chunk.metadata["chunker"] == "naive"
            assert "section_title" in chunk.metadata
            assert len(chunk.text) <= 500 + 50  # Allowance for word/sentence boundaries

    def test_chunk_empty_document(self):
        """Verify chunker handles empty documents gracefully."""
        doc = {
            "doc_id": "EMPTY_DOC",
            "company": "EMPTY",
            "sections": [],
            "full_text": "",
        }
        chunker = NaiveChunker()
        chunks = chunker.chunk_document(doc)
        assert chunks == []
