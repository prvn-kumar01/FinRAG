"""Unit tests for semantic and table-aware chunkers."""
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from src.chunking.base_chunker import Chunk
from src.chunking.semantic_chunker import SemanticChunker
from src.chunking.table_aware_chunker import TableAwareChunker


class TestSemanticChunker:
    """Test suite for SemanticChunker."""

    def test_split_into_sentences_preserves_tables(self):
        chunker = SemanticChunker()
        text = (
            "This is introduction paragraph.\n\n"
            "[TABLE: table_1]\n| Metric | FY2024 |\n| Revenue | $391B |\n[/TABLE]\n\n"
            "This is post-table concluding remarks."
        )
        segments = chunker._split_into_sentences(text)
        assert len(segments) >= 3
        # Check that table block is kept intact as one segment
        table_segs = [s for s in segments if "[TABLE: table_1]" in s]
        assert len(table_segs) == 1
        assert "[/TABLE]" in table_segs[0]

    def test_compute_breakpoints(self):
        chunker = SemanticChunker(breakpoint_percentile=50)
        # Construct embeddings where consecutive similarity drops significantly between items 1 and 2
        # item 0 and 1 are almost identical (cosine sim ~ 1.0)
        # item 2 and 3 are orthogonal or negative
        emb = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.01, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.01],
        ], dtype=np.float32)
        # Normalize
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

        breakpoints = chunker._compute_breakpoints(emb)
        # The transition between segment 1 and segment 2 has lowest similarity, so breakpoint at index 1
        assert 1 in breakpoints

    def test_merge_small_segments(self):
        chunker = SemanticChunker(min_chunk_size=100, max_chunk_size=500)
        segments = [
            "Short sentence 1.",
            "Short sentence 2.",
            "Short sentence 3.",
            "Short sentence 4.",
        ]
        # Breakpoint at 0, but short sentence 1 is only ~17 chars, so it should merge with next
        breakpoints = [0]
        chunks = chunker._merge_small_segments(segments, breakpoints)
        assert len(chunks) >= 1
        # All original text should be present
        combined = " ".join(chunks)
        assert "Short sentence 1." in combined
        assert "Short sentence 4." in combined

    def test_chunk_document_metadata_preservation(self):
        doc = {
            "doc_id": "SEMANTIC_TEST_DOC",
            "company": "AAPL",
            "company_name": "Apple Inc.",
            "filing_type": "10-K",
            "filing_period": "FY2024",
            "sections": [
                {
                    "title": "Item 7 - MD&A",
                    "item_id": "Item 7",
                    "content": "Apple revenue increased due to strong iPhone sales. Services revenue also reached an all-time high.",
                }
            ],
        }
        chunker = SemanticChunker(min_chunk_size=20)
        # Mock model.encode to avoid slow inference in unit test
        with patch.object(chunker, "_model") as mock_model:
            mock_model.encode.return_value = np.array([
                [0.5, 0.5],
                [0.5, 0.5],
            ])
            chunks = chunker.chunk_document(doc)

        assert len(chunks) >= 1
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.metadata["doc_id"] == "SEMANTIC_TEST_DOC"
            assert chunk.metadata["company"] == "AAPL"
            assert chunk.metadata["chunker"] == "semantic"
            assert chunk.metadata["item_id"] == "Item 7"


class TestTableAwareChunker:
    """Test suite for TableAwareChunker."""

    def test_extract_context_prefix(self):
        chunker = TableAwareChunker(context_prefix_sentences=2)
        text_before = "First sentence. Second sentence. Third sentence. Fourth sentence."
        prefix = chunker._extract_context_prefix(text_before, n_sentences=2)
        assert "Third sentence." in prefix
        assert "Fourth sentence." in prefix
        assert "First sentence." not in prefix

    def test_split_around_tables_and_metadata(self):
        chunker = TableAwareChunker(context_prefix_sentences=1)
        doc = {
            "doc_id": "TABLE_TEST_DOC",
            "company": "MSFT",
            "company_name": "Microsoft Corporation",
            "filing_type": "10-K",
            "filing_period": "FY2024",
            "sections": [
                {
                    "title": "Financial Statements",
                    "item_id": "Item 8",
                    "content": (
                        "The company presents the consolidated financial statements below. "
                        "The table summarizes annual results.\n\n"
                        "[TABLE: table_0]\n"
                        "| Segment | FY24 Revenue |\n"
                        "| Productivity | $69,274M |\n"
                        "| Intelligent Cloud | $105,362M |\n"
                        "[/TABLE]\n\n"
                        "Operating income grew across all three segments driven by cloud demand."
                    ),
                }
            ],
        }

        # Mock the semantic chunker model to avoid running SentenceTransformer in test
        with patch.object(chunker.semantic_chunker, "_model") as mock_model:
            mock_model.encode.return_value = np.array([[0.5, 0.5]])
            chunks = chunker.chunk_document(doc)

        assert len(chunks) >= 2

        # Check table chunk
        table_chunks = [c for c in chunks if c.metadata.get("has_table") is True]
        assert len(table_chunks) == 1
        tc = table_chunks[0]
        assert tc.metadata["chunk_type"] == "table"
        assert tc.metadata["table_id"] == "table_0"
        assert tc.metadata["company"] == "MSFT"
        assert "[TABLE: table_0]" in tc.text
        # Check context prefix was prepended
        assert "The table summarizes annual results." in tc.text

        # Check text chunks
        text_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "text"]
        assert len(text_chunks) >= 1
        assert text_chunks[0].metadata["has_table"] is False

    def test_table_metadata_header_and_unrelated_prose_filter(self):
        chunker = TableAwareChunker()
        table_block = (
            "[TABLE: table_22]\n"
            "| Year Ended June 30, | 2026 | 2025 | 2024 |\n"
            "| --- | --- | --- | --- |\n"
            "| Total revenue | 331,839 | 281,724 | 245,122 |\n"
            "| Operating income | 155,237 | 128,528 | 109,433 |\n"
            "| Net income | $133,749 | $101,832 | $88,136 |\n"
            "[/TABLE]"
        )
        header = chunker._build_table_metadata_header("MSFT", "10-K", "Item 8", table_block)
        assert "Company: MSFT" in header
        assert "2026" in header and "2024" in header
        assert "Total revenue" in header
        assert "Operating income" in header
        assert "Net income" in header

        unrelated = "Deloitte & Touche LLP and the internal auditors have full access to the Audit Committee."
        assert chunker._extract_relevant_lead_in(unrelated) == ""
        caption = "The following table shows net sales by reportable segment (dollars in millions):"
        assert chunker._extract_relevant_lead_in(caption) == caption
