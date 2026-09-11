"""Naive fixed-size character chunking implementation for FinRAG-Eval Lab.

Implements recursive character splitting with fixed window size and overlap,
preserving company, section, and filing metadata across all generated chunks.
"""
from typing import Any, Dict, List, Optional

from config.settings import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src import logger
from src.chunking.base_chunker import BaseChunker, Chunk


class NaiveChunker(BaseChunker):
    """Splits documents into fixed-size chunks using recursive character splitting."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Optional[List[str]] = None,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text by priority separators until each part fits chunk_size."""
        final_chunks: List[str] = []
        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator != "" else list(text)

        # Merge splits respecting chunk_size and chunk_overlap
        current_doc: List[str] = []
        total_len = 0

        for piece in splits:
            piece_len = len(piece) + (len(separator) if current_doc else 0)
            if total_len + piece_len > self.chunk_size:
                if current_doc:
                    doc_text = separator.join(current_doc).strip()
                    if doc_text:
                        final_chunks.append(doc_text)

                    # Keep overlap from the end of current_doc
                    while total_len > self.chunk_overlap and current_doc:
                        removed = current_doc.pop(0)
                        total_len -= len(removed) + len(separator)

                # If a single piece is itself larger than chunk_size, split it further
                if len(piece) > self.chunk_size:
                    if new_separators:
                        sub_chunks = self._split_text(piece, new_separators)
                        final_chunks.extend(sub_chunks)
                    else:
                        # Hard character slice
                        for start in range(0, len(piece), self.chunk_size - self.chunk_overlap):
                            final_chunks.append(piece[start:start + self.chunk_size])
                    current_doc = []
                    total_len = 0
                    continue

            current_doc.append(piece)
            total_len += piece_len

        if current_doc:
            doc_text = separator.join(current_doc).strip()
            if doc_text:
                final_chunks.append(doc_text)

        return final_chunks

    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """Chunk a processed document dictionary, section by section."""
        doc_id = document.get("doc_id", "unknown_doc")
        company = document.get("company", "UNKNOWN")
        filing_type = document.get("filing_type", "10-K")
        filing_period = document.get("filing_period", "FY2024")
        sections = document.get("sections", [])

        chunks: List[Chunk] = []
        global_char_offset = 0
        chunk_idx = 0

        if sections:
            for sec in sections:
                sec_title = sec.get("title", "General")
                sec_item = sec.get("item_id", "General")
                sec_content = sec.get("content", "").strip()

                if not sec_content:
                    continue

                split_pieces = self._split_text(sec_content, self.separators)
                sec_offset = 0

                for piece in split_pieces:
                    if not piece.strip():
                        continue

                    chunk_id = f"{doc_id}_chunk_{chunk_idx:04d}"
                    metadata = {
                        "doc_id": doc_id,
                        "company": company,
                        "filing_type": filing_type,
                        "filing_period": filing_period,
                        "section_title": sec_title,
                        "item_id": sec_item,
                        "chunker": "naive",
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                    }

                    c_start = global_char_offset + sec_offset
                    c_end = c_start + len(piece)
                    sec_offset += max(1, len(piece) - self.chunk_overlap)

                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            text=piece,
                            metadata=metadata,
                            char_start=c_start,
                            char_end=c_end,
                            chunk_index=chunk_idx,
                        )
                    )
                    chunk_idx += 1

                global_char_offset += len(sec_content)
        else:
            # Fallback to full_text if sections are not available
            full_text = document.get("full_text", "").strip()
            split_pieces = self._split_text(full_text, self.separators)
            for piece in split_pieces:
                if not piece.strip():
                    continue
                chunk_id = f"{doc_id}_chunk_{chunk_idx:04d}"
                metadata = {
                    "doc_id": doc_id,
                    "company": company,
                    "filing_type": filing_type,
                    "filing_period": filing_period,
                    "section_title": "Full Document",
                    "item_id": "full",
                    "chunker": "naive",
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                }
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=piece,
                        metadata=metadata,
                        char_start=global_char_offset,
                        char_end=global_char_offset + len(piece),
                        chunk_index=chunk_idx,
                    )
                )
                global_char_offset += max(1, len(piece) - self.chunk_overlap)
                chunk_idx += 1

        logger.debug(f"NaiveChunker generated {len(chunks)} chunks for {doc_id}.")
        return chunks
