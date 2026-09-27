"""Semantic chunker using embedding similarity breakpoints.

Splits text at natural topic boundaries by computing cosine similarity between
consecutive text segments. Where similarity drops below a percentile-based
threshold, a breakpoint is inserted — producing variable-size, topic-coherent chunks.
"""
import re
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import (
    EMBEDDING_MODEL,
    MAX_SEMANTIC_CHUNK_SIZE,
    MIN_SEMANTIC_CHUNK_SIZE,
    SEMANTIC_BREAKPOINT_PERCENTILE,
)
from src import logger
from src.chunking.base_chunker import BaseChunker, Chunk


class SemanticChunker(BaseChunker):
    """Splits documents into variable-size chunks at semantic topic boundaries.

    Algorithm:
    1. Split section text into sentences/paragraphs
    2. Compute embeddings for each segment
    3. Calculate cosine similarity between consecutive segments
    4. Detect breakpoints where similarity drops below percentile threshold
    5. Merge small segments to respect minimum chunk size
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        breakpoint_percentile: int = SEMANTIC_BREAKPOINT_PERCENTILE,
        min_chunk_size: int = MIN_SEMANTIC_CHUNK_SIZE,
        max_chunk_size: int = MAX_SEMANTIC_CHUNK_SIZE,
    ):
        self.model_name = model_name
        self.breakpoint_percentile = breakpoint_percentile
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._model = None

    @property
    def model(self):
        """Lazy load SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"SemanticChunker loading embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences, preserving paragraph structure.

        Uses a combination of paragraph breaks and sentence-ending punctuation.
        Keeps [TABLE]...[/TABLE] blocks intact as single units.
        """
        # First, protect TABLE blocks from being split
        table_pattern = r"\[TABLE:.*?\[/TABLE\]"
        table_blocks = list(re.finditer(table_pattern, text, re.DOTALL))

        if not table_blocks:
            # No tables — do standard sentence splitting
            return self._sentence_split(text)

        # Split around table blocks
        segments: List[str] = []
        prev_end = 0

        for match in table_blocks:
            # Process text before this table
            before_text = text[prev_end : match.start()].strip()
            if before_text:
                segments.extend(self._sentence_split(before_text))

            # Keep table block as a single segment
            table_text = match.group(0).strip()
            if table_text:
                segments.append(table_text)

            prev_end = match.end()

        # Process remaining text after last table
        after_text = text[prev_end:].strip()
        if after_text:
            segments.extend(self._sentence_split(after_text))

        return [s for s in segments if s.strip()]

    def _sentence_split(self, text: str) -> List[str]:
        """Split plain text into sentences using paragraph and sentence boundaries."""
        # First split on double newlines (paragraph boundaries)
        paragraphs = re.split(r"\n\s*\n", text)

        sentences: List[str] = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If paragraph is short enough, keep as one segment
            if len(para) <= self.max_chunk_size:
                sentences.append(para)
            else:
                # Split long paragraphs on sentence boundaries
                sent_splits = re.split(r"(?<=[.!?])\s+(?=[A-Z])", para)
                sentences.extend([s.strip() for s in sent_splits if s.strip()])

        return sentences

    def _compute_breakpoints(self, embeddings: np.ndarray) -> List[int]:
        """Find indices where consecutive segment similarity drops below threshold.

        Returns list of indices AFTER which a break should occur.
        E.g., [2, 5] means break after segment 2 and after segment 5.
        """
        if len(embeddings) < 2:
            return []

        # Compute cosine similarities between consecutive segments
        # Embeddings are already normalized by SentenceTransformer when normalize_embeddings=True
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            similarities.append(sim)

        if not similarities:
            return []

        # Calculate threshold using percentile
        threshold = float(np.percentile(similarities, self.breakpoint_percentile))

        # Breakpoints are where similarity drops below threshold
        breakpoints = []
        for i, sim in enumerate(similarities):
            if sim < threshold:
                breakpoints.append(i)

        return breakpoints

    def _merge_small_segments(
        self, segments: List[str], breakpoints: List[int]
    ) -> List[str]:
        """Group segments into chunks based on breakpoints, merging small ones."""
        if not segments:
            return []

        breakpoint_set = set(breakpoints)
        chunks: List[str] = []
        current_parts: List[str] = []

        for i, segment in enumerate(segments):
            current_parts.append(segment)

            is_breakpoint = i in breakpoint_set
            is_last = i == len(segments) - 1
            current_text = "\n\n".join(current_parts)

            if is_breakpoint or is_last:
                # Only break if we have enough text or it's the last segment
                if len(current_text) >= self.min_chunk_size or is_last:
                    chunks.append(current_text)
                    current_parts = []
                # else: keep accumulating (merge with next group)

        # Handle any remaining accumulated text
        if current_parts:
            remaining = "\n\n".join(current_parts)
            if chunks and len(remaining) < self.min_chunk_size:
                # Merge with last chunk if remaining is too small
                chunks[-1] = chunks[-1] + "\n\n" + remaining
            else:
                chunks.append(remaining)

        # Post-process: split any chunks that exceed max_chunk_size
        final_chunks: List[str] = []
        for chunk in chunks:
            if len(chunk) <= self.max_chunk_size:
                final_chunks.append(chunk)
            else:
                # Hard split on sentence boundaries within oversized chunks
                sentences = re.split(r"(?<=[.!?])\s+", chunk)
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) + 1 > self.max_chunk_size and current:
                        final_chunks.append(current.strip())
                        current = sent
                    else:
                        current = current + " " + sent if current else sent
                if current.strip():
                    final_chunks.append(current.strip())

        return final_chunks

    def split_text(self, text: str) -> List[str]:
        """Split text into semantically coherent chunks.

        Public method for use by TableAwareChunker and tests.
        """
        sentences = self._split_into_sentences(text)

        if len(sentences) <= 1:
            return sentences if sentences else []

        # Compute embeddings for all sentences
        embeddings = self.model.encode(
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Find breakpoints
        breakpoints = self._compute_breakpoints(embeddings)

        # Merge segments into chunks
        chunks = self._merge_small_segments(sentences, breakpoints)

        return [c for c in chunks if c.strip()]

    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """Chunk a processed document using semantic splitting, section by section."""
        doc_id = document.get("doc_id", "unknown_doc")
        company = document.get("company", "UNKNOWN")
        filing_type = document.get("filing_type", "10-K")
        filing_period = document.get("filing_period", "FY2024")
        sections = document.get("sections", [])

        chunks: List[Chunk] = []
        global_char_offset = 0
        chunk_idx = 0

        source_sections = sections if sections else [
            {"title": "Full Document", "item_id": "full", "content": document.get("full_text", "")}
        ]

        for sec in source_sections:
            sec_title = sec.get("title", "General")
            sec_item = sec.get("item_id", "General")
            sec_content = sec.get("content", "").strip()

            if not sec_content:
                continue

            split_pieces = self.split_text(sec_content)
            sec_offset = 0

            for piece in split_pieces:
                if not piece.strip():
                    continue

                has_table = "[TABLE:" in piece

                chunk_id = f"{doc_id}_sem_{chunk_idx:04d}"
                metadata = {
                    "doc_id": doc_id,
                    "company": company,
                    "filing_type": filing_type,
                    "filing_period": filing_period,
                    "section_title": sec_title,
                    "item_id": sec_item,
                    "chunker": "semantic",
                    "has_table": has_table,
                    "chunk_type": "table" if has_table else "text",
                }

                c_start = global_char_offset + sec_offset
                c_end = c_start + len(piece)
                sec_offset += len(piece)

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

        logger.debug(f"SemanticChunker generated {len(chunks)} chunks for {doc_id}.")
        return chunks
