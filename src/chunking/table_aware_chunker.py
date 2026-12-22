"""Table-aware chunker for FinRAG-Eval Lab.

Orchestrates chunking by keeping financial tables as atomic units and applying
semantic chunking to non-table text regions. Each table is preserved intact
with a context prefix (surrounding sentences) for retrieval relevance.
"""
import re
from typing import Any, Dict, List, Optional

from config.settings import (
    EMBEDDING_MODEL,
    MAX_SEMANTIC_CHUNK_SIZE,
    MIN_SEMANTIC_CHUNK_SIZE,
    SEMANTIC_BREAKPOINT_PERCENTILE,
    TABLE_CONTEXT_PREFIX_SENTENCES,
)
from src import logger
from src.chunking.base_chunker import BaseChunker, Chunk
from src.chunking.semantic_chunker import SemanticChunker


class TableAwareChunker(BaseChunker):
    """Chunker that preserves financial tables as atomic units.

    Strategy:
    1. Scan text for [TABLE: table_X]...[/TABLE] markers
    2. Extract each table block as a single, atomic chunk (never split)
    3. Add context prefix (N sentences before the table) for retrieval
    4. Apply SemanticChunker to non-table text regions
    5. Enrich metadata with table-specific fields
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        breakpoint_percentile: int = SEMANTIC_BREAKPOINT_PERCENTILE,
        min_chunk_size: int = MIN_SEMANTIC_CHUNK_SIZE,
        max_chunk_size: int = MAX_SEMANTIC_CHUNK_SIZE,
        context_prefix_sentences: int = TABLE_CONTEXT_PREFIX_SENTENCES,
    ):
        self.context_prefix_sentences = context_prefix_sentences
        self.semantic_chunker = SemanticChunker(
            model_name=model_name,
            breakpoint_percentile=breakpoint_percentile,
            min_chunk_size=min_chunk_size,
            max_chunk_size=max_chunk_size,
        )

    @property
    def model(self):
        """Access the underlying embedding model (for lazy loading consistency)."""
        return self.semantic_chunker.model

    def _extract_context_prefix(self, text_before: str, n_sentences: int) -> str:
        """Extract the last N sentences from text preceding a table.

        Provides retrieval context — e.g., 'The following table summarizes revenue...'
        """
        if not text_before.strip():
            return ""

        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text_before.strip())
        # Take last N sentences
        prefix_sentences = sentences[-n_sentences:] if len(sentences) >= n_sentences else sentences
        return " ".join(prefix_sentences).strip()

    @staticmethod
    def _extract_relevant_lead_in(text_before: str) -> str:
        """Keep only the immediate preceding line/sentence when it looks like a table caption or lead-in."""
        if not text_before or not text_before.strip():
            return ""

        lines = [ln.strip() for ln in text_before.strip().splitlines() if ln.strip()]
        last_line = lines[-1] if lines else ""
        lead_in_cues = (
            "following table",
            "table summarizes",
            "table shows",
            "table presents",
            "as follows",
            "in millions",
            "in billions",
            "dollars in",
            "statements of",
            "balance sheet",
            "income statement",
        )
        last_lower = last_line.lower()
        if any(cue in last_lower for cue in lead_in_cues):
            return last_line[-240:]
        # Keep short headings (e.g., "Gross Margin", "INCOME STATEMENTS") and drop unrelated narrative paragraphs
        if 0 < len(last_line) <= 80 and not last_line.endswith("."):
            return last_line
        return ""

    @staticmethod
    def _build_table_metadata_header(
        company: str,
        filing_type: str,
        sec_title: str,
        table_block: str,
        max_row_labels: int = 24,
    ) -> str:
        """Build a concise structured summary directly from the table's own headers and row labels."""
        lines = [ln.strip() for ln in table_block.splitlines() if ln.strip().startswith("|")]
        if not lines:
            return f"[Table Summary] Company: {company} | Filing: {filing_type} | Section: {sec_title}"

        columns: List[str] = []
        row_labels: List[str] = []
        seen_labels: set[str] = set()

        for row_idx, line in enumerate(lines):
            cells = [re.sub(r"\s+", " ", c).strip() for c in line.strip("|").split("|")]
            non_empty = [c for c in cells if c and not re.fullmatch(r"[:\-\s]+", c)]
            if not non_empty:
                continue

            # Capture fiscal years / column headers from the first 3 non-separator rows
            if row_idx < 4:
                for cell in non_empty:
                    if re.search(r"\b(?:19|20)\d{2}\b", cell) and cell not in columns and len(cell) <= 32:
                        columns.append(cell)

            label = cells[0].strip(" :;.,") if cells else ""
            if (
                label
                and not re.fullmatch(r"[:\-\s]+", label)
                and not re.fullmatch(r"[\$\(\)\d,\.%—–]+", label)
                and len(label) <= 60
                and label.lower() not in seen_labels
            ):
                seen_labels.add(label.lower())
                row_labels.append(label)
                if len(row_labels) >= max_row_labels:
                    break

        parts = [f"Company: {company}", f"Filing: {filing_type}", f"Section: {sec_title}"]
        if columns:
            parts.append(f"Columns: {', '.join(columns[:6])}")
        if row_labels:
            parts.append(f"Line Items: {', '.join(row_labels)}")
        return "[Table Summary] " + " | ".join(parts)

    def _split_around_tables(
        self,
        text: str,
        company: str = "UNKNOWN",
        filing_type: str = "10-K",
        sec_title: str = "General",
    ) -> List[Dict[str, Any]]:
        """Split text into regions: table blocks and non-table text blocks.

        Returns list of dicts: {"type": "table"|"text", "content": str, "table_id": str|None}
        """
        table_pattern = r"\[TABLE:\s*(table_\d+)\](.*?)\[/TABLE\]"
        matches = list(re.finditer(table_pattern, text, re.DOTALL))

        if not matches:
            return [{"type": "text", "content": text, "table_id": None}]

        regions: List[Dict[str, Any]] = []
        prev_end = 0

        for match in matches:
            # Text before this table
            before_text = text[prev_end : match.start()].strip()

            # Add non-table text region
            if before_text:
                regions.append(
                    {"type": "text", "content": before_text, "table_id": None}
                )

            # Build structured table summary + relevant caption/lead-in only (no unrelated prose)
            table_id = match.group(1)
            table_content = match.group(0)
            summary_header = self._build_table_metadata_header(
                company=company,
                filing_type=filing_type,
                sec_title=sec_title,
                table_block=table_content,
            )
            lead_in = self._extract_relevant_lead_in(before_text)

            prefix_parts = [summary_header]
            if lead_in:
                prefix_parts.append(lead_in)
            table_with_context = "\n".join(prefix_parts) + f"\n\n{table_content}"

            regions.append(
                {
                    "type": "table",
                    "content": table_with_context,
                    "table_id": table_id,
                }
            )

            prev_end = match.end()

        # Text after last table
        after_text = text[prev_end:].strip()
        if after_text:
            regions.append({"type": "text", "content": after_text, "table_id": None})

        return regions

    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """Chunk a processed document, preserving tables as atomic units."""
        doc_id = document.get("doc_id", "unknown_doc")
        company = document.get("company", "UNKNOWN")
        filing_type = document.get("filing_type", "10-K")
        filing_period = document.get("filing_period", "FY2024")
        sections = document.get("sections", [])

        chunks: List[Chunk] = []
        global_char_offset = 0
        chunk_idx = 0

        source_sections = sections if sections else [
            {
                "title": "Full Document",
                "item_id": "full",
                "content": document.get("full_text", ""),
            }
        ]

        for sec in source_sections:
            sec_title = sec.get("title", "General")
            sec_item = sec.get("item_id", "General")
            sec_content = sec.get("content", "").strip()

            if not sec_content:
                continue

            # Split section into table and text regions
            regions = self._split_around_tables(
                sec_content,
                company=company,
                filing_type=filing_type,
                sec_title=sec_title,
            )
            sec_offset = 0

            for region in regions:
                region_type = region["type"]
                region_content = region["content"]
                table_id = region.get("table_id")

                if not region_content.strip():
                    continue

                if region_type == "table":
                    # Table: keep as single atomic chunk
                    chunk_id = f"{doc_id}_tbl_{chunk_idx:04d}"
                    metadata = {
                        "doc_id": doc_id,
                        "company": company,
                        "filing_type": filing_type,
                        "filing_period": filing_period,
                        "section_title": sec_title,
                        "item_id": sec_item,
                        "chunker": "table_aware",
                        "has_table": True,
                        "chunk_type": "table",
                        "table_id": table_id or "",
                    }

                    c_start = global_char_offset + sec_offset
                    c_end = c_start + len(region_content)
                    sec_offset += len(region_content)

                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            text=region_content,
                            metadata=metadata,
                            char_start=c_start,
                            char_end=c_end,
                            chunk_index=chunk_idx,
                        )
                    )
                    chunk_idx += 1

                else:
                    # Text: apply semantic chunking
                    text_pieces = self.semantic_chunker.split_text(region_content)

                    for piece in text_pieces:
                        if not piece.strip():
                            continue

                        chunk_id = f"{doc_id}_sem_{chunk_idx:04d}"
                        metadata = {
                            "doc_id": doc_id,
                            "company": company,
                            "filing_type": filing_type,
                            "filing_period": filing_period,
                            "section_title": sec_title,
                            "item_id": sec_item,
                            "chunker": "table_aware",
                            "has_table": False,
                            "chunk_type": "text",
                            "table_id": "",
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

        table_chunks = sum(1 for c in chunks if c.metadata.get("has_table"))
        text_chunks = len(chunks) - table_chunks
        logger.debug(
            f"TableAwareChunker generated {len(chunks)} chunks for {doc_id} "
            f"({table_chunks} table, {text_chunks} text)."
        )
        return chunks
