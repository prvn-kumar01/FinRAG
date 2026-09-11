"""Table extraction and normalization for SEC financial filings.

Handles SEC-specific table quirks such as isolated currency symbols in separate
cells, multi-line headers, parenthesized negative numbers, and markdown conversion.
"""
import re
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup, Tag
from src import logger


def clean_cell_text(text: str) -> str:
    """Clean and normalize text inside an HTML table cell."""
    if not text:
        return ""
    # Replace non-breaking spaces and other Unicode whitespace
    cleaned = text.replace("\xa0", " ").replace("\u200b", "")
    # Normalize multiple whitespace characters into single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def merge_isolated_currency_cells(cells: List[str]) -> List[str]:
    """Merge isolated currency symbols ('$', '€', '£') or parenthesis with subsequent numeric cells.
    
    SEC filings frequently place '$' in its own separate column next to the number.
    Example: ['Cash and equivalents', '$', '35,934', '$', '29,943']
    Becomes: ['Cash and equivalents', '$35,934', '$29,943']
    """
    merged: List[str] = []
    skip_next = False

    for i, cell in enumerate(cells):
        if skip_next:
            skip_next = False
            continue

        # Check if current cell is solely a currency symbol
        if cell in ["$", "€", "£", "¥"] and i + 1 < len(cells):
            next_cell = cells[i + 1]
            # If next cell looks like a number or dash
            if re.match(r"^[\d,\.\(\)\-]+$", next_cell):
                merged.append(f"{cell}{next_cell}")
                skip_next = True
                continue

        # Check for closing parenthesis alone
        if cell == ")" and merged:
            merged[-1] = f"{merged[-1]})"
            continue

        merged.append(cell)

    return merged


def table_to_markdown(headers: List[str], rows: List[List[str]]) -> str:
    """Convert table headers and rows into clean GitHub-flavored Markdown."""
    if not headers and not rows:
        return ""

    num_cols = max(len(headers), max((len(r) for r in rows), default=0))
    if num_cols == 0:
        return ""

    # Pad headers if needed
    padded_headers = headers + [""] * (num_cols - len(headers))
    # Escape pipe characters in cell content
    escaped_headers = [h.replace("|", "\\|") for h in padded_headers]

    lines = []
    lines.append("| " + " | ".join(escaped_headers) + " |")
    lines.append("| " + " | ".join(["---"] * num_cols) + " |")

    for row in rows:
        padded_row = row + [""] * (num_cols - len(row))
        escaped_row = [c.replace("|", "\\|") for c in padded_row]
        lines.append("| " + " | ".join(escaped_row) + " |")

    return "\n".join(lines)


class TableExtractor:
    """Extracts and normalizes tables from SEC HTML filings."""

    def __init__(self, min_rows: int = 2, min_cols: int = 2):
        self.min_rows = min_rows
        self.min_cols = min_cols

    def extract_table(self, table_tag: Tag, table_id: str = "table_0") -> Optional[Dict[str, Any]]:
        """Extract a single table tag into structured data and Markdown representation."""
        tr_tags = table_tag.find_all("tr")
        if len(tr_tags) < self.min_rows:
            return None

        raw_rows: List[List[str]] = []
        for tr in tr_tags:
            cells = tr.find_all(["th", "td"])
            cell_texts = [clean_cell_text(c.get_text()) for c in cells]
            # Merge isolated currency symbols
            merged_cells = merge_isolated_currency_cells(cell_texts)
            # Remove trailing empty strings
            while merged_cells and not merged_cells[-1]:
                merged_cells.pop()
            if any(merged_cells):  # Keep only non-empty rows
                raw_rows.append(merged_cells)

        if len(raw_rows) < self.min_rows:
            return None

        # Determine max column count
        max_cols = max(len(r) for r in raw_rows)
        if max_cols < self.min_cols:
            return None

        # Determine header: first row if it has content, or th tags
        th_tags = tr_tags[0].find_all("th")
        if th_tags:
            headers = [clean_cell_text(th.get_text()) for th in th_tags]
            headers = merge_isolated_currency_cells(headers)
            data_rows = raw_rows[1:] if len(raw_rows) > 1 else []
        else:
            headers = raw_rows[0]
            data_rows = raw_rows[1:]

        markdown = table_to_markdown(headers, data_rows)

        # Heuristic for financial table (contains currency, years, percentages)
        all_text = " ".join(" ".join(r) for r in raw_rows)
        is_financial = bool(
            re.search(r"(\$|USD|revenue|income|expense|margin|shares|assets|liabilities|\b202\d\b)", all_text, re.IGNORECASE)
        )

        return {
            "table_id": table_id,
            "headers": headers,
            "rows": data_rows,
            "markdown": markdown,
            "row_count": len(data_rows),
            "col_count": max_cols,
            "is_financial": is_financial,
        }

    def extract_all_tables(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        """Extract all valid structured tables from a BeautifulSoup document."""
        tables = soup.find_all("table")
        extracted = []
        idx = 0

        for table in tables:
            parsed = self.extract_table(table, table_id=f"table_{idx}")
            if parsed:
                extracted.append(parsed)
                idx += 1

        logger.debug(f"Extracted {len(extracted)} valid data tables from {len(tables)} raw <table> tags.")
        return extracted
