"""HTML Parser for SEC 10-K and 10-Q filings.

Extracts clean text, preserves tables as structured markdown, isolates key
statutory sections (Item 1, 1A, 7, 7A, 8), and removes boilerplate/TOC duplicates.
"""
import re
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src import logger
from src.ingestion.table_extractor import TableExtractor, clean_cell_text

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Standard SEC 10-K items and titles
KNOWN_10K_ITEMS = [
    ("Item 1A", "Risk Factors"),
    ("Item 1B", "Unresolved Staff Comments"),
    ("Item 1C", "Cybersecurity"),
    ("Item 1", "Business"),
    ("Item 2", "Properties"),
    ("Item 3", "Legal Proceedings"),
    ("Item 4", "Mine Safety Disclosures"),
    ("Item 5", "Market for Registrant's Common Equity"),
    ("Item 6", "Reserved"),
    ("Item 7A", "Quantitative and Qualitative Disclosures About Market Risk"),
    ("Item 7", "Management's Discussion and Analysis (MD&A)"),
    ("Item 8", "Financial Statements and Supplementary Data"),
    ("Item 9A", "Controls and Procedures"),
    ("Item 9B", "Other Information"),
    ("Item 9", "Changes in and Disagreements with Accountants"),
]

# Standard SEC 10-Q items
KNOWN_10Q_ITEMS = [
    ("Part I, Item 1", "Financial Statements"),
    ("Part I, Item 2", "Management's Discussion and Analysis (MD&A)"),
    ("Part I, Item 3", "Quantitative and Qualitative Disclosures About Market Risk"),
    ("Part I, Item 4", "Controls and Procedures"),
    ("Part II, Item 1A", "Risk Factors"),
    ("Part II, Item 1", "Legal Proceedings"),
    ("Part II, Item 6", "Exhibits"),
]


class SecHtmlParser:
    """Parses SEC filing HTML into structured sections, tables, and cleaned text."""

    def __init__(self, min_section_chars: int = 50):
        self.table_extractor = TableExtractor()
        self.min_section_chars = min_section_chars

    def clean_soup(self, soup: BeautifulSoup) -> None:
        """Strip tags that contain styling, scripts, or non-content metadata."""
        for tag in soup(["script", "style", "meta", "noscript", "head", "link"]):
            tag.decompose()

    def extract_fiscal_period(self, text: str, default: str = "FY2024") -> str:
        """Extract fiscal year or period from text heuristics."""
        # Check for fiscal year ended ... 202X
        fy_match = re.search(r"fiscal year ended\s+([A-Za-z]+\s+\d{1,2},\s+(202\d))", text, re.IGNORECASE)
        if fy_match:
            return f"FY{fy_match.group(2)}"

        # Check for for the period ended ...
        period_match = re.search(r"for the (?:quarterly|fiscal) period ended\s+([A-Za-z]+\s+\d{1,2},\s+(202\d))", text, re.IGNORECASE)
        if period_match:
            return f"FY{period_match.group(2)}"

        # Check for 2024 Form 10-K
        form_year = re.search(r"(202\d)\s+Form\s+10-[KQ]", text, re.IGNORECASE)
        if form_year:
            return f"FY{form_year.group(1)}"

        return default

    def extract_sections(self, text: str, filing_type: str = "10-K") -> List[Dict[str, Any]]:
        """Split filing text into identifiable statutory sections (Items).
        
        Uses regex to locate Item headers, ignores Table of Contents listings
        (identified by dense clustering / short length), and extracts the body.
        """
        # Build candidate pattern for items (must be followed by title, not cross-reference like 'of this Form')
        pattern = r"(?:ITEM|Item)\s+([1-9][A-C]?|[1-9])\.?\s*[-–—:]?\s*([A-Za-z\s,\'\(\)&]{3,80})"
        raw_matches = list(re.finditer(pattern, text))

        # Filter out cross-references
        disallowed_prefixes = ["of this form", "of this annual", "of this report", "of the company", "above", "below", "hereof", "to the"]
        matches = []
        for m in raw_matches:
            after_text = m.group(2).strip().lower()
            if any(after_text.startswith(p) for p in disallowed_prefixes):
                continue
            matches.append(m)

        if not matches:
            # Fallback: single full section
            return [{
                "title": "Full Document",
                "item_id": "full",
                "content": text.strip(),
                "char_start": 0,
                "char_end": len(text),
            }]

        # Filter out Table of Contents matches:
        # In a TOC, consecutive items are tightly clustered (typically < 80 characters apart).
        valid_indices: List[int] = []
        for i in range(len(matches)):
            start_pos = matches[i].start()
            if i + 1 < len(matches):
                next_start = matches[i + 1].start()
                if next_start - start_pos < 80:
                    # Likely TOC entry
                    continue
            valid_indices.append(i)

        if not valid_indices:
            # If all were somehow filtered, keep matches with most text distance
            valid_indices = list(range(len(matches)))

        sections: List[Dict[str, Any]] = []
        for idx, match_idx in enumerate(valid_indices):
            curr_match = matches[match_idx]
            item_num = curr_match.group(1).strip()
            item_title_raw = curr_match.group(2).strip()
            # Clean title line
            item_title = re.sub(r"\s+", " ", item_title_raw.split("\n")[0]).strip()
            title = f"Item {item_num} - {item_title}" if item_title else f"Item {item_num}"

            start_char = curr_match.start()
            if idx + 1 < len(valid_indices):
                next_match_idx = valid_indices[idx + 1]
                end_char = matches[next_match_idx].start()
            else:
                end_char = len(text)

            content = text[start_char:end_char].strip()
            # Only keep sections with meaningful text (>= min_section_chars)
            if len(content) >= self.min_section_chars:
                sections.append({
                    "title": title,
                    "item_id": f"Item {item_num}",
                    "content": content,
                    "char_start": start_char,
                    "char_end": end_char,
                })

        # If sectioning produced empty or single tiny section, provide fallback
        if not sections:
            sections = [{
                "title": "Full Document",
                "item_id": "full",
                "content": text.strip(),
                "char_start": 0,
                "char_end": len(text),
            }]

        return sections

    def parse_filing(
        self,
        html_content: str,
        company: str,
        company_name: str,
        filing_type: str = "10-K",
        source_file: str = "",
        filing_period: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Parse raw HTML string into structured JSON-compatible document dictionary."""
        soup = BeautifulSoup(html_content, "lxml")
        self.clean_soup(soup)

        # 1. Extract all structured tables
        tables = self.table_extractor.extract_all_tables(soup)

        # 2. Replace <table> nodes in soup with inline markdown representation
        # so that downstream chunking and retrieval retain tabular facts
        table_nodes = soup.find_all("table")
        for idx, table_node in enumerate(table_nodes):
            table_id = f"table_{idx}"
            matching_tables = [t for t in tables if t["table_id"] == table_id]
            if matching_tables and matching_tables[0]["markdown"]:
                md_repr = f"\n\n[TABLE: {table_id}]\n{matching_tables[0]['markdown']}\n[/TABLE]\n\n"
                table_node.replace_with(md_repr)
            else:
                table_node.decompose()

        # 3. Extract and normalize body text
        raw_text = soup.get_text(separator="\n")
        # Normalize whitespace while preserving markdown table line breaks
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        full_text = "\n".join(lines)

        # 4. Extract or infer fiscal period
        inferred_period = filing_period or self.extract_fiscal_period(full_text[:5000])

        # 5. Extract statutory sections
        sections = self.extract_sections(full_text, filing_type=filing_type)

        doc_id = f"{company}_{filing_type.replace('-', '')}_{inferred_period}"

        result = {
            "doc_id": doc_id,
            "company": company,
            "company_name": company_name,
            "filing_type": filing_type,
            "filing_period": inferred_period,
            "source_file": str(source_file),
            "processed_at": datetime.utcnow().isoformat(),
            "sections": sections,
            "tables": tables,
            "full_text": full_text,
            "text_length": len(full_text),
            "table_count": len(tables),
            "section_count": len(sections),
        }

        logger.info(
            f"Parsed {doc_id}: {result['text_length']} chars, {result['section_count']} sections, {result['table_count']} tables."
        )
        return result
