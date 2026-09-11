"""Integration tests for FinRAG-Eval Lab Phase 0 & Phase 1 ingestion pipeline."""
import json
from pathlib import Path
from bs4 import BeautifulSoup
import pytest

from config.settings import (
    DATA_GOLDEN_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    TARGET_COMPANIES,
)
from evals.datasets.dataset_validator import validate_dataset_file
from src.ingestion.edgar_downloader import EdgarDownloader
from src.ingestion.html_parser import SecHtmlParser
from src.ingestion.table_extractor import TableExtractor, clean_cell_text, merge_isolated_currency_cells


class TestIngestionPipeline:
    """Test suite covering ingestion, parsing, table extraction, and validation."""

    def test_environment_and_directories(self):
        """Verify all essential directories exist."""
        assert DATA_RAW_DIR.exists(), "Raw data directory missing"
        assert DATA_PROCESSED_DIR.exists(), "Processed data directory missing"
        assert DATA_GOLDEN_DIR.exists(), "Golden dataset directory missing"
        assert "AAPL" in TARGET_COMPANIES
        assert "MSFT" in TARGET_COMPANIES
        assert "TSLA" in TARGET_COMPANIES

    def test_table_extractor_isolated_currency_merging(self):
        """Verify TableExtractor merges isolated currency symbols into numbers."""
        cells = ["Cash & Equivalents", "$", "35,934", "$", "29,943"]
        merged = merge_isolated_currency_cells(cells)
        assert merged == ["Cash & Equivalents", "$35,934", "$29,943"]

    def test_table_extractor_markdown_generation(self):
        """Verify table to markdown conversion."""
        html_sample = """
        <table>
            <tr><th>Metric</th><th>FY2024</th><th>FY2023</th></tr>
            <tr><td>Total Revenue</td><td>$391,035</td><td>$383,285</td></tr>
            <tr><td>Gross Margin</td><td>46.2%</td><td>44.1%</td></tr>
        </table>
        """
        soup = BeautifulSoup(html_sample, "html.parser")
        extractor = TableExtractor()
        parsed = extractor.extract_table(soup.find("table"))
        assert parsed is not None
        assert parsed["row_count"] == 2
        assert parsed["col_count"] == 3
        assert "| Total Revenue | $391,035 | $383,285 |" in parsed["markdown"]

    def test_html_parser_section_extraction(self):
        """Verify parser can identify Item 1 and Item 7 sections."""
        html_sample = """
        <html>
            <body>
                <h1>FORM 10-K</h1>
                <h2>Item 1. Business</h2>
                <p>The company designs, manufactures, and markets smartphones and computers worldwide.</p>
                <h2>Item 1A. Risk Factors</h2>
                <p>Global economic conditions, supply chain bottlenecks, and currency fluctuations pose risks.</p>
                <h2>Item 7. Management's Discussion and Analysis</h2>
                <p>Revenue increased due to strong performance in high margin services and devices.</p>
            </body>
        </html>
        """
        parser = SecHtmlParser()
        result = parser.parse_filing(
            html_content=html_sample,
            company="TEST",
            company_name="Test Corp",
            filing_type="10-K",
        )
        assert result["doc_id"].startswith("TEST_10K")
        assert len(result["sections"]) >= 2
        item_titles = [s["title"] for s in result["sections"]]
        assert any("Item 1" in t for t in item_titles)
        assert any("Item 1A" in t for t in item_titles)

    def test_processed_filings_exist_and_conform(self):
        """Verify that processed JSON files exist for target companies and have required fields."""
        for ticker in ["AAPL", "MSFT", "TSLA"]:
            ticker_dir = DATA_PROCESSED_DIR / ticker
            assert ticker_dir.exists(), f"Processed dir for {ticker} does not exist"
            json_files = list(ticker_dir.glob("*.json"))
            assert len(json_files) >= 1, f"No processed JSON filings for {ticker}"

            with open(json_files[0], "r", encoding="utf-8") as f:
                doc = json.load(f)

            required_keys = [
                "doc_id",
                "company",
                "company_name",
                "filing_type",
                "filing_period",
                "sections",
                "tables",
                "full_text",
                "text_length",
            ]
            for key in required_keys:
                assert key in doc, f"Missing required key '{key}' in {json_files[0].name}"

            assert doc["company"] == ticker
            assert len(doc["sections"]) > 0
            assert doc["text_length"] > 10000

    def test_v1_baseline_golden_dataset(self):
        """Verify v1 baseline golden dataset exists, validates against schema, and has >= 20 pairs."""
        golden_file = DATA_GOLDEN_DIR / "v1_baseline_golden.json"
        assert golden_file.exists(), "v1_baseline_golden.json does not exist"
        is_valid = validate_dataset_file(golden_file)
        assert is_valid, "v1_baseline_golden.json failed schema validation"

        with open(golden_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        qa_pairs = data["qa_pairs"]
        assert len(qa_pairs) >= 20, f"Expected at least 20 QA pairs, found {len(qa_pairs)}"

        # Check coverage of all three companies
        companies = {p["company"] for p in qa_pairs}
        assert "AAPL" in companies
        assert "MSFT" in companies
        assert "TSLA" in companies
