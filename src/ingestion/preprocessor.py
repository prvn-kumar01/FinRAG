"""Ingestion pipeline orchestrator for FinRAG-Eval Lab.

Coordinates:
1. SEC filing retrieval (via EdgarDownloader)
2. Document parsing & section extraction (via SecHtmlParser)
3. Structured table extraction (via TableExtractor)
4. JSON persistence into data/processed/{ticker}/
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    TARGET_COMPANIES,
)
from src import logger
from src.ingestion.edgar_downloader import EdgarDownloader
from src.ingestion.html_parser import SecHtmlParser


class Preprocessor:
    """Orchestrates end-to-end ingestion and preprocessing of SEC filings."""

    def __init__(
        self,
        raw_dir: Path = DATA_RAW_DIR,
        processed_dir: Path = DATA_PROCESSED_DIR,
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.downloader = EdgarDownloader(download_dir=self.raw_dir)
        self.parser = SecHtmlParser()

    def find_local_filings(self, ticker: str, filing_type: str = "10-K") -> List[Path]:
        """Locate already downloaded primary filing files for a company."""
        ticker = ticker.upper()
        filing_dir = self.raw_dir / "sec-edgar-filings" / ticker / filing_type
        if not filing_dir.exists():
            return []

        doc_paths: List[Path] = []
        for accession_dir in sorted(filing_dir.iterdir(), reverse=True):
            if accession_dir.is_dir():
                primary_html = accession_dir / "primary-document.html"
                if primary_html.exists():
                    doc_paths.append(primary_html)
                else:
                    html_candidates = list(accession_dir.glob("*.htm*"))
                    if html_candidates:
                        doc_paths.append(html_candidates[0])
                    else:
                        sub_txt = accession_dir / "full-submission.txt"
                        if sub_txt.exists():
                            doc_paths.append(sub_txt)
        return doc_paths

    def process_filing_file(
        self,
        file_path: Path,
        ticker: str,
        filing_type: str = "10-K",
    ) -> Optional[Dict]:
        """Parse a single raw filing file and save the structured JSON."""
        ticker = ticker.upper()
        company_info = TARGET_COMPANIES.get(
            ticker, {"name": ticker, "cik": ""}
        )
        company_name = company_info["name"]

        try:
            logger.info(f"Processing filing from {file_path} for {ticker}...")
            # Detect whether this is full-submission.txt or direct html
            content = file_path.read_text(encoding="utf-8", errors="ignore")

            # If full-submission.txt, extract the primary HTML <DOCUMENT>
            if file_path.name == "full-submission.txt":
                import re
                doc_match = re.search(r"<DOCUMENT>\s*<TYPE>10-[KQ].*?<TEXT>(.*?)</TEXT>", content, re.DOTALL | re.IGNORECASE)
                if doc_match:
                    content = doc_match.group(1)

            parsed = self.parser.parse_filing(
                html_content=content,
                company=ticker,
                company_name=company_name,
                filing_type=filing_type,
                source_file=str(file_path),
            )

            # Save processed document as JSON
            company_out_dir = self.processed_dir / ticker
            company_out_dir.mkdir(parents=True, exist_ok=True)
            out_file = company_out_dir / f"{parsed['doc_id']}.json"

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved processed filing to {out_file}")
            return parsed

        except Exception as e:
            logger.error(f"Failed to process {file_path} for {ticker}: {e}")
            return None

    def run_pipeline(
        self,
        tickers: Optional[List[str]] = None,
        filing_types: Optional[List[str]] = None,
        limit: int = 1,
        download_new: bool = True,
    ) -> Dict[str, List[Dict]]:
        """Run the full ingestion pipeline across specified companies."""
        tickers = tickers or list(TARGET_COMPANIES.keys())
        filing_types = filing_types or ["10-K"]
        processed_results: Dict[str, List[Dict]] = {t: [] for t in tickers}

        for ticker in tickers:
            logger.info(f"=== Starting Ingestion Pipeline for {ticker} ===")
            filing_files: List[Path] = []

            if download_new:
                downloaded = self.downloader.download_filings_for_ticker(
                    ticker=ticker,
                    filing_types=filing_types,
                    limit=limit,
                )
                filing_files.extend(downloaded)

            # Check local files if none were downloaded or download_new is False
            if not filing_files:
                for ft in filing_types:
                    local_files = self.find_local_filings(ticker=ticker, filing_type=ft)
                    filing_files.extend(local_files[:limit])

            # Deduplicate paths
            unique_files = list(dict.fromkeys(filing_files))

            for fpath in unique_files:
                # Infer filing type from path
                ftype = "10-Q" if "10-Q" in str(fpath) else "10-K"
                res = self.process_filing_file(file_path=fpath, ticker=ticker, filing_type=ftype)
                if res:
                    processed_results[ticker].append(res)

        logger.info(
            f"Ingestion pipeline complete. Processed documents per ticker: "
            f"{ {t: len(docs) for t, docs in processed_results.items()} }"
        )
        return processed_results


def main():
    """CLI entry point for running the ingestion pipeline."""
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab Data Ingestion Pipeline")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL", "MSFT", "TSLA"],
        help="Company tickers to download and process (default: AAPL MSFT TSLA)",
    )
    parser.add_argument(
        "--filing-types",
        nargs="+",
        default=["10-K"],
        help="Filing types to download (default: 10-K)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of filings per company to download/process (default: 1)",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Only process existing local raw files without downloading",
    )

    args = parser.parse_args()
    preprocessor = Preprocessor()
    preprocessor.run_pipeline(
        tickers=args.tickers,
        filing_types=args.filing_types,
        limit=args.limit,
        download_new=not args.local_only,
    )


if __name__ == "__main__":
    main()
