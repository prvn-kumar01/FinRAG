"""SEC EDGAR Downloader module for FinRAG-Eval Lab.

Downloads SEC 10-K and 10-Q filings with strict SEC compliance (User-Agent header,
polite request rate, accession tracking).
"""
import time
from pathlib import Path
from typing import Dict, List, Optional
from sec_edgar_downloader import Downloader

from config.settings import (
    DATA_RAW_DIR,
    SEC_EDGAR_COMPANY_NAME,
    SEC_EDGAR_EMAIL,
    TARGET_COMPANIES,
)
from src import logger


class EdgarDownloader:
    """Manages downloading SEC filings using sec-edgar-downloader."""

    def __init__(
        self,
        company_name: str = SEC_EDGAR_COMPANY_NAME,
        email_address: str = SEC_EDGAR_EMAIL,
        download_dir: Path = DATA_RAW_DIR,
    ):
        self.company_name = company_name
        self.email_address = email_address
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.downloader = Downloader(
            company_name=self.company_name,
            email_address=self.email_address,
            download_folder=self.download_dir,
        )
        logger.info(
            f"Initialized EdgarDownloader (User-Agent: {self.company_name} <{self.email_address}>)"
        )

    def download_filings_for_ticker(
        self,
        ticker: str,
        filing_types: Optional[List[str]] = None,
        limit: int = 1,
        download_details: bool = True,
    ) -> List[Path]:
        """Download filings for a single ticker and return paths to primary HTML documents."""
        filing_types = filing_types or ["10-K"]
        ticker = ticker.upper()
        downloaded_docs: List[Path] = []

        for filing_type in filing_types:
            logger.info(f"Downloading up to {limit} {filing_type} filings for {ticker}...")
            try:
                count = self.downloader.get(
                    form=filing_type,
                    ticker_or_cik=ticker,
                    limit=limit,
                    download_details=download_details,
                )
                logger.info(f"Successfully retrieved {count} {filing_type} filings for {ticker}.")

                # Locate downloaded primary documents or submission files
                filings_dir = self.download_dir / "sec-edgar-filings" / ticker / filing_type
                if filings_dir.exists():
                    for accession_dir in filings_dir.iterdir():
                        if accession_dir.is_dir():
                            primary_html = accession_dir / "primary-document.html"
                            if primary_html.exists():
                                downloaded_docs.append(primary_html)
                            else:
                                # Look for any html or txt
                                html_files = list(accession_dir.glob("*.htm*"))
                                if html_files:
                                    downloaded_docs.append(html_files[0])
                                else:
                                    sub_txt = accession_dir / "full-submission.txt"
                                    if sub_txt.exists():
                                        downloaded_docs.append(sub_txt)

            except Exception as e:
                logger.error(f"Error downloading {filing_type} for {ticker}: {e}")

            # Polite delay to respect SEC guidance (max 10 req/sec)
            time.sleep(0.5)

        return downloaded_docs

    def download_all_target_filings(
        self,
        tickers: Optional[List[str]] = None,
        filing_types: Optional[List[str]] = None,
        limit: int = 1,
    ) -> Dict[str, List[Path]]:
        """Download filings for all target companies."""
        tickers = tickers or list(TARGET_COMPANIES.keys())
        results: Dict[str, List[Path]] = {}

        for ticker in tickers:
            results[ticker] = self.download_filings_for_ticker(
                ticker=ticker,
                filing_types=filing_types,
                limit=limit,
                download_details=True,
            )

        return results


def download_filings(
    tickers: Optional[List[str]] = None,
    filing_types: Optional[List[str]] = None,
    limit: int = 1,
) -> Dict[str, List[Path]]:
    """Convenience helper function to download filings."""
    downloader = EdgarDownloader()
    return downloader.download_all_target_filings(tickers=tickers, filing_types=filing_types, limit=limit)


if __name__ == "__main__":
    # Test execution on AAPL
    downloader = EdgarDownloader()
    files = downloader.download_filings_for_ticker("AAPL", limit=1)
    print(f"Downloaded files: {files}")
