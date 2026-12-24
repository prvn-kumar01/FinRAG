"""Idempotent index bootstrap script for container startup and CI/CD builds.

Checks whether the target hybrid vectorstore (default: v3_table_fixed) is already
populated on disk; if missing or empty, builds it cleanly from data/processed/.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_PROCESSED_DIR
from src import logger
from src.pipeline.hybrid_pipeline import HybridRAGPipeline


def bootstrap_index(collection_name: str = "v3_table_fixed", force_rebuild: bool = False) -> bool:
    """Ensure the requested hybrid vectorstore exists and is ready to serve."""
    pipeline = HybridRAGPipeline(collection_name=collection_name)

    if not force_rebuild and pipeline.retriever.load_index():
        logger.info(f"Bootstrap skipped: index '{collection_name}' is already populated.")
        return True

    if not DATA_PROCESSED_DIR.exists() or not any(DATA_PROCESSED_DIR.rglob("*.json")):
        logger.error(f"No processed filings found under {DATA_PROCESSED_DIR}.")
        return False

    logger.info(f"Bootstrapping hybrid index '{collection_name}' from {DATA_PROCESSED_DIR}...")
    pipeline.build_index(force_rebuild=force_rebuild)
    ok = pipeline.retriever.load_index()
    if ok:
        logger.info(f"Bootstrap complete: '{collection_name}' is ready.")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap FinRAG hybrid vectorstore if missing.")
    parser.add_argument("--collection", type=str, default="v3_table_fixed", help="Collection name to build/check.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if already populated.")
    args = parser.parse_args()

    if not bootstrap_index(collection_name=args.collection, force_rebuild=args.force):
        sys.exit(1)


if __name__ == "__main__":
    main()
