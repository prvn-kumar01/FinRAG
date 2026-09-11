"""End-to-end Naive RAG Pipeline for FinRAG-Eval Lab.

Connects NaiveChunker, DenseRetriever (ChromaDB), and RAGGenerator into a
cohesive, executable query and indexing pipeline.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DATA_PROCESSED_DIR, DEFAULT_TOP_K, TARGET_COMPANIES
from src import logger
from src.chunking.naive_chunker import NaiveChunker
from src.generation.generator import RAGGenerator
from src.retrieval.base_retriever import SearchResult
from src.retrieval.dense_retriever import DenseRetriever


def load_processed_documents(processed_dir: Path = DATA_PROCESSED_DIR) -> List[Dict[str, Any]]:
    """Load all processed filing JSON documents from disk."""
    documents: List[Dict[str, Any]] = []
    processed_dir = Path(processed_dir)

    for ticker_dir in processed_dir.iterdir():
        if ticker_dir.is_dir():
            for json_path in ticker_dir.glob("*.json"):
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    documents.append(data)
                except Exception as e:
                    logger.error(f"Failed to read {json_path}: {e}")

    logger.info(f"Loaded {len(documents)} processed documents from {processed_dir}.")
    return documents


class NaiveRAGPipeline:
    """End-to-end pipeline implementing the Naive RAG Baseline architecture."""

    def __init__(
        self,
        collection_name: str = "v1_naive",
        top_k: int = DEFAULT_TOP_K,
        prompt_version: str = "v1_baseline",
    ):
        self.top_k = top_k
        self.chunker = NaiveChunker()
        self.retriever = DenseRetriever(collection_name=collection_name)
        self.generator = RAGGenerator(prompt_version=prompt_version)

    def build_index(self, force_rebuild: bool = False) -> None:
        """Load processed filings, split into chunks, and index into ChromaDB."""
        if not force_rebuild and self.retriever.load_index():
            logger.info("Index already exists and is populated. Skipping build (use force_rebuild=True to overwrite).")
            return

        documents = load_processed_documents()
        if not documents:
            raise RuntimeError(
                f"No processed filings found in {DATA_PROCESSED_DIR}. Run Phase 1 preprocessor first."
            )

        logger.info(f"Chunking {len(documents)} documents using NaiveChunker...")
        chunks = self.chunker.chunk_documents(documents)
        logger.info(f"Generated {len(chunks)} total chunks across all documents.")

        self.retriever.build_index(chunks)

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        company_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Retrieve relevant context chunks for a question."""
        k = top_k or self.top_k
        filter_meta = {"company": company_filter.upper()} if company_filter else None
        return self.retriever.retrieve(query=question, top_k=k, filter_metadata=filter_meta)

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        company_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute full end-to-end RAG query: retrieve -> augment -> generate."""
        logger.info(f"Executing Naive RAG query: '{question}' (company_filter={company_filter})")
        search_results = self.retrieve(question, top_k=top_k, company_filter=company_filter)

        gen_result = self.generator.generate(
            question=question,
            retrieved_context=search_results,
        )

        response = {
            "question": question,
            "answer": gen_result["answer"],
            "model": gen_result["model"],
            "prompt_version": gen_result["prompt_version"],
            "retrieved_chunks": [r.to_dict() for r in search_results],
            "context_used": gen_result["context_used"],
            "num_retrieved": len(search_results),
            "company_filter": company_filter,
            "is_mock": gen_result.get("is_mock", False),
        }
        return response


def main():
    """CLI runner for Naive RAG Pipeline."""
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab Naive RAG Baseline Pipeline")
    parser.add_argument("--build-index", action="store_true", help="Build and populate the vector index")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuilding vector index")
    parser.add_argument("--query", type=str, help="Question to query the system with")
    parser.add_argument("--company", type=str, help="Optional company filter (AAPL, MSFT, TSLA)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve")

    args = parser.parse_args()
    pipeline = NaiveRAGPipeline(top_k=args.top_k)

    if args.build_index or args.force_rebuild:
        pipeline.build_index(force_rebuild=args.force_rebuild)

    if args.query:
        # Ensure index exists before querying
        if not pipeline.retriever.load_index():
            logger.info("Index not found. Automatically building index first...")
            pipeline.build_index()

        result = pipeline.query(args.query, top_k=args.top_k, company_filter=args.company)
        print("\n" + "=" * 60)
        print(f"QUESTION: {result['question']}")
        print(f"COMPANY FILTER: {result['company_filter']}")
        print(f"RETRIEVED CHUNKS: {result['num_retrieved']}")
        print("-" * 60)
        print(f"ANSWER:\n{result['answer']}")
        print("-" * 60)
        print("TOP 3 RETRIEVED SOURCES:")
        for r in result["retrieved_chunks"][:3]:
            m = r["metadata"]
            print(f" - [{m.get('company')} {m.get('filing_period')} {m.get('section_title')}] (Score: {r['score']:.4f})")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
