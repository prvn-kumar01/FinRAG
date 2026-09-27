"""End-to-end Hybrid RAG Pipeline for FinRAG-Eval Lab (Phase 3).

Connects TableAwareChunker, HybridRetriever (Dense+BM25+RRF), and RAGGenerator
into a cohesive pipeline — the Phase 3 upgrade over NaiveRAGPipeline.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DATA_PROCESSED_DIR, DEFAULT_TOP_K, TARGET_COMPANIES
from src import logger
from src.chunking.table_aware_chunker import TableAwareChunker
from src.generation.generator import RAGGenerator
from src.pipeline.naive_pipeline import load_processed_documents
from src.retrieval.base_retriever import SearchResult
from src.retrieval.hybrid_retriever import HybridRetriever


class HybridRAGPipeline:
    """End-to-end pipeline implementing Phase 3 Advanced RAG architecture.

    Upgrades over NaiveRAGPipeline:
    - TableAwareChunker: preserves financial tables, semantic topic splitting
    - HybridRetriever: Dense + BM25 combined with Reciprocal Rank Fusion
    """

    def __init__(
        self,
        collection_name: str = "v2_hybrid",
        top_k: int = DEFAULT_TOP_K,
        prompt_version: str = "v1_baseline",
    ):
        self.top_k = top_k
        self.chunker = TableAwareChunker()
        self.retriever = HybridRetriever(collection_name=collection_name)
        self.generator = RAGGenerator(prompt_version=prompt_version)

    def build_index(self, force_rebuild: bool = False) -> None:
        """Load processed filings, split with table-aware chunking, and build hybrid index."""
        if not force_rebuild and self.retriever.load_index():
            logger.info(
                "Hybrid index already exists and is populated. "
                "Skipping build (use force_rebuild=True to overwrite)."
            )
            return

        documents = load_processed_documents()
        if not documents:
            raise RuntimeError(
                f"No processed filings found in {DATA_PROCESSED_DIR}. "
                "Run Phase 1 preprocessor first."
            )

        logger.info(f"Chunking {len(documents)} documents using TableAwareChunker...")
        chunks = self.chunker.chunk_documents(documents)

        table_chunks = sum(1 for c in chunks if c.metadata.get("has_table"))
        text_chunks = len(chunks) - table_chunks
        logger.info(
            f"Generated {len(chunks)} total chunks "
            f"({table_chunks} table, {text_chunks} text) across all documents."
        )

        self.retriever.build_index(chunks)

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        company_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Retrieve relevant context chunks using hybrid search."""
        k = top_k or self.top_k
        filter_meta = {"company": company_filter.upper()} if company_filter else None
        return self.retriever.retrieve(query=question, top_k=k, filter_metadata=filter_meta)

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        company_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute full end-to-end RAG query: hybrid retrieve → augment → generate."""
        logger.info(
            f"Executing Hybrid RAG query: '{question}' (company_filter={company_filter})"
        )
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
            "pipeline": "hybrid_v2",
        }
        return response


def main():
    """CLI runner for Hybrid RAG Pipeline."""
    parser = argparse.ArgumentParser(
        description="FinRAG-Eval Lab Phase 3 Hybrid RAG Pipeline"
    )
    parser.add_argument(
        "--build-index", action="store_true", help="Build and populate the hybrid index"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding hybrid vector + BM25 index",
    )
    parser.add_argument("--query", type=str, help="Question to query the system with")
    parser.add_argument(
        "--company",
        type=str,
        help="Optional company filter (AAPL, MSFT, TSLA)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of chunks to retrieve",
    )

    args = parser.parse_args()
    pipeline = HybridRAGPipeline(top_k=args.top_k)

    if args.build_index or args.force_rebuild:
        pipeline.build_index(force_rebuild=args.force_rebuild)

    if args.query:
        # Ensure index exists before querying
        if not pipeline.retriever.load_index():
            logger.info("Hybrid index not found. Automatically building index first...")
            pipeline.build_index()

        result = pipeline.query(
            args.query, top_k=args.top_k, company_filter=args.company
        )
        print("\n" + "=" * 65)
        print(f"  HYBRID RAG PIPELINE (Phase 3)")
        print("=" * 65)
        print(f"QUESTION: {result['question']}")
        print(f"COMPANY FILTER: {result['company_filter']}")
        print(f"RETRIEVED CHUNKS: {result['num_retrieved']}")
        print("-" * 65)
        print(f"ANSWER:\n{result['answer']}")
        print("-" * 65)
        print("TOP 5 RETRIEVED SOURCES:")
        for r in result["retrieved_chunks"][:5]:
            m = r["metadata"]
            chunk_type = m.get("chunk_type", "text")
            print(
                f"  - [{m.get('company')} {m.get('filing_period')} "
                f"{m.get('section_title')}] "
                f"(Score: {r['score']:.4f}, Type: {chunk_type})"
            )
        print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
