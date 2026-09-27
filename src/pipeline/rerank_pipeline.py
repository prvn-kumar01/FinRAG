"""Phase 4 Pipeline: Query Enhancement & Cross-Encoder Reranking.

Combines HyDE, Multi-Query Expansion, Hybrid Retrieval (Dense+BM25+RRF),
and Cross-Encoder Reranking into a high-precision pipeline with modular ablation support.
"""
import argparse
import time
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    DEFAULT_TOP_K,
    RERANK_TOP_K,
    RETRIEVAL_POOL_SIZE,
    RRF_K,
)
from src import logger
from src.generation.generator import RAGGenerator
from src.query.hyde import HyDEQueryTransformer
from src.query.multi_query import MultiQueryRewriter
from src.retrieval.base_retriever import SearchResult
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


class RerankPipeline:
    """Orchestrates Phase 4 Advanced RAG with ablation toggles.

    Pipeline stages:
    1. Query Transformation (HyDE / Multi-Query)
    2. Over-Retrieval candidate pooling via Hybrid Search (Dense + BM25 + RRF)
    3. Cross-Encoder re-ranking over candidate pairs
    4. Enhanced generation with structured citations
    """

    def __init__(
        self,
        collection_name: str = "v2_hybrid",
        pool_size: int = RETRIEVAL_POOL_SIZE,
        top_k: int = RERANK_TOP_K,
        use_hyde: bool = False,
        use_multi_query: bool = False,
        use_reranker: bool = True,
        prompt_version: str = "v2_enhanced",
    ):
        self.collection_name = collection_name
        self.pool_size = pool_size
        self.top_k = top_k
        self.use_hyde = use_hyde
        self.use_multi_query = use_multi_query
        self.use_reranker = use_reranker
        self.prompt_version = prompt_version

        # Core components
        self.retriever = HybridRetriever(collection_name=collection_name)
        self.reranker = CrossEncoderReranker()
        self.hyde = HyDEQueryTransformer()
        self.multi_query = MultiQueryRewriter()
        self.generator = RAGGenerator(prompt_version=prompt_version)

    def retrieve(
        self,
        question: str,
        pool_size: Optional[int] = None,
        top_k: Optional[int] = None,
        company_filter: Optional[str] = None,
    ) -> Tuple[List[SearchResult], Dict[str, float]]:
        """Retrieve and rerank candidates, returning results and latency breakdown.

        Args:
            question: The user query.
            pool_size: Candidate over-retrieval pool size.
            top_k: Final number of reranked candidates to return.
            company_filter: Optional company ticker filter (e.g., AAPL).

        Returns:
            Tuple of (final_results, latencies_in_ms)
        """
        k_pool = pool_size or self.pool_size
        k_final = top_k or self.top_k
        filter_meta = {"company": company_filter.upper()} if company_filter else None

        latencies: Dict[str, float] = {}

        # Stage 1: Query Enhancement
        t0 = time.perf_counter()
        search_query = question

        if self.use_hyde and not self.use_multi_query:
            search_query = self.hyde.transform(question)
            latencies["hyde_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 2: Candidate Retrieval Pooling
        t1 = time.perf_counter()
        if self.use_multi_query:
            # Multi-query rewrites and retrieves for all variants
            candidates = self.multi_query.retrieve_and_fuse(
                retriever=self.retriever,
                question=question,
                top_k=k_pool,
                filter_metadata=filter_meta,
            )
            latencies["multi_query_retrieval_ms"] = (time.perf_counter() - t1) * 1000
        else:
            candidates = self.retriever.retrieve(
                query=search_query,
                top_k=k_pool,
                filter_metadata=filter_meta,
            )
            latencies["retrieval_ms"] = (time.perf_counter() - t1) * 1000

        # Stage 3: Cross-Encoder Reranking
        t2 = time.perf_counter()
        if self.use_reranker and candidates:
            final_results = self.reranker.rerank(
                query=question,
                candidates=candidates,
                top_k=k_final,
            )
            latencies["rerank_ms"] = (time.perf_counter() - t2) * 1000
        else:
            final_results = candidates[:k_final]
            latencies["rerank_ms"] = 0.0

        latencies["total_retrieval_ms"] = (time.perf_counter() - t0) * 1000
        return final_results, latencies

    def query(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute full end-to-end RAG pipeline with generation."""
        k = top_k or self.top_k
        results, latencies = self.retrieve(
            question=question,
            top_k=k,
            company_filter=company_filter,
        )

        t_gen = time.perf_counter()
        gen_result = self.generator.generate(
            question=question,
            retrieved_context=results,
        )
        latencies["generation_ms"] = (time.perf_counter() - t_gen) * 1000
        latencies["total_pipeline_ms"] = latencies["total_retrieval_ms"] + latencies["generation_ms"]

        return {
            "question": question,
            "answer": gen_result["answer"],
            "model": gen_result["model"],
            "prompt_version": gen_result["prompt_version"],
            "retrieved_chunks": [r.to_dict() for r in results],
            "context_used": gen_result["context_used"],
            "num_retrieved": len(results),
            "company_filter": company_filter,
            "is_mock": gen_result.get("is_mock", False),
            "pipeline": "phase4_rerank",
            "latencies_ms": latencies,
            "config": {
                "use_hyde": self.use_hyde,
                "use_multi_query": self.use_multi_query,
                "use_reranker": self.use_reranker,
                "pool_size": self.pool_size,
                "top_k": k,
            },
        }


def main():
    """CLI runner for Phase 4 Rerank Pipeline."""
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab Phase 4 Rerank Pipeline")
    parser.add_argument("--query", type=str, required=True, help="Question to ask")
    parser.add_argument("--company", type=str, help="Optional company filter (AAPL, MSFT, TSLA)")
    parser.add_argument("--top-k", type=int, default=RERANK_TOP_K, help="Final top-k chunks")
    parser.add_argument("--pool-size", type=int, default=RETRIEVAL_POOL_SIZE, help="Candidate pool size")
    parser.add_argument("--use-hyde", action="store_true", help="Enable HyDE query transformation")
    parser.add_argument("--use-multi-query", action="store_true", help="Enable Multi-Query rewriting")
    parser.add_argument("--no-rerank", action="store_true", help="Disable Cross-Encoder reranking")

    args = parser.parse_args()

    pipeline = RerankPipeline(
        pool_size=args.pool_size,
        top_k=args.top_k,
        use_hyde=args.use_hyde,
        use_multi_query=args.use_multi_query,
        use_reranker=not args.no_rerank,
    )

    # Ensure index exists
    if not pipeline.retriever.load_index():
        print("Error: v2_hybrid index not found. Run hybrid_pipeline.py --build-index first.")
        return

    result = pipeline.query(args.query, company_filter=args.company, top_k=args.top_k)

    print("\n" + "=" * 70)
    print("  PHASE 4 ADVANCED RAG (RERANKING & QUERY ENHANCEMENT)")
    print("=" * 70)
    print(f"QUESTION: {result['question']}")
    print(f"COMPANY FILTER: {result['company_filter']}")
    print(f"CONFIG: {result['config']}")
    print(f"LATENCY BREAKDOWN: {result['latencies_ms']}")
    print("-" * 70)
    print(f"ANSWER:\n{result['answer']}")
    print("-" * 70)
    print("TOP RERANKED SOURCES:")
    for r in result["retrieved_chunks"]:
        m = r["metadata"]
        print(
            f"  [Rank {r['rank']}] [{m.get('company')} {m.get('filing_period')} "
            f"{m.get('section_title')}] Rerank Score: {r['score']:.4f} (Original: {m.get('original_score', 0):.4f})"
        )
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
