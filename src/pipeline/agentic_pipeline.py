"""Phase 5 Pipeline: Agentic RAG (CRAG / Self-RAG / Multi-Hop).

Routes incoming financial queries cleanly:
- Cross-company / multi-aspect queries -> MultiHopAgent (decompose -> per-hop filtered retrieval -> synthesize)
- Single-company / single-hop queries  -> CRAGWorkflow (LangGraph: retrieve -> grade -> rewrite/web -> generate -> Self-RAG reflect)

Exposes execution traces, grading verdicts, retry counts, web-fallback usage,
and per-stage latency profiling for evaluation and production debugging.
"""
import argparse
import time
from typing import Any, Dict, List, Optional

from config.settings import (
    AGENT_MAX_RETRIES,
    AGENT_TOP_K_PER_HOP,
    ENABLE_WEB_SEARCH_FALLBACK,
    RERANK_TOP_K,
    RETRIEVAL_POOL_SIZE,
)
from src import logger
from src.agents.crag import CRAGWorkflow
from src.agents.multi_hop import MultiHopAgent, is_multi_hop_query
from src.generation.generator import RAGGenerator
from src.retrieval.base_retriever import SearchResult
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


class AgenticRAGPipeline:
    """Unified Phase 5 orchestrator combining Multi-Hop routing with CRAG/Self-RAG."""

    def __init__(
        self,
        collection_name: str = "v2_hybrid",
        pool_size: int = RETRIEVAL_POOL_SIZE,
        top_k: int = RERANK_TOP_K,
        top_k_per_hop: int = AGENT_TOP_K_PER_HOP,
        use_reranker: bool = True,
        enable_self_rag: bool = True,
        enable_multi_hop: bool = True,
        enable_web_search: bool = ENABLE_WEB_SEARCH_FALLBACK,
        max_retries: int = AGENT_MAX_RETRIES,
        prompt_version: str = "v3_agentic",
        use_llm_graders: bool = True,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        generator: Optional[RAGGenerator] = None,
        api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.pool_size = pool_size
        self.top_k = top_k
        self.top_k_per_hop = top_k_per_hop
        self.use_reranker = use_reranker
        self.enable_self_rag = enable_self_rag
        self.enable_multi_hop = enable_multi_hop
        self.enable_web_search = enable_web_search
        self.max_retries = max(0, min(int(max_retries), 3))
        self.prompt_version = prompt_version
        self.use_llm_graders = use_llm_graders

        self.retriever = retriever or HybridRetriever(collection_name=collection_name)
        self.reranker = reranker if reranker is not None else (CrossEncoderReranker() if use_reranker else None)
        self.generator = generator or RAGGenerator(prompt_version=prompt_version, api_key=api_key)

        self.crag = CRAGWorkflow(
            retriever=self.retriever,
            reranker=self.reranker,
            generator=self.generator,
            enable_self_rag=enable_self_rag,
            enable_web_search=enable_web_search,
            pool_size=pool_size,
            top_k=top_k,
            use_reranker=use_reranker,
            max_retries=self.max_retries,
            use_llm_graders=use_llm_graders,
            api_key=api_key,
            tavily_api_key=tavily_api_key,
        )

        self.multi_hop = MultiHopAgent(
            retriever=self.retriever,
            reranker=self.reranker,
            generator=self.generator,
            pool_size=pool_size,
            top_k_per_hop=top_k_per_hop,
            use_reranker=use_reranker,
            use_llm_decomposer=use_llm_graders,
            api_key=api_key,
        )

    def retrieve(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> tuple[List[SearchResult], Dict[str, Any]]:
        """Retrieve documents via Multi-Hop routing (if applicable) or CRAG retrieve+grade.

        Returns:
            Tuple of (List[SearchResult], trace_metadata)
        """
        t0 = time.perf_counter()
        k = top_k or self.top_k

        if self.enable_multi_hop and is_multi_hop_query(question):
            hop_out = self.multi_hop.retrieve_multi_hop(
                question=question,
                company_filter=company_filter,
                top_k_per_hop=self.top_k_per_hop,
                max_total_docs=max(k, self.top_k_per_hop * 3),
            )
            results = [
                SearchResult(
                    chunk_id=d.get("chunk_id", ""),
                    text=d.get("text", ""),
                    score=float(d.get("score", 0.0)),
                    metadata=d.get("metadata", {}),
                    rank=idx,
                )
                for idx, d in enumerate(hop_out["documents"], 1)
            ]
            elapsed = (time.perf_counter() - t0) * 1000
            return results, {
                "route": "multi_hop",
                "sub_questions": hop_out["sub_questions"],
                "steps": hop_out["steps"],
                "is_mock": hop_out["is_mock"],
                "total_retrieval_ms": round(elapsed, 2),
            }

        # Single-hop CRAG retrieval + grading (without generation)
        raw_docs = self.crag.nodes.retrieve(
            {
                "question": question,
                "active_query": question,
                "company_filter": company_filter.upper() if company_filter else None,
                "steps": [],
            }
        )["documents"]
        grade_out = self.crag.nodes.grade_documents(
            {
                "question": question,
                "documents": raw_docs,
                "steps": [],
                "is_mock": False,
            }
        )
        final_dicts = grade_out["graded_documents"] or raw_docs
        steps = [f"retrieve(docs={len(raw_docs)})"] + grade_out["steps"]
        results = [
            SearchResult(
                chunk_id=d.get("chunk_id", ""),
                text=d.get("text", ""),
                score=float(d.get("score", 0.0)),
                metadata=d.get("metadata", {}),
                rank=idx,
            )
            for idx, d in enumerate(final_dicts[:k], 1)
        ]
        elapsed = (time.perf_counter() - t0) * 1000
        return results, {
            "route": "crag_single_hop",
            "retrieval_grade": grade_out["retrieval_grade"],
            "doc_grades": grade_out["doc_grades"],
            "steps": steps,
            "is_mock": grade_out["is_mock"],
            "total_retrieval_ms": round(elapsed, 2),
        }

    def query(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute the full Phase 5 Agentic RAG pipeline end-to-end."""
        t0 = time.perf_counter()
        use_multi_hop = self.enable_multi_hop and is_multi_hop_query(question)

        if use_multi_hop:
            logger.info(f"Agentic routing: MULTI-HOP for query='{question[:70]}'")
            out = self.multi_hop.run(
                question=question,
                company_filter=company_filter,
                top_k_per_hop=self.top_k_per_hop,
                max_total_docs=max(top_k or self.top_k, self.top_k_per_hop * 2),
            )
            total_ms = (time.perf_counter() - t0) * 1000
            return {
                "question": question,
                "answer": out["answer"],
                "route": "multi_hop",
                "model": out["model"],
                "prompt_version": out["prompt_version"],
                "retrieved_chunks": out["documents"],
                "num_retrieved": len(out["documents"]),
                "company_filter": company_filter,
                "sub_questions": out["sub_questions"],
                "sub_results": out["sub_results"],
                "retrieval_grade": out["retrieval_grade"],
                "hallucination_grade": out["hallucination_grade"],
                "answer_grade": out["answer_grade"],
                "retry_count": out["retry_count"],
                "search_used": out["search_used"],
                "steps": out["steps"],
                "is_mock": out["is_mock"],
                "pipeline": "phase5_agentic",
                "latencies_ms": {
                    **out["latencies_ms"],
                    "total_pipeline_ms": round(total_ms, 2),
                },
            }

        logger.info(f"Agentic routing: CRAG/Self-RAG for query='{question[:70]}'")
        state = self.crag.run(
            question=question,
            company_filter=company_filter,
            max_retries=self.max_retries,
        )
        total_ms = (time.perf_counter() - t0) * 1000
        final_docs = state.get("graded_documents") or state.get("documents", [])

        return {
            "question": question,
            "answer": state.get("generation", ""),
            "route": "crag_self_rag" if self.enable_self_rag else "crag",
            "model": self.generator.model if not state.get("is_mock") else "hybrid/offline-fallback",
            "prompt_version": self.prompt_version,
            "retrieved_chunks": final_docs,
            "num_retrieved": len(final_docs),
            "company_filter": company_filter,
            "sub_questions": [],
            "sub_results": [],
            "query_rewrites": state.get("query_rewrites", []),
            "retrieval_grade": state.get("retrieval_grade", ""),
            "doc_grades": state.get("doc_grades", []),
            "hallucination_grade": state.get("hallucination_grade", ""),
            "answer_grade": state.get("answer_grade", ""),
            "retry_count": int(state.get("retry_count", 0)),
            "search_used": bool(state.get("search_used", False)),
            "steps": state.get("steps", []),
            "is_mock": bool(state.get("is_mock", False)),
            "pipeline": "phase5_agentic",
            "latencies_ms": {
                "total_pipeline_ms": round(total_ms, 2),
            },
        }


def main():
    """CLI runner for Phase 5 Agentic RAG Pipeline."""
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab Phase 5 Agentic RAG Pipeline")
    parser.add_argument("--query", type=str, required=True, help="Financial question to answer")
    parser.add_argument("--company", type=str, help="Optional company filter (AAPL, MSFT, TSLA)")
    parser.add_argument("--no-self-rag", action="store_true", help="Disable Self-RAG reflection")
    parser.add_argument("--no-multi-hop", action="store_true", help="Disable multi-hop decomposition")
    parser.add_argument("--no-web-search", action="store_true", help="Disable Tavily web fallback")
    parser.add_argument("--no-rerank", action="store_true", help="Disable Cross-Encoder reranking")
    parser.add_argument("--max-retries", type=int, default=AGENT_MAX_RETRIES, help="Max retry cap (<=3)")
    args = parser.parse_args()

    pipeline = AgenticRAGPipeline(
        use_reranker=not args.no_rerank,
        enable_self_rag=not args.no_self_rag,
        enable_multi_hop=not args.no_multi_hop,
        enable_web_search=not args.no_web_search,
        max_retries=args.max_retries,
    )

    if not pipeline.retriever.load_index():
        print("Error: v2_hybrid index not found. Run hybrid_pipeline.py --build-index first.")
        return

    result = pipeline.query(args.query, company_filter=args.company)

    print("\n" + "=" * 75)
    print("  PHASE 5 AGENTIC RAG (CRAG / SELF-RAG / MULTI-HOP)")
    print("=" * 75)
    print(f"QUESTION:        {result['question']}")
    print(f"ROUTE:           {result['route']}")
    print(f"RETRIEVAL GRADE: {result['retrieval_grade']}")
    print(f"HALLUCINATION:   {result['hallucination_grade'] or 'n/a'}")
    print(f"ANSWER GRADE:    {result['answer_grade'] or 'n/a'}")
    print(f"RETRIES USED:    {result['retry_count']} | WEB SEARCH: {result['search_used']}")
    print(f"LATENCY (ms):    {result['latencies_ms']}")
    print("-" * 75)
    print(f"EXECUTION TRACE:")
    for step in result["steps"]:
        print(f"  -> {step}")
    print("-" * 75)
    print(f"ANSWER:\n{result['answer']}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
