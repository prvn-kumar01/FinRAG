"""Unified, configurable end-to-end RAGPipeline (Phase 7 — MVP-2 Checkpoint).

Wires every layer implemented across Phases 2–6 behind PipelineConfig:
1. Input SafetyGuard (PII redaction -> scope/injection block -> cross-tenant probe block)
2. Routing:
   - Cross-company multi-hop queries -> MultiHopAgent (table-aware company-scoped hops)
   - Single-hop queries -> Dense / BM25 / Hybrid (+ optional single-hop dual-stream
     table routing, HyDE / Multi-Query, Cross-Encoder reranking, CRAG & Self-RAG)
3. Generation (versioned YAML prompt v1/v2/v3 via Groq with offline fallback)
4. Output SafetyGuard (tenant isolation audit -> PII redaction -> toxicity screen)
5. Structured response with per-stage latency, token/cost estimates, and execution trace.
"""
import argparse
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from config.settings import RRF_K
from evals.metrics.pipeline_metrics import estimate_cost_usd, estimate_tokens
from src import logger
from src.agents.crag import CRAGWorkflow
from src.agents.multi_hop import MultiHopAgent, is_multi_hop_query, is_tabular_metric_query
from src.generation.generator import RAGGenerator
from src.pipeline.pipeline_config import PipelineConfig
from src.query.hyde import HyDEQueryTransformer
from src.query.multi_query import MultiQueryRewriter
from src.retrieval.base_retriever import BaseRetriever, SearchResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.safety import SafetyGuard


class RAGPipeline:
    """Unified configurable FinRAG pipeline orchestrating retrieval, agents, and safety."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        retriever: Optional[BaseRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        generator: Optional[RAGGenerator] = None,
        safety_guard: Optional[SafetyGuard] = None,
        api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
    ):
        self.config = config or PipelineConfig.from_preset("full_pipeline")

        if retriever is not None:
            self.retriever = retriever
        elif self.config.retrieval_mode == "dense":
            self.retriever = DenseRetriever(collection_name=self.config.collection_name)
        elif self.config.retrieval_mode == "bm25":
            self.retriever = BM25Retriever(collection_name=self.config.collection_name)
        else:
            self.retriever = HybridRetriever(collection_name=self.config.collection_name)

        self.reranker = (
            reranker
            if reranker is not None
            else (CrossEncoderReranker() if self.config.use_reranker else None)
        )
        self.generator = generator or RAGGenerator(
            prompt_version=self.config.prompt_version,
            api_key=api_key,
        )
        self.hyde = HyDEQueryTransformer(api_key=api_key) if self.config.use_hyde else None
        self.multi_query = MultiQueryRewriter(api_key=api_key) if self.config.use_multi_query else None

        self.safety_guard = (
            safety_guard
            if safety_guard is not None
            else (
                SafetyGuard(
                    enable_scope_guard=self.config.enable_scope_guard,
                    enable_pii_redaction=self.config.enable_pii_redaction,
                    enable_toxicity_guard=self.config.enable_toxicity_guard,
                )
                if self.config.enable_safety
                else None
            )
        )

        self.crag = (
            CRAGWorkflow(
                retriever=self.retriever,
                reranker=self.reranker,
                generator=self.generator,
                enable_self_rag=self.config.enable_self_rag,
                enable_web_search=self.config.enable_web_search,
                pool_size=self.config.pool_size,
                top_k=self.config.top_k,
                use_reranker=self.config.use_reranker,
                max_retries=self.config.max_retries,
                use_llm_graders=self.config.use_llm_graders,
                use_table_routing=self.config.use_table_routing,
                api_key=api_key,
                tavily_api_key=tavily_api_key,
            )
            if self.config.use_agentic_crag
            else None
        )

        self.multi_hop = (
            MultiHopAgent(
                retriever=self.retriever,
                reranker=self.reranker,
                generator=self.generator,
                pool_size=self.config.pool_size,
                top_k_per_hop=self.config.top_k_per_hop,
                use_reranker=self.config.use_reranker,
                use_llm_decomposer=self.config.use_llm_graders,
                api_key=api_key,
            )
            if self.config.enable_multi_hop
            else None
        )

    def load_index(self) -> bool:
        """Load persisted index for the configured retriever."""
        return self.retriever.load_index()

    def _single_hop_retrieve(
        self,
        question: str,
        filter_metadata: Optional[Dict[str, Any]],
        top_k: int,
    ) -> Tuple[List[SearchResult], List[str]]:
        """Execute single-hop retrieval with optional transforms, reranker, and table routing."""
        steps: List[str] = []
        search_query = question

        if self.hyde is not None and not self.config.use_multi_query:
            search_query = self.hyde.transform(question)
            steps.append("hyde_transform")

        pool_k = self.config.pool_size if (self.config.use_reranker and self.reranker is not None) else top_k

        if self.multi_query is not None:
            candidates = self.multi_query.retrieve_and_fuse(
                retriever=self.retriever,
                question=question,
                top_k=pool_k,
                filter_metadata=filter_metadata,
            )
            steps.append(f"multi_query_retrieve(docs={len(candidates)})")
        else:
            candidates = self.retriever.retrieve(
                query=search_query,
                top_k=pool_k,
                filter_metadata=filter_metadata,
            )
            steps.append(f"{self.config.retrieval_mode}_retrieve(docs={len(candidates)})")

        if self.config.use_reranker and self.reranker is not None and candidates:
            reranked = self.reranker.rerank(query=question, candidates=candidates, top_k=top_k)
            steps.append(f"rerank(top_k={len(reranked)})")
        else:
            reranked = candidates[:top_k]

        # Dual-stream single-hop table routing: fuse Hybrid table-only results with reranked
        # prose/general results so MS MARCO prose bias cannot bury exact 10-K financial tables.
        if self.config.use_table_routing and is_tabular_metric_query(question):
            table_filter = dict(filter_metadata or {})
            table_filter["chunk_type"] = "table"
            table_hits = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                filter_metadata=table_filter,
            )
            if table_hits:
                fused = reciprocal_rank_fusion([table_hits, reranked], k=RRF_K)[:top_k]
                steps.append(f"single_hop_table_rrf(tables={len(table_hits)}, fused={len(fused)})")
                return fused, steps

        return reranked, steps

    def retrieve(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[List[SearchResult], Dict[str, Any]]:
        """Retrieve ranked context chunks with route and latency metadata."""
        t0 = time.perf_counter()
        k = top_k or self.config.top_k
        filter_meta = {"company": company_filter.upper()} if company_filter else None

        # Multi-hop branch
        if self.multi_hop is not None and is_multi_hop_query(question):
            hop_out = self.multi_hop.retrieve_multi_hop(
                question=question,
                company_filter=company_filter,
                top_k_per_hop=self.config.top_k_per_hop,
                max_total_docs=max(k, self.config.top_k_per_hop * 3),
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

        # Single-hop branch (with optional dual-stream table routing & CRAG document grading)
        results, steps = self._single_hop_retrieve(question, filter_meta, top_k=k)
        retrieval_grade = ""
        is_mock = False

        if self.crag is not None and results:
            grade_out = self.crag.nodes.grade_documents(
                {
                    "question": question,
                    "documents": [r.to_dict() for r in results],
                    "steps": [],
                    "is_mock": False,
                }
            )
            retrieval_grade = grade_out["retrieval_grade"]
            is_mock = bool(grade_out.get("is_mock", False))
            steps.extend(grade_out["steps"])
            # Keep graded relevant docs first; preserve original order if all filtered out during pure retrieval eval
            if grade_out["graded_documents"]:
                results = [
                    SearchResult(
                        chunk_id=d.get("chunk_id", ""),
                        text=d.get("text", ""),
                        score=float(d.get("score", 0.0)),
                        metadata=d.get("metadata", {}),
                        rank=idx,
                    )
                    for idx, d in enumerate(grade_out["graded_documents"][:k], 1)
                ]

        elapsed = (time.perf_counter() - t0) * 1000
        return results, {
            "route": "agentic_single_hop" if self.crag is not None else self.config.name,
            "retrieval_grade": retrieval_grade,
            "steps": steps,
            "is_mock": is_mock,
            "total_retrieval_ms": round(elapsed, 2),
        }

    def query(
        self,
        question: str,
        company_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run the full configured pipeline end-to-end with safety, tracing, and cost tracking."""
        t_start = time.perf_counter()
        steps: List[str] = []
        latencies: Dict[str, float] = {}
        active_question = question
        safety_summary: Dict[str, Any] = {
            "enabled": self.config.enable_safety and self.safety_guard is not None,
            "input_blocked": False,
            "blocked_reason": "",
            "pii_redacted_input": False,
            "pii_redacted_output": False,
            "toxicity_blocked": False,
            "isolated": True,
            "events": [],
        }

        # 1. Input Safety Guard
        if self.config.enable_safety and self.safety_guard is not None:
            t_s = time.perf_counter()
            inp_check = self.safety_guard.check_input(question, authorized_company=company_filter)
            latencies["safety_input_ms"] = round((time.perf_counter() - t_s) * 1000, 2)
            safety_summary["pii_redacted_input"] = inp_check["pii_detected_in_input"]
            safety_summary["events"].extend(inp_check["events"])
            steps.extend(inp_check["events"])
            active_question = inp_check["sanitized_query"]

            if not inp_check["allowed"]:
                safety_summary["input_blocked"] = True
                safety_summary["blocked_reason"] = inp_check["blocked_reason"]
                latencies["total_pipeline_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
                return {
                    "question": question,
                    "sanitized_question": active_question,
                    "answer": inp_check["refusal_message"],
                    "route": "blocked_by_safety",
                    "preset": self.config.name,
                    "model": "safety-guard",
                    "prompt_version": self.config.prompt_version,
                    "retrieved_chunks": [],
                    "num_retrieved": 0,
                    "company_filter": company_filter,
                    "retrieval_grade": "",
                    "hallucination_grade": "",
                    "answer_grade": "",
                    "retry_count": 0,
                    "search_used": False,
                    "safety": safety_summary,
                    "steps": steps,
                    "is_mock": False,
                    "estimated_input_tokens": 0,
                    "estimated_output_tokens": estimate_tokens(inp_check["refusal_message"]),
                    "estimated_cost_usd": 0.0,
                    "latencies_ms": latencies,
                    "config": self.config.to_dict(),
                }

        # 2. Retrieve & Generate via configured path
        answer = ""
        model_used = self.generator.model
        is_mock = False
        retrieved_dicts: List[Dict[str, Any]] = []
        retrieval_grade = ""
        hallucination_grade = ""
        answer_grade = ""
        retry_count = 0
        search_used = False
        sub_questions: List[Dict[str, Any]] = []
        route = self.config.name

        if self.multi_hop is not None and is_multi_hop_query(active_question):
            route = "multi_hop"
            mh_out = self.multi_hop.run(
                question=active_question,
                company_filter=company_filter,
                top_k_per_hop=self.config.top_k_per_hop,
                max_total_docs=max(top_k or self.config.top_k, self.config.top_k_per_hop * 3),
            )
            answer = mh_out["answer"]
            model_used = mh_out["model"]
            is_mock = mh_out["is_mock"]
            retrieved_dicts = mh_out["documents"]
            retrieval_grade = mh_out["retrieval_grade"]
            sub_questions = mh_out["sub_questions"]
            steps.extend(mh_out["steps"])
            latencies.update(mh_out["latencies_ms"])
        elif self.crag is not None and not self.config.use_hyde and not self.config.use_multi_query:
            route = "crag_self_rag" if self.config.enable_self_rag else "crag"
            t_ag = time.perf_counter()
            state = self.crag.run(
                question=active_question,
                company_filter=company_filter,
                max_retries=self.config.max_retries,
            )
            latencies["agent_graph_ms"] = round((time.perf_counter() - t_ag) * 1000, 2)
            answer = state.get("generation", "")
            is_mock = bool(state.get("is_mock", False))
            model_used = self.generator.model if not is_mock else "offline-fallback"
            retrieved_dicts = state.get("graded_documents") or state.get("documents", [])
            retrieval_grade = state.get("retrieval_grade", "")
            hallucination_grade = state.get("hallucination_grade", "")
            answer_grade = state.get("answer_grade", "")
            retry_count = int(state.get("retry_count", 0))
            search_used = bool(state.get("search_used", False))
            steps.extend(state.get("steps", []))
        else:
            k = top_k or self.config.top_k
            filter_meta = {"company": company_filter.upper()} if company_filter else None
            t_ret = time.perf_counter()
            results, ret_steps = self._single_hop_retrieve(active_question, filter_meta, top_k=k)
            latencies["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)
            steps.extend(ret_steps)

            t_gen = time.perf_counter()
            gen_out = self.generator.generate(question=active_question, retrieved_context=results)
            latencies["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)
            answer = gen_out["answer"]
            model_used = gen_out["model"]
            is_mock = bool(gen_out.get("is_mock", False))
            retrieved_dicts = [r.to_dict() for r in results]

        # 3. Output Safety Guard
        if self.config.enable_safety and self.safety_guard is not None:
            t_so = time.perf_counter()
            out_check = self.safety_guard.check_output(
                answer=answer,
                retrieved_docs=retrieved_dicts,
                authorized_company=company_filter,
            )
            latencies["safety_output_ms"] = round((time.perf_counter() - t_so) * 1000, 2)
            answer = out_check["safe_answer"]
            safety_summary["isolated"] = out_check["isolated"]
            safety_summary["pii_redacted_output"] = out_check["pii_redacted"]
            safety_summary["toxicity_blocked"] = out_check["toxicity_blocked"]
            safety_summary["events"].extend(out_check["events"])
            steps.extend(out_check["events"])

        # 4. Token & Cost Estimate
        context_text = "\n\n".join(d.get("text", "") for d in retrieved_dicts)
        in_tokens = estimate_tokens(active_question) + estimate_tokens(context_text)
        out_tokens = estimate_tokens(answer)
        cost_usd = estimate_cost_usd(in_tokens, out_tokens)
        latencies["total_pipeline_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

        return {
            "question": question,
            "sanitized_question": active_question,
            "answer": answer,
            "route": route,
            "preset": self.config.name,
            "model": model_used,
            "prompt_version": self.config.prompt_version,
            "retrieved_chunks": retrieved_dicts,
            "num_retrieved": len(retrieved_dicts),
            "company_filter": company_filter,
            "sub_questions": sub_questions,
            "retrieval_grade": retrieval_grade,
            "hallucination_grade": hallucination_grade,
            "answer_grade": answer_grade,
            "retry_count": retry_count,
            "search_used": search_used,
            "safety": safety_summary,
            "steps": steps,
            "is_mock": is_mock,
            "estimated_input_tokens": in_tokens,
            "estimated_output_tokens": out_tokens,
            "estimated_cost_usd": cost_usd,
            "latencies_ms": latencies,
            "config": self.config.to_dict(),
        }


def main():
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab Unified RAGPipeline (Phase 7)")
    parser.add_argument(
        "--preset",
        type=str,
        default="full_pipeline",
        choices=["naive_baseline", "hybrid", "hybrid_rerank", "agentic", "full_pipeline"],
        help="Named architecture tier preset",
    )
    parser.add_argument("--query", type=str, required=True, help="Financial question to answer")
    parser.add_argument("--company", type=str, help="Authorized tenant ticker (AAPL, MSFT, TSLA)")
    parser.add_argument("--no-web-search", action="store_true", help="Disable Tavily web fallback")
    parser.add_argument("--json", action="store_true", help="Print full JSON result")
    args = parser.parse_args()

    overrides: Dict[str, Any] = {}
    if args.no_web_search:
        overrides["enable_web_search"] = False
    cfg = PipelineConfig.from_preset(args.preset, **overrides)
    pipeline = RAGPipeline(config=cfg)
    if not pipeline.load_index():
        print(f"Error: index '{cfg.collection_name}' not found.")
        return

    res = pipeline.query(args.query, company_filter=args.company)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print("\n" + "=" * 78)
    print(f"  FINRAG UNIFIED PIPELINE -- PRESET: {res['preset']} | ROUTE: {res['route']}")
    print("=" * 78)
    print(f"QUESTION: {res['question']}")
    print(f"SAFETY:   blocked={res['safety']['input_blocked']} | isolated={res['safety']['isolated']} | pii_in={res['safety']['pii_redacted_input']} | pii_out={res['safety']['pii_redacted_output']} | tox={res['safety']['toxicity_blocked']}")
    print(f"TOKENS:   in={res['estimated_input_tokens']} out={res['estimated_output_tokens']} | est_cost=${res['estimated_cost_usd']:.6f}")
    print(f"LATENCY:  {res['latencies_ms']}")
    print("-" * 78)
    print(f"TRACE:    {' -> '.join(res['steps'])}")
    print("-" * 78)
    print(f"ANSWER:\n{res['answer']}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
