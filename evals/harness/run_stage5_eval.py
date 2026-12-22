"""Evaluation harness runner for Phase 5: Agentic RAG (CRAG / Self-RAG / Multi-Hop).

Benchmarks:
1. v1_baseline_golden.json (25 QA pairs) — apples-to-apples comparison vs Phase 2, 3, 4
2. v3_multihop_golden.json (45 QA pairs) — Hybrid+Rerank vs Agentic (Multi-Hop + CRAG)
   with explicit single-hop vs multi-hop / cross-company slicing and all-hops coverage
3. Custom Metric: Retrieval-Grading Accuracy (Precision, Recall, F1, Accuracy)
   across a balanced labeled set of relevant & irrelevant SEC chunks.

Saves structured JSON results to results/phase5_agentic.json.
"""
import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DATA_GOLDEN_DIR,
    DATA_PROCESSED_DIR,
    RERANK_TOP_K,
    RESULTS_DIR,
    RETRIEVAL_POOL_SIZE,
)
from evals.metrics.component_metrics import evaluate_retrieval_case
from evals.metrics.custom_metrics import (
    evaluate_multi_hop_retrieval_case,
    evaluate_retrieval_grading_accuracy,
)
from src import logger
from src.agents.nodes import AgentNodes
from src.pipeline.agentic_pipeline import AgenticRAGPipeline
from src.pipeline.rerank_pipeline import RerankPipeline


def load_qa_pairs(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["qa_pairs"] if isinstance(data, dict) and "qa_pairs" in data else data


def build_grading_eval_set(v1_pairs: List[Dict[str, Any]], max_per_class: int = 10) -> List[Dict[str, Any]]:
    """Build a balanced labeled set of (question, doc_text, is_relevant) pairs.

    Positives: verified source_passage paired with its matching question.
    Negatives: real source_passages from *different* companies/questions.
    """
    labeled: List[Dict[str, Any]] = []
    # Filter to single-company passages for clean positive/negative ground truth
    single = [qa for qa in v1_pairs if not qa.get("requires_multi_doc", False)]
    selected = single[:max_per_class]

    for i, qa in enumerate(selected):
        labeled.append(
            {
                "id": f"pos_{qa['id']}",
                "question": qa["question"],
                "doc_text": qa["source_passage"],
                "metadata": {"company": qa["company"], "filing_period": qa["filing_period"]},
                "is_relevant": True,
            }
        )
        # Pair with a passage from a different company to create a realistic hard negative
        neg_qa = next(
            (cand for cand in single[i + 1 :] + single[:i] if cand["company"] != qa["company"] and cand["category"] != qa["category"]),
            None,
        )
        if neg_qa is None:
            neg_qa = single[(i + 3) % len(single)]
        labeled.append(
            {
                "id": f"neg_{qa['id']}_vs_{neg_qa['id']}",
                "question": qa["question"],
                "doc_text": neg_qa["source_passage"],
                "metadata": {"company": neg_qa["company"], "filing_period": neg_qa["filing_period"]},
                "is_relevant": False,
            }
        )
    return labeled


def _summarize_cases(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(cases)
    if not n:
        return {"count": 0, "hit_at_5": 0.0, "all_hops_hit": 0.0, "segment_coverage": 0.0, "mrr": 0.0, "token_recall": 0.0}
    return {
        "count": n,
        "hit_at_5": round(sum(c["hit_at_5"] for c in cases) / n, 4),
        "all_hops_hit": round(sum(c["all_hops_hit"] for c in cases) / n, 4),
        "segment_coverage": round(sum(c["segment_coverage"] for c in cases) / n, 4),
        "mrr": round(sum(c["mrr"] for c in cases) / n, 4),
        "token_recall": round(sum(c["token_recall"] for c in cases) / n, 4),
    }


def _latency_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(values), 2),
        "p50_ms": round(statistics.median(values), 2),
        "p95_ms": round(statistics.quantiles(values, n=20)[18], 2) if len(values) >= 20 else round(max(values), 2),
    }


def evaluate_retrieval_pipeline(
    label: str,
    qa_pairs: List[Dict[str, Any]],
    retrieve_fn,
    top_k: int = RERANK_TOP_K,
) -> Dict[str, Any]:
    """Run retrieval eval over qa_pairs reporting both standard and multi-hop metrics."""
    logger.info(f"--- Running {label} on {len(qa_pairs)} QA pairs ---")
    case_results: List[Dict[str, Any]] = []
    latencies: List[float] = []

    for qa in qa_pairs:
        results, meta = retrieve_fn(qa["question"])
        lat = float(meta.get("total_retrieval_ms", 0.0))
        latencies.append(lat)

        eval_k = max(top_k, len(results)) if meta.get("route") == "multi_hop" else top_k
        mh = evaluate_multi_hop_retrieval_case(results, qa["source_passage"], top_k=eval_k)
        std = evaluate_retrieval_case(results, qa["source_passage"], top_k=top_k)

        case_results.append(
            {
                "id": qa["id"],
                "company": qa.get("company", "UNKNOWN"),
                "category": qa.get("category", "factual"),
                "requires_multi_doc": bool(qa.get("requires_multi_doc", False)),
                "route": meta.get("route", "single_hop"),
                "question": qa["question"],
                "hit_at_5": std["hit"],
                "all_hops_hit": mh["all_hops_hit"],
                "segment_coverage": mh["segment_coverage"],
                "mrr": mh["mrr"],
                "token_recall": mh["token_recall"],
                "match_rank": mh["match_rank"],
                "num_returned": len(results),
                "latency_ms": round(lat, 2),
                "steps": meta.get("steps", []),
            }
        )

    single_hop = [c for c in case_results if not c["requires_multi_doc"]]
    multi_hop = [c for c in case_results if c["requires_multi_doc"]]

    by_category: Dict[str, Any] = {}
    for cat in sorted(set(c["category"] for c in case_results)):
        by_category[cat] = _summarize_cases([c for c in case_results if c["category"] == cat])

    return {
        "label": label,
        "aggregate_summary": _summarize_cases(case_results),
        "single_hop_summary": _summarize_cases(single_hop),
        "multi_hop_summary": _summarize_cases(multi_hop),
        "by_category": by_category,
        "latency_summary": _latency_stats(latencies),
        "test_cases": case_results,
    }


def run_stage5_evaluation(
    output_filename: str = "phase5_agentic.json",
    use_llm_graders: bool = False,
    collection_name: str = "v2_hybrid",
) -> Dict[str, Any]:
    """Execute complete Phase 5 evaluation suite."""
    v1_path = DATA_GOLDEN_DIR / "v1_baseline_golden.json"
    v3_path = DATA_GOLDEN_DIR / "v3_multihop_golden.json"
    v1_pairs = load_qa_pairs(v1_path)
    v3_pairs = load_qa_pairs(v3_path)

    # Share loaded hybrid retriever and cross-encoder reranker to avoid double model load
    rerank_pipeline = RerankPipeline(
        collection_name=collection_name,
        pool_size=RETRIEVAL_POOL_SIZE,
        top_k=RERANK_TOP_K,
        use_hyde=False,
        use_multi_query=False,
        use_reranker=True,
    )
    if not rerank_pipeline.retriever.load_index():
        raise RuntimeError(f"{collection_name} index not found. Build it first.")

    agentic_pipeline = AgenticRAGPipeline(
        retriever=rerank_pipeline.retriever,
        reranker=rerank_pipeline.reranker,
        pool_size=RETRIEVAL_POOL_SIZE,
        top_k=RERANK_TOP_K,
        top_k_per_hop=5,
        use_reranker=True,
        enable_self_rag=True,
        enable_multi_hop=True,
        enable_web_search=False,  # Keep benchmark strictly over local SEC corpus
        use_llm_graders=use_llm_graders,
    )

    # 1. Benchmark v3_multihop_golden.json (45 pairs: 25 v1 + 20 new multi-hop)
    # Run Phase 4 baseline at both top_k=5 (standard) and top_k=10 (budget-matched against multi-hop 2x5)
    baseline_v3 = evaluate_retrieval_pipeline(
        label="Phase 4 Baseline (Hybrid + Reranker, top-5)",
        qa_pairs=v3_pairs,
        retrieve_fn=lambda q: rerank_pipeline.retrieve(q, pool_size=RETRIEVAL_POOL_SIZE, top_k=RERANK_TOP_K),
        top_k=RERANK_TOP_K,
    )
    baseline_v3_top10 = evaluate_retrieval_pipeline(
        label="Phase 4 Baseline (Hybrid + Reranker, top-10)",
        qa_pairs=v3_pairs,
        retrieve_fn=lambda q: rerank_pipeline.retrieve(q, pool_size=RETRIEVAL_POOL_SIZE, top_k=10),
        top_k=10,
    )
    agentic_v3 = evaluate_retrieval_pipeline(
        label="Phase 5 Agentic (Multi-Hop + CRAG)",
        qa_pairs=v3_pairs,
        retrieve_fn=lambda q: agentic_pipeline.retrieve(q, top_k=RERANK_TOP_K),
        top_k=RERANK_TOP_K,
    )

    # 2. Extract apples-to-apples v1 subset (first 25 IDs)
    v1_ids = {qa["id"] for qa in v1_pairs}
    b_v1_cases = [c for c in baseline_v3["test_cases"] if c["id"] in v1_ids]
    a_v1_cases = [c for c in agentic_v3["test_cases"] if c["id"] in v1_ids]
    v1_baseline_summary = _summarize_cases(b_v1_cases)
    v1_agentic_summary = _summarize_cases(a_v1_cases)

    # 3. Custom Metric: Retrieval-Grading Accuracy (20 labeled pairs)
    grading_set = build_grading_eval_set(v1_pairs, max_per_class=10)
    grader_nodes = AgentNodes(
        retriever=rerank_pipeline.retriever,
        reranker=rerank_pipeline.reranker,
        use_llm_graders=use_llm_graders,
    )
    grading_accuracy = evaluate_retrieval_grading_accuracy(
        labeled_pairs=grading_set,
        grade_fn=grader_nodes.grade_single_document,
    )

    # Load historical baselines for delta comparison
    def _load_json(name: str) -> Dict[str, Any]:
        p = RESULTS_DIR / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    p2 = _load_json("phase2_baseline.json")
    p3 = _load_json("phase3_hybrid.json")
    p4 = _load_json("phase4_reranking.json")

    p2_s = p2.get("metrics", {})
    p3_s = p3.get("aggregate_summary", {})
    p4_b = p4.get("ablation_matrix", {}).get("Config B (Hybrid + Cross-Encoder Reranker)", {}).get("aggregate_summary", {})

    mh_delta_all_hops = round(
        agentic_v3["multi_hop_summary"]["all_hops_hit"] - baseline_v3["multi_hop_summary"]["all_hops_hit"],
        4,
    )
    mh_delta_cov = round(
        agentic_v3["multi_hop_summary"]["segment_coverage"] - baseline_v3["multi_hop_summary"]["segment_coverage"],
        4,
    )
    overall_delta_all_hops = round(
        agentic_v3["aggregate_summary"]["all_hops_hit"] - baseline_v3["aggregate_summary"]["all_hops_hit"],
        4,
    )
    v1_delta_all_hops = round(
        v1_agentic_summary["all_hops_hit"] - v1_baseline_summary["all_hops_hit"],
        4,
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "phase5_agentic",
        "collection": collection_name,
        "mode": "llm_graders" if use_llm_graders else "deterministic_graders",
        "golden_dataset_v1": str(v1_path),
        "golden_dataset_v3": str(v3_path),
        "total_v1_cases": len(v1_pairs),
        "total_v3_cases": len(v3_pairs),
        "historical_v1_comparison": {
            "phase2_naive_hit_at_5": p2_s.get("hit_rate_at_5", 0.0),
            "phase3_hybrid_hit_at_5": p3_s.get("hit_at_5", 0.0),
            "phase4_config_b_hit_at_5": p4_b.get("hit_at_5", 0.0),
            "phase5_v1_baseline_all_hops_hit": v1_baseline_summary["all_hops_hit"],
            "phase5_v1_agentic_all_hops_hit": v1_agentic_summary["all_hops_hit"],
            "phase5_v1_agentic_mrr": v1_agentic_summary["mrr"],
            "phase5_v1_agentic_token_recall": v1_agentic_summary["token_recall"],
            "delta_v1_all_hops_vs_phase4_b": v1_delta_all_hops,
        },
        "v3_comparison": {
            "baseline_hybrid_rerank": baseline_v3,
            "baseline_hybrid_rerank_top10": baseline_v3_top10,
            "agentic_multihop_crag": agentic_v3,
            "deltas": {
                "overall_all_hops_hit": overall_delta_all_hops,
                "multi_hop_all_hops_hit": mh_delta_all_hops,
                "multi_hop_segment_coverage": mh_delta_cov,
                "multi_hop_all_hops_vs_top10": round(
                    agentic_v3["multi_hop_summary"]["all_hops_hit"]
                    - baseline_v3_top10["multi_hop_summary"]["all_hops_hit"],
                    4,
                ),
                "multi_hop_seg_cov_vs_top10": round(
                    agentic_v3["multi_hop_summary"]["segment_coverage"]
                    - baseline_v3_top10["multi_hop_summary"]["segment_coverage"],
                    4,
                ),
                "overall_mrr": round(
                    agentic_v3["aggregate_summary"]["mrr"] - baseline_v3["aggregate_summary"]["mrr"], 4
                ),
                "overall_token_recall": round(
                    agentic_v3["aggregate_summary"]["token_recall"] - baseline_v3["aggregate_summary"]["token_recall"], 4
                ),
            },
        },
        "retrieval_grading_accuracy": grading_accuracy,
    }

    output_path = RESULTS_DIR / output_filename
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Phase 5 evaluation report saved to {output_path}")

    # Clean ASCII summary table
    print("\n" + "=" * 86)
    print("      FINRAG-EVAL LAB -- PHASE 5 AGENTIC RAG BENCHMARK RESULTS")
    print("=" * 86)
    print(f"Grader mode: {report['mode']} | v3 total cases: {len(v3_pairs)} (single={baseline_v3['single_hop_summary']['count']}, multi-hop={baseline_v3['multi_hop_summary']['count']})")
    print("-" * 86)
    print(f"{'Configuration / Slice':<40} | {'All-Hops':<9} | {'Seg Cov':<8} | {'MRR':<7} | {'Recall':<7} | {'Mean ms':<8}")
    print("-" * 86)
    for lbl, s, lat in [
        ("Phase 4 Baseline Top-5  (All v3)", baseline_v3["aggregate_summary"], baseline_v3["latency_summary"]["mean_ms"]),
        ("Phase 4 Baseline Top-10 (All v3)", baseline_v3_top10["aggregate_summary"], baseline_v3_top10["latency_summary"]["mean_ms"]),
        ("Phase 5 Agentic         (All v3)", agentic_v3["aggregate_summary"], agentic_v3["latency_summary"]["mean_ms"]),
        ("  Phase 4 Top-5  (Multi-Hop)", baseline_v3["multi_hop_summary"], 0.0),
        ("  Phase 4 Top-10 (Multi-Hop)", baseline_v3_top10["multi_hop_summary"], 0.0),
        ("  Phase 5 Agentic (Multi-Hop)", agentic_v3["multi_hop_summary"], 0.0),
        ("  Phase 4 Top-5  (Single-Hop)", baseline_v3["single_hop_summary"], 0.0),
        ("  Phase 5 Agentic (Single-Hop)", agentic_v3["single_hop_summary"], 0.0),
    ]:
        lat_str = f"{lat:.1f}" if lat else "-"
        print(
            f"{lbl:<40} | {s['all_hops_hit']:<9.1%} | {s['segment_coverage']:<8.1%} | "
            f"{s['mrr']:<7.4f} | {s['token_recall']:<7.1%} | {lat_str:<8}"
        )
    print("-" * 86)
    print(
        f"DELTAS (Phase 5 vs Phase 4 on v3): All-Hops={overall_delta_all_hops:+.1%} | "
        f"Multi-Hop All-Hops={mh_delta_all_hops:+.1%} | Multi-Hop SegCov={mh_delta_cov:+.1%}"
    )
    print(
        f"v1 Subset (25 pairs): Phase 4={v1_baseline_summary['all_hops_hit']:.1%} -> "
        f"Phase 5={v1_agentic_summary['all_hops_hit']:.1%} ({v1_delta_all_hops:+.1%})"
    )
    print(
        f"Retrieval-Grading Accuracy ({grading_accuracy['count']} pairs): "
        f"Acc={grading_accuracy['accuracy']:.1%} | P={grading_accuracy['precision']:.4f} | "
        f"R={grading_accuracy['recall']:.4f} | F1={grading_accuracy['f1']:.4f} | "
        f"CM={grading_accuracy['confusion_matrix']}"
    )
    print("=" * 86 + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run Phase 5 Agentic RAG Evaluation")
    parser.add_argument("--output", type=str, default="phase5_agentic.json", help="Output filename in results/")
    parser.add_argument("--collection", type=str, default="v2_hybrid", help="Hybrid vectorstore collection name")
    parser.add_argument("--use-llm", action="store_true", help="Use Groq LLM graders and decomposer")
    args = parser.parse_args()
    run_stage5_evaluation(
        output_filename=args.output,
        use_llm_graders=args.use_llm,
        collection_name=args.collection,
    )


if __name__ == "__main__":
    main()
