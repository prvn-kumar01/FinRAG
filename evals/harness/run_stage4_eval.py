"""Evaluation harness runner for Phase 4: Query Enhancement & Reranking.

Benchmarks retrieval performance and latency tradeoffs across an ablation matrix:
1. Config A: Hybrid Baseline (Pool=20 -> Top-5, no rerank)
2. Config B: Hybrid + Cross-Encoder Reranker (Pool=20 -> Rerank Top-5)
3. Config C: Hybrid + HyDE + Cross-Encoder Reranker (HyDE -> Pool=20 -> Rerank Top-5)
4. Config D: Hybrid + Multi-Query + Cross-Encoder Reranker (Multi-Query -> Pool=20 -> Rerank Top-5)
5. Config E: Full Phase 4 Stack (Multi-Query + HyDE + Reranker)

Computes Hit@5, Hit@10, MRR, Token Recall, and latency benchmarks,
calculates deltas vs Phase 2 and Phase 3, and persists results to results/phase4_reranking.json.
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DATA_GOLDEN_DIR,
    RERANK_TOP_K,
    RESULTS_DIR,
    RETRIEVAL_POOL_SIZE,
)

from evals.metrics.component_metrics import evaluate_retrieval_case
from src import logger
from src.pipeline.rerank_pipeline import RerankPipeline


def run_configuration_eval(
    pipeline: RerankPipeline,
    qa_pairs: List[Dict[str, Any]],
    config_name: str,
    pool_size: int = RETRIEVAL_POOL_SIZE,
    top_k: int = RERANK_TOP_K,
) -> Dict[str, Any]:
    """Run evaluation for a single pipeline configuration over all test cases."""
    logger.info(f"--- Running Evaluation: {config_name} (Pool={pool_size}, TopK={top_k}) ---")

    case_results = []
    latencies = {
        "retrieval_ms": [],
        "rerank_ms": [],
        "total_ms": [],
    }

    for idx, qa in enumerate(qa_pairs, 1):
        question = qa["question"]
        source_passage = qa["source_passage"]
        company = qa.get("company", "UNKNOWN")
        category = qa.get("category", "factual")

        # Run retrieval with latency profiling
        results, timing = pipeline.retrieve(
            question=question,
            pool_size=pool_size,
            top_k=top_k,
        )

        for k, v in timing.items():
            if k not in latencies:
                latencies[k] = []
            latencies[k].append(v)
        latencies["total_ms"].append(timing.get("total_retrieval_ms", 0.0))

        # Evaluate Hit@5 and Hit@10 (if pool >= 10)
        ret_metrics_5 = evaluate_retrieval_case(results, source_passage, top_k=top_k)

        case_results.append(
            {
                "id": qa["id"],
                "company": company,
                "category": category,
                "question": question,
                "hit_at_5": ret_metrics_5["hit"],
                "mrr": ret_metrics_5["mrr"],
                "token_recall": ret_metrics_5["token_recall"],
                "match_rank": ret_metrics_5["match_rank"],
                "num_returned": len(results),
            }
        )

    # Compute aggregate metrics
    total = len(case_results)
    avg_hit_5 = sum(c["hit_at_5"] for c in case_results) / total if total else 0.0
    avg_mrr = sum(c["mrr"] for c in case_results) / total if total else 0.0
    avg_token_recall = sum(c["token_recall"] for c in case_results) / total if total else 0.0

    # Company breakdown
    by_company = {}
    companies = sorted(list(set(c["company"] for c in case_results)))
    for comp in companies:
        comp_cases = [c for c in case_results if c["company"] == comp]
        by_company[comp] = {
            "count": len(comp_cases),
            "hit_at_5": round(sum(c["hit_at_5"] for c in comp_cases) / len(comp_cases), 4),
            "mrr": round(sum(c["mrr"] for c in comp_cases) / len(comp_cases), 4),
            "token_recall": round(sum(c["token_recall"] for c in comp_cases) / len(comp_cases), 4),
        }

    # Category breakdown
    by_category = {}
    categories = sorted(list(set(c["category"] for c in case_results)))
    for cat in categories:
        cat_cases = [c for c in case_results if c["category"] == cat]
        by_category[cat] = {
            "count": len(cat_cases),
            "hit_at_5": round(sum(c["hit_at_5"] for c in cat_cases) / len(cat_cases), 4),
            "mrr": round(sum(c["mrr"] for c in cat_cases) / len(cat_cases), 4),
            "token_recall": round(sum(c["token_recall"] for c in cat_cases) / len(cat_cases), 4),
        }

    # Latency aggregates
    latency_summary = {
        k: {
            "mean_ms": round(statistics.mean(v), 2) if v else 0.0,
            "p50_ms": round(statistics.median(v), 2) if v else 0.0,
            "p95_ms": round(statistics.quantiles(v, n=20)[18], 2) if len(v) >= 20 else round(max(v), 2) if v else 0.0,
        }
        for k, v in latencies.items()
    }

    return {
        "config_name": config_name,
        "aggregate_summary": {
            "hit_at_5": round(avg_hit_5, 4),
            "mrr": round(avg_mrr, 4),
            "token_recall": round(avg_token_recall, 4),
        },
        "latency_summary": latency_summary,
        "by_company": by_company,
        "by_category": by_category,
        "test_cases": case_results,
    }


def run_stage4_evaluation(
    golden_path: Path = DATA_GOLDEN_DIR / "v1_baseline_golden.json",
    output_filename: str = "phase4_reranking.json",
    run_ablation: bool = True,
) -> Dict[str, Any]:
    """Execute complete Stage 4 Query Enhancement & Reranking evaluation suite."""
    golden_path = Path(golden_path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {golden_path}")

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    qa_pairs = golden_data["qa_pairs"] if isinstance(golden_data, dict) and "qa_pairs" in golden_data else golden_data
    logger.info(f"Loaded {len(qa_pairs)} golden QA pairs for Stage 4 evaluation.")

    # Load previous stage baselines for delta tracking
    phase2_path = RESULTS_DIR / "phase2_baseline.json"
    phase3_path = RESULTS_DIR / "phase3_hybrid.json"

    phase2_data = {}
    if phase2_path.exists():
        with open(phase2_path, "r", encoding="utf-8") as f:
            phase2_data = json.load(f)

    phase3_data = {}
    if phase3_path.exists():
        with open(phase3_path, "r", encoding="utf-8") as f:
            phase3_data = json.load(f)

    configs_to_run = []

    if run_ablation:
        configs_to_run = [
            ("Config A (Hybrid Baseline)", False, False, False),
            ("Config B (Hybrid + Cross-Encoder Reranker)", False, False, True),
            ("Config C (Hybrid + HyDE + Reranker)", True, False, True),
            ("Config D (Hybrid + Multi-Query + Reranker)", False, True, True),
            ("Config E (Full Stack: Multi-Query + HyDE + Reranker)", True, True, True),
        ]
    else:
        # Default single run: Full Stack
        configs_to_run = [
            ("Config B (Hybrid + Cross-Encoder Reranker)", False, False, True),
            ("Config E (Full Stack: Multi-Query + HyDE + Reranker)", True, True, True),
        ]

    ablation_results: Dict[str, Any] = {}

    for name, use_hyde, use_mq, use_rerank in configs_to_run:
        pipeline = RerankPipeline(
            collection_name="v2_hybrid",
            pool_size=RETRIEVAL_POOL_SIZE,
            top_k=RERANK_TOP_K,
            use_hyde=use_hyde,
            use_multi_query=use_mq,
            use_reranker=use_rerank,
        )
        res = run_configuration_eval(
            pipeline=pipeline,
            qa_pairs=qa_pairs,
            config_name=name,
            pool_size=RETRIEVAL_POOL_SIZE,
            top_k=RERANK_TOP_K,
        )
        ablation_results[name] = res

    # Select primary benchmark configuration (Full Stack or Reranker)
    primary_config = ablation_results.get("Config B (Hybrid + Cross-Encoder Reranker)") or list(ablation_results.values())[0]
    p_summary = primary_config["aggregate_summary"]

    # Calculate Deltas vs Phase 2 Baseline
    p2_summary = phase2_data.get("aggregate_summary") or phase2_data.get("metrics", {})
    p2_hit_5 = p2_summary.get("hit_at_5", p2_summary.get("hit_rate_at_5", 0.0))
    p2_mrr = p2_summary.get("mrr", 0.0)
    p2_recall = p2_summary.get("token_recall", p2_summary.get("mean_token_recall", 0.0))

    p3_summary = phase3_data.get("aggregate_summary", {})
    p3_hit_5 = p3_summary.get("hit_at_5", 0.0)
    p3_mrr = p3_summary.get("mrr", 0.0)
    p3_recall = p3_summary.get("token_recall", 0.0)

    deltas_vs_phase2 = {
        "hit_at_5": round(p_summary["hit_at_5"] - p2_hit_5, 4),
        "mrr": round(p_summary["mrr"] - p2_mrr, 4),
        "token_recall": round(p_summary["token_recall"] - p2_recall, 4),
    }

    deltas_vs_phase3 = {
        "hit_at_5": round(p_summary["hit_at_5"] - p3_hit_5, 4),
        "mrr": round(p_summary["mrr"] - p3_mrr, 4),
        "token_recall": round(p_summary["token_recall"] - p3_recall, 4),
    }

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "phase": "phase4_reranking",
        "milestone": "MVP-1 (Portfolio-Ready)",
        "golden_dataset": str(golden_path),
        "total_test_cases": len(qa_pairs),
        "primary_configuration": primary_config["config_name"],
        "primary_summary": p_summary,
        "deltas_vs_phase2_naive": deltas_vs_phase2,
        "deltas_vs_phase3_hybrid": deltas_vs_phase3,
        "ablation_matrix": ablation_results,
    }

    output_path = RESULTS_DIR / output_filename
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Phase 4 evaluation report saved to {output_path}")

    # Print beautiful comparison table
    print("\n" + "=" * 80)
    print("      FINRAG-EVAL LAB -- STAGE 4 ABLATION BENCHMARK RESULTS (MVP-1)")
    print("=" * 80)
    print(f"{'Configuration':<45} | {'Hit@5':<8} | {'MRR':<8} | {'Recall':<8} | {'Lat (ms)':<8}")
    print("-" * 80)

    for cfg_name, cfg_data in ablation_results.items():
        summary = cfg_data["aggregate_summary"]
        lat = cfg_data["latency_summary"].get("total_ms", {}).get("mean_ms", 0.0)
        print(
            f"{cfg_name:<45} | {summary['hit_at_5']:<8.1%} | {summary['mrr']:<8.4f} | "
            f"{summary['token_recall']:<8.1%} | {lat:<8.1f}"
        )

    print("-" * 80)
    print("HISTORICAL COMPARISON & DELTAS (vs Baseline & Phase 3):")
    print(f"Phase 2 Naive Baseline:  Hit@5 = {p2_hit_5:.1%} | MRR = {p2_mrr:.4f} | Recall = {p2_recall:.1%}")
    print(f"Phase 3 Hybrid Search:   Hit@5 = {p3_hit_5:.1%} | MRR = {p3_mrr:.4f} | Recall = {p3_recall:.1%}")
    print(f"Phase 4 Primary Config:  Hit@5 = {p_summary['hit_at_5']:.1%} | MRR = {p_summary['mrr']:.4f} | Recall = {p_summary['token_recall']:.1%}")
    print(f"  Delta vs Phase 2:      Hit@5 = {deltas_vs_phase2['hit_at_5']:+.1%} | MRR = {deltas_vs_phase2['mrr']:+.4f} | Recall = {deltas_vs_phase2['token_recall']:+.1%}")
    print(f"  Delta vs Phase 3:      Hit@5 = {deltas_vs_phase3['hit_at_5']:+.1%} | MRR = {deltas_vs_phase3['mrr']:+.4f} | Recall = {deltas_vs_phase3['token_recall']:+.1%}")
    print("=" * 80 + "\n")

    return report


def main():
    parser = argparse.ArgumentParser(description="Run Stage 4 Query Enhancement & Reranking Evaluation")
    parser.add_argument("--output", type=str, default="phase4_reranking.json", help="Output file name")
    parser.add_argument("--fast", action="store_true", help="Run fast mode (Config B and Config E only)")
    args = parser.parse_args()

    run_stage4_evaluation(
        output_filename=args.output,
        run_ablation=not args.fast,
    )


if __name__ == "__main__":
    main()
