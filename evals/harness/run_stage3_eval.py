"""Evaluation harness runner for Phase 3 Hybrid RAG Pipeline.

Executes Stage 3 evaluation over data/golden/v1_baseline_golden.json,
computes deterministic retrieval metrics (Hit@10, Hit@5, MRR, Token Recall),
calculates deltas vs the Phase 2 baseline (results/phase2_baseline.json),
and persists the authoritative Stage 3 scores to results/phase3_hybrid.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DATA_GOLDEN_DIR, GROQ_API_KEY, RESULTS_DIR
from evals.metrics.component_metrics import evaluate_retrieval_case, get_deepeval_metrics
from src import logger
from src.pipeline.hybrid_pipeline import HybridRAGPipeline


def run_stage3_evaluation(
    golden_path: Path = DATA_GOLDEN_DIR / "v1_baseline_golden.json",
    top_k: int = 10,
    output_filename: str = "phase3_hybrid.json",
    baseline_filename: str = "phase2_baseline.json",
    run_deepeval: bool = False,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Execute complete Phase 3 Hybrid RAG evaluation and compare vs Phase 2 baseline."""
    golden_path = Path(golden_path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {golden_path}")

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    qa_pairs = golden_data["qa_pairs"] if isinstance(golden_data, dict) and "qa_pairs" in golden_data else golden_data
    logger.info(f"Loaded {len(qa_pairs)} golden QA pairs for Phase 3 Hybrid eval.")

    pipeline = HybridRAGPipeline(collection_name="v2_hybrid", top_k=top_k)
    # Ensure index is built or loadable
    if force_rebuild or not pipeline.retriever.load_index():
        logger.info("Hybrid index 'v2_hybrid' not found or rebuild requested. Building now...")
        pipeline.build_index(force_rebuild=force_rebuild)

    eval_results: List[Dict[str, Any]] = []
    deepeval_test_cases = []

    for i, qa in enumerate(qa_pairs, 1):
        q_id = qa["id"]
        question = qa["question"]
        expected = qa["expected_answer"]
        source_passage = qa["source_passage"]
        company = qa.get("company", "UNKNOWN")
        category = qa.get("category", "factual")

        logger.info(f"[{i}/{len(qa_pairs)}] Evaluating ({company}|{category}): {question[:50]}...")

        # Run hybrid pipeline query
        res = pipeline.query(question=question, top_k=top_k)
        retrieved_chunks = res["retrieved_chunks"]
        answer = res["answer"]

        # Deterministic retrieval metrics
        ret_metrics_10 = evaluate_retrieval_case(retrieved_chunks, source_passage, top_k=10)
        ret_metrics_5 = evaluate_retrieval_case(retrieved_chunks, source_passage, top_k=5)

        case_summary = {
            "id": q_id,
            "company": company,
            "category": category,
            "difficulty": qa.get("difficulty", "medium"),
            "question": question,
            "expected_answer": expected,
            "actual_answer": answer,
            "hit_at_10": ret_metrics_10["hit"],
            "hit_at_5": ret_metrics_5["hit"],
            "mrr": ret_metrics_10["mrr"],
            "token_recall": ret_metrics_10["token_recall"],
            "match_rank": ret_metrics_10["match_rank"],
            "requires_table": qa.get("requires_table", False),
            "num_retrieved": len(retrieved_chunks),
        }
        eval_results.append(case_summary)

        # DeepEval test case preparation
        if run_deepeval and GROQ_API_KEY:
            try:
                from deepeval.test_case import LLMTestCase
                retrieval_context = [c["text"] for c in retrieved_chunks]
                deepeval_test_cases.append(
                    LLMTestCase(
                        input=question,
                        actual_output=answer,
                        expected_output=expected,
                        retrieval_context=retrieval_context,
                    )
                )
            except Exception as e:
                logger.debug(f"DeepEval test case creation skipped: {e}")

    # Aggregate metrics
    total = len(eval_results)
    avg_hit_10 = sum(r["hit_at_10"] for r in eval_results) / total if total else 0.0
    avg_hit_5 = sum(r["hit_at_5"] for r in eval_results) / total if total else 0.0
    avg_mrr = sum(r["mrr"] for r in eval_results) / total if total else 0.0
    avg_token_recall = sum(r["token_recall"] for r in eval_results) / total if total else 0.0

    # Sliced by company
    by_company = {}
    for comp in ["AAPL", "MSFT", "TSLA"]:
        comp_cases = [r for r in eval_results if r["company"] == comp]
        if comp_cases:
            by_company[comp] = {
                "count": len(comp_cases),
                "hit_at_10": round(sum(r["hit_at_10"] for r in comp_cases) / len(comp_cases), 4),
                "hit_at_5": round(sum(r["hit_at_5"] for r in comp_cases) / len(comp_cases), 4),
                "mrr": round(sum(r["mrr"] for r in comp_cases) / len(comp_cases), 4),
                "token_recall": round(sum(r["token_recall"] for r in comp_cases) / len(comp_cases), 4),
            }

    # Sliced by category
    by_category = {}
    for cat in ["factual", "numeric", "risk", "comparative", "multi-hop"]:
        cat_cases = [r for r in eval_results if r["category"] == cat]
        if cat_cases:
            by_category[cat] = {
                "count": len(cat_cases),
                "hit_at_10": round(sum(r["hit_at_10"] for r in cat_cases) / len(cat_cases), 4),
                "hit_at_5": round(sum(r["hit_at_5"] for r in cat_cases) / len(cat_cases), 4),
                "mrr": round(sum(r["mrr"] for r in cat_cases) / len(cat_cases), 4),
                "token_recall": round(sum(r["token_recall"] for r in cat_cases) / len(cat_cases), 4),
            }

    # Load baseline for comparison
    baseline_path = RESULTS_DIR / baseline_filename
    baseline_data: Optional[Dict[str, Any]] = None
    deltas: Dict[str, Any] = {}

    if baseline_path.exists():
        try:
            with open(baseline_path, "r", encoding="utf-8") as f:
                baseline_data = json.load(f)

            # Baseline JSON uses "metrics" key with slightly different field names
            b_summary = baseline_data.get("aggregate_summary", baseline_data.get("metrics", {}))
            deltas["overall"] = {
                "hit_at_10": round(avg_hit_10 - b_summary.get("hit_at_10", b_summary.get("hit_rate_at_10", 0.0)), 4),
                "hit_at_5": round(avg_hit_5 - b_summary.get("hit_at_5", b_summary.get("hit_rate_at_5", 0.0)), 4),
                "mrr": round(avg_mrr - b_summary.get("mrr", 0.0), 4),
                "token_recall": round(avg_token_recall - b_summary.get("token_recall", b_summary.get("mean_token_recall", 0.0)), 4),
            }

            # Company deltas
            b_companies = baseline_data.get("by_company", {})
            deltas["by_company"] = {}
            for comp, comp_metrics in by_company.items():
                if comp in b_companies:
                    deltas["by_company"][comp] = {
                        "delta_hit_at_10": round(comp_metrics["hit_at_10"] - b_companies[comp].get("hit_at_10", 0.0), 4),
                        "delta_hit_at_5": round(comp_metrics["hit_at_5"] - b_companies[comp].get("hit_at_5", 0.0), 4),
                        "delta_mrr": round(comp_metrics["mrr"] - b_companies[comp].get("mrr", 0.0), 4),
                        "delta_token_recall": round(comp_metrics["token_recall"] - b_companies[comp].get("token_recall", 0.0), 4),
                    }
        except Exception as e:
            logger.warning(f"Failed to calculate baseline deltas: {e}")

    # DeepEval evaluation if requested
    deepeval_summary = {}
    if run_deepeval and GROQ_API_KEY and deepeval_test_cases:
        logger.info("Executing DeepEval evaluation suite...")
        try:
            from deepeval import evaluate
            metrics_dict = get_deepeval_metrics()
            active_metrics = list(metrics_dict.values())
            res = evaluate(test_cases=deepeval_test_cases, metrics=active_metrics)
            for metric in active_metrics:
                m_name = metric.__class__.__name__
                deepeval_summary[m_name] = {
                    "score": getattr(metric, "score", None),
                    "reason": getattr(metric, "reason", None),
                    "success": getattr(metric, "success", None),
                }
        except Exception as e:
            logger.error(f"DeepEval execution failed: {e}")

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "phase": "phase3_hybrid",
        "pipeline": "TableAwareChunker + HybridRetriever (Dense+BM25+RRF)",
        "collection": "v2_hybrid",
        "golden_dataset": str(golden_path),
        "total_test_cases": total,
        "aggregate_summary": {
            "hit_at_10": round(avg_hit_10, 4),
            "hit_at_5": round(avg_hit_5, 4),
            "mrr": round(avg_mrr, 4),
            "token_recall": round(avg_token_recall, 4),
        },
        "deltas_vs_baseline": deltas,
        "by_company": by_company,
        "by_category": by_category,
        "deepeval_summary": deepeval_summary,
        "test_case_results": eval_results,
    }

    # Save to results
    output_path = RESULTS_DIR / output_filename
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Phase 3 evaluation report saved to {output_path}")

    # Print summary table to stdout / logs
    print("\n" + "=" * 65)
    print("           FINRAG-EVAL LAB -- STAGE 3 HYBRID EVALUATION")
    print("=" * 65)
    print(f"Total Cases:     {total}")
    print(f"Hit@10:          {avg_hit_10:.1%}" + (f"  (D = {deltas.get('overall', {}).get('hit_at_10', 0):+.1%})" if deltas else ""))
    print(f"Hit@5:           {avg_hit_5:.1%}" + (f"  (D = {deltas.get('overall', {}).get('hit_at_5', 0):+.1%})" if deltas else ""))
    print(f"MRR:             {avg_mrr:.4f}" + (f"  (D = {deltas.get('overall', {}).get('mrr', 0):+.4f})" if deltas else ""))
    print(f"Token Recall:    {avg_token_recall:.1%}" + (f"  (D = {deltas.get('overall', {}).get('token_recall', 0):+.1%})" if deltas else ""))
    print("-" * 65)
    print("BY COMPANY:")
    for comp, stats in by_company.items():
        comp_d = deltas.get("by_company", {}).get(comp, {})
        d_str = f" [Hit@5: {stats['hit_at_5']:.1%}, D={comp_d.get('delta_hit_at_5', 0):+.1%}]" if comp_d else ""
        print(f"  {comp:5s} | Hit@10: {stats['hit_at_10']:.1%} | Hit@5: {stats['hit_at_5']:.1%} | MRR: {stats['mrr']:.4f} | Recall: {stats['token_recall']:.1%}{d_str}")
    print("-" * 65)
    print("BY CATEGORY:")
    for cat, stats in by_category.items():
        print(f"  {cat:12s} | Hit@10: {stats['hit_at_10']:.1%} | Hit@5: {stats['hit_at_5']:.1%} | MRR: {stats['mrr']:.4f} | Recall: {stats['token_recall']:.1%}")
    print("=" * 65 + "\n")

    return report


def main():
    parser = argparse.ArgumentParser(description="Run Stage 3 Hybrid RAG Evaluation")
    parser.add_argument("--top-k", type=int, default=10, help="Retrieval top-k (default: 10)")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild of hybrid index")
    parser.add_argument("--run-deepeval", action="store_true", help="Run DeepEval LLM metrics")
    parser.add_argument("--output", type=str, default="phase3_hybrid.json", help="Output file name")
    args = parser.parse_args()

    run_stage3_evaluation(
        top_k=args.top_k,
        output_filename=args.output,
        force_rebuild=args.force_rebuild,
        run_deepeval=args.run_deepeval,
    )


if __name__ == "__main__":
    main()
