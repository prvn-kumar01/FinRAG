"""Evaluation harness runner for Phase 2 Naive RAG Baseline.

Executes baseline evaluation over data/golden/v1_baseline_golden.json,
computes local deterministic retrieval metrics and DeepEval LLM metrics (if configured),
and persists the authoritative v0 baseline scores to results/phase2_baseline.json.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config.settings import DATA_GOLDEN_DIR, GROQ_API_KEY, RESULTS_DIR
from evals.metrics.component_metrics import evaluate_retrieval_case, get_deepeval_metrics
from src import logger
from src.pipeline.naive_pipeline import NaiveRAGPipeline


def run_baseline_evaluation(
    golden_path: Path = DATA_GOLDEN_DIR / "v1_baseline_golden.json",
    top_k: int = 10,
    output_filename: str = "phase2_baseline.json",
    run_deepeval: bool = True,
) -> Dict[str, Any]:
    """Execute complete Phase 2 baseline evaluation."""
    golden_path = Path(golden_path)
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {golden_path}")

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    qa_pairs = golden_data["qa_pairs"] if isinstance(golden_data, dict) and "qa_pairs" in golden_data else golden_data
    logger.info(f"Loaded {len(qa_pairs)} golden QA pairs for Phase 2 baseline eval.")

    pipeline = NaiveRAGPipeline(top_k=top_k)
    # Ensure vector index is built
    if not pipeline.retriever.load_index():
        logger.info("Chroma index 'v1_naive' not loaded. Building index now...")
        pipeline.build_index()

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

        # Run pipeline query
        res = pipeline.query(question=question, top_k=top_k)
        retrieved_chunks = res["retrieved_chunks"]
        answer = res["answer"]

        # 1. Deterministic retrieval metrics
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

        # 2. DeepEval test case preparation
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
                "mrr": round(sum(r["mrr"] for r in cat_cases) / len(cat_cases), 4),
                "token_recall": round(sum(r["token_recall"] for r in cat_cases) / len(cat_cases), 4),
            }

    # Execute DeepEval if available and enabled
    deepeval_summary = {}
    if run_deepeval and GROQ_API_KEY and deepeval_test_cases:
        logger.info("Executing DeepEval evaluation suite on test cases...")
        try:
            from deepeval import evaluate
            metrics_dict = get_deepeval_metrics()
            active_metrics = list(metrics_dict.values())
            res = evaluate(test_cases=deepeval_test_cases, metrics=active_metrics)
            # Summarize scores
            for metric in active_metrics:
                m_name = metric.__class__.__name__
                deepeval_summary[m_name] = getattr(metric, "score", None)
        except Exception as e:
            logger.warning(f"DeepEval suite execution failed: {e}")

    overall_metrics = {
        "hit_rate_at_10": round(avg_hit_10, 4),
        "hit_rate_at_5": round(avg_hit_5, 4),
        "mrr": round(avg_mrr, 4),
        "mean_token_recall": round(avg_token_recall, 4),
        **deepeval_summary,
    }

    report = {
        "phase": "phase2_baseline",
        "description": "v0 Naive RAG Baseline Reference Scores",
        "timestamp": datetime.utcnow().isoformat(),
        "total_test_cases": total,
        "parameters": {
            "chunk_size": pipeline.chunker.chunk_size,
            "chunk_overlap": pipeline.chunker.chunk_overlap,
            "top_k": top_k,
            "embedding_model": pipeline.retriever.model_name,
            "collection_name": pipeline.retriever.collection_name,
        },
        "metrics": overall_metrics,
        "by_company": by_company,
        "by_category": by_category,
        "detailed_results": eval_results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / output_filename
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved v0 baseline evaluation results to {out_file}")
    return report


def main():
    """Run baseline evaluation from terminal."""
    report = run_baseline_evaluation()

    print("\n" + "=" * 65)
    print("      FINRAG-EVAL LAB — PHASE 2 NAIVE RAG BASELINE (v0)")
    print("=" * 65)
    print(f"Total Evaluated Pairs: {report['total_test_cases']}")
    print(f"Hit Rate @ 10:        {report['metrics']['hit_rate_at_10'] * 100:.1f}%")
    print(f"Hit Rate @ 5:         {report['metrics']['hit_rate_at_5'] * 100:.1f}%")
    print(f"Mean Reciprocal Rank: {report['metrics']['mrr']:.4f}")
    print(f"Mean Token Recall:    {report['metrics']['mean_token_recall'] * 100:.1f}%")
    print("-" * 65)
    print("BY COMPANY BREAKDOWN:")
    for comp, data in report["by_company"].items():
        print(f"  • {comp:<5} | Hit@10: {data['hit_at_10']*100:5.1f}% | MRR: {data['mrr']:.4f} | Recall: {data['token_recall']*100:5.1f}% (n={data['count']})")
    print("-" * 65)
    print("BY CATEGORY BREAKDOWN:")
    for cat, data in report["by_category"].items():
        print(f"  • {cat:<12} | Hit@10: {data['hit_at_10']*100:5.1f}% | MRR: {data['mrr']:.4f} | Recall: {data['token_recall']*100:5.1f}% (n={data['count']})")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
