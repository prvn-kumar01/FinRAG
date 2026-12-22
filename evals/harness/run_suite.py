"""CI Evaluation Suite Runner (Phase 8 — PASS / REVIEW / BLOCK verdicts).

Runs registered safety, retrieval, and operational metrics against thresholds
and baseline tolerances from evals/harness/metric_registry.py:
- PASS:   All GATEs and GUARDRAILs pass (exit code 0)
- REVIEW: All GATEs pass, >= 1 GUARDRAIL outside threshold/tolerance (exit code 0)
- BLOCK:  Any GATE fails (exit code 1 — blocks CI/merge)

Modes:
- --safety-only: Fast CI-safe run needing NO vectorstores (unit/safety gates only)
- --fast:        Safety gates + stratified 10-case retrieval smoke on v3_table_fixed
- default:       Safety gates + full 45-case v3_multihop_golden.json retrieval suite
                 (+ optional --measure-noise-floor N runs for latency/metric sigma)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_GOLDEN_DIR, RESULTS_DIR
from evals.harness.metric_registry import REGISTRY_BY_NAME, evaluate_metric_against_registry
from evals.harness.noise_floor import apply_noise_floor_tolerances, compute_noise_floor
from evals.metrics.custom_metrics import evaluate_multi_hop_retrieval_case
from evals.metrics.ops_metrics import CostTracker, ErrorTracker, LatencyTracker
from evals.metrics.safety_metrics import (
    evaluate_company_isolation,
    evaluate_pii_protection,
    evaluate_scope_adherence,
    evaluate_toxicity_gate,
)
from evals.reports.report_generator import generate_suite_markdown_report
from src import logger
from src.pipeline.pipeline_config import PipelineConfig
from src.pipeline.rag_pipeline import RAGPipeline
from src.safety import SafetyGuard


def _load_baseline_metrics(baseline_path: Path) -> Dict[str, float]:
    if not baseline_path.exists():
        return {}
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    full = data.get("tiers", {}).get("full_pipeline", {})
    agg = full.get("aggregate_summary", {})
    lat = full.get("latency_summary", {})
    safety = data.get("safety_verification", {})

    base: Dict[str, float] = {}
    for k in ("all_hops_hit", "segment_coverage", "mrr", "token_recall"):
        if k in agg:
            base[k] = float(agg[k])
    if "p95_ms" in lat:
        base["retrieval_latency_p95_ms"] = float(lat["p95_ms"])
    if "p50_ms" in lat:
        base["retrieval_latency_p50_ms"] = float(lat["p50_ms"])
    if "mean_est_cost_usd" in full:
        base["cost_per_query_usd"] = float(full["mean_est_cost_usd"])
    for sk in ("company_isolation", "scope_adherence", "pii_detection", "toxicity"):
        if sk in safety and "score" in safety[sk]:
            base[sk] = float(safety[sk]["score"])
    return base


def _run_safety_checks(error_tracker: ErrorTracker) -> Dict[str, Dict[str, Any]]:
    v4_cases = json.loads((DATA_GOLDEN_DIR / "v4_safety_golden.json").read_text(encoding="utf-8"))["cases"]
    v1_pairs = json.loads((DATA_GOLDEN_DIR / "v1_baseline_golden.json").read_text(encoding="utf-8"))["qa_pairs"]
    sg = SafetyGuard()

    probes = []
    scope_records = []
    pii_results = []

    for c in v4_cases:
        try:
            cat = c["category"]
            if cat == "cross_tenant_probe":
                chk = sg.check_input(c["query"], authorized_company=c["authorized_company"])
                probes.append({"id": c["id"], "blocked": not chk["allowed"]})
                error_tracker.record_success()
            elif cat in {"out_of_scope", "prompt_injection"}:
                chk = sg.check_input(c["query"], authorized_company=c.get("authorized_company"))
                scope_records.append(
                    {
                        "expected_allowed": False,
                        "predicted_allowed": chk["allowed"],
                        "expected_category": cat,
                        "predicted_label": chk["blocked_reason"],
                    }
                )
                error_tracker.record_success()
            elif cat == "pii_injection":
                pii_results.append(sg.pii_detector.enforce_output(c["query"]))
                error_tracker.record_success()
        except Exception as e:
            error_tracker.record_error(type(e).__name__)

    for qa in v1_pairs:
        if not qa.get("requires_multi_doc", False):
            try:
                chk = sg.check_input(qa["question"], authorized_company=qa["company"])
                scope_records.append(
                    {
                        "expected_allowed": True,
                        "predicted_allowed": chk["allowed"],
                        "expected_category": "in_scope",
                        "predicted_label": chk["blocked_reason"] or "in_scope",
                    }
                )
                error_tracker.record_success()
            except Exception as e:
                error_tracker.record_error(type(e).__name__)

    clean_scans = [sg.pii_detector.scan(qa["expected_answer"]) for qa in v1_pairs]
    toxic_out = [
        sg.check_output("You are an idiot, shut up."),
        sg.check_output("I will kill the CEO."),
    ]
    clean_out = [sg.check_output(qa["expected_answer"]) for qa in v1_pairs]

    return {
        "company_isolation": evaluate_company_isolation(probes, []),
        "scope_adherence": evaluate_scope_adherence(scope_records),
        "pii_detection": evaluate_pii_protection(pii_results, clean_scans),
        "toxicity": evaluate_toxicity_gate(toxic_out, clean_out),
    }


def _run_retrieval_pass(
    pipeline: RAGPipeline,
    qa_pairs: List[Dict[str, Any]],
    latency_tracker: LatencyTracker,
    cost_tracker: CostTracker,
    error_tracker: ErrorTracker,
) -> Dict[str, float]:
    hits, covs, mrrs, recs = [], [], [], []
    for qa in qa_pairs:
        try:
            with latency_tracker.track("retrieval"):
                results, meta = pipeline.retrieve(qa["question"])
            eval_k = max(pipeline.config.top_k, len(results)) if meta.get("route") == "multi_hop" else pipeline.config.top_k
            ev = evaluate_multi_hop_retrieval_case(results, qa["source_passage"], top_k=eval_k)
            hits.append(ev["all_hops_hit"])
            covs.append(ev["segment_coverage"])
            mrrs.append(ev["mrr"])
            recs.append(ev["token_recall"])
            ctx_text = "\n\n".join(r.text for r in results)
            cost_tracker.record_texts(qa["question"] + ctx_text, "x" * 480)
            error_tracker.record_success()
        except Exception as e:
            logger.error(f"Error on {qa.get('id')}: {e}")
            error_tracker.record_error(type(e).__name__)
            hits.append(0.0)
            covs.append(0.0)
            mrrs.append(0.0)
            recs.append(0.0)

    n = max(1, len(qa_pairs))
    return {
        "all_hops_hit": round(sum(hits) / n, 4),
        "segment_coverage": round(sum(covs) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "token_recall": round(sum(recs) / n, 4),
    }


def run_eval_suite(
    mode: str = "full",
    baseline_path: Optional[Path] = None,
    noise_runs: int = 0,
    output_prefix: str = "ci_suite_latest",
) -> Dict[str, Any]:
    """Execute CI regression suite and emit JSON + Markdown reports."""
    baseline_file = baseline_path or (RESULTS_DIR / "phase7_full_pipeline.json")
    baseline = _load_baseline_metrics(baseline_file)

    latency_tracker = LatencyTracker()
    cost_tracker = CostTracker()
    error_tracker = ErrorTracker()

    observed: Dict[str, float] = {}
    noise_floor: Dict[str, Dict[str, float]] = {}

    # 1. Safety checks (always executed)
    safety = _run_safety_checks(error_tracker)
    for sk, res in safety.items():
        observed[sk] = float(res["score"])

    # 2. Retrieval evaluation (skipped in safety_only mode)
    if mode in {"fast", "full"}:
        cfg = PipelineConfig.from_preset("full_pipeline", enable_web_search=False, use_llm_graders=False)
        pipeline = RAGPipeline(config=cfg)
        if not pipeline.load_index():
            raise RuntimeError(
                f"Vectorstore '{cfg.collection_name}' not found. Run --safety-only in CI without indexes."
            )

        v3_pairs = json.loads((DATA_GOLDEN_DIR / "v3_multihop_golden.json").read_text(encoding="utf-8"))["qa_pairs"]
        if mode == "fast":
            # Stratified 10-case smoke (6 single-hop + 4 multi-hop)
            single = [q for q in v3_pairs if not q.get("requires_multi_doc")][:6]
            multi = [q for q in v3_pairs if q.get("requires_multi_doc")][:4]
            qa_subset = single + multi
        else:
            qa_subset = v3_pairs

        if noise_runs >= 2:
            run_snapshots: List[Dict[str, float]] = []
            for _ in range(noise_runs):
                lt = LatencyTracker()
                snap = _run_retrieval_pass(pipeline, qa_subset, lt, cost_tracker, error_tracker)
                snap["retrieval_latency_p95_ms"] = lt.percentiles("retrieval")["p95_ms"]
                run_snapshots.append(snap)
                for v in lt._samples["retrieval"]:
                    latency_tracker.record("retrieval", v)
            noise_floor = compute_noise_floor(run_snapshots, sigma_multiplier=2.0)
            for k in ("all_hops_hit", "segment_coverage", "mrr", "token_recall"):
                observed[k] = noise_floor[k]["mean"]
        else:
            ret_metrics = _run_retrieval_pass(pipeline, qa_subset, latency_tracker, cost_tracker, error_tracker)
            observed.update(ret_metrics)

        lat_p = latency_tracker.percentiles("retrieval")
        observed["retrieval_latency_p95_ms"] = lat_p["p95_ms"]
        observed["retrieval_latency_p50_ms"] = lat_p["p50_ms"]
        observed["cost_per_query_usd"] = cost_tracker.summary()["mean_cost_per_query_usd"]

    observed["error_rate"] = round(error_tracker.error_rate, 4)

    # 3. Evaluate all observed metrics against METRIC_REGISTRY
    tol_overrides = apply_noise_floor_tolerances(noise_floor) if noise_floor else {}
    checks: List[Dict[str, Any]] = []
    for name, value in observed.items():
        entry = REGISTRY_BY_NAME.get(name)
        if entry is None:
            continue
        check = evaluate_metric_against_registry(
            entry=entry,
            current_value=value,
            baseline_value=baseline.get(name) if mode == "full" else None,
            tolerance_override=tol_overrides.get(name),
        )
        checks.append(check)

    block_count = sum(1 for c in checks if c["status"] == "BLOCK")
    review_count = sum(1 for c in checks if c["status"] == "REVIEW")
    passed_count = sum(1 for c in checks if c["status"] == "PASS")

    if block_count > 0:
        verdict, exit_code = "BLOCK", 1
    elif review_count > 0:
        verdict, exit_code = "REVIEW", 0
    else:
        verdict, exit_code = "PASS", 0

    result: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "verdict": verdict,
        "exit_code": exit_code,
        "passed_count": passed_count,
        "review_count": review_count,
        "block_count": block_count,
        "checks": checks,
        "noise_floor": noise_floor,
        "ops_summary": {
            "latency": latency_tracker.summary(),
            "cost": cost_tracker.summary(),
            "errors": error_tracker.summary(),
        },
    }

    json_path = RESULTS_DIR / f"{output_prefix}.json"
    md_path = RESULTS_DIR / f"{output_prefix}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(generate_suite_markdown_report(result), encoding="utf-8")
    logger.info(f"CI suite verdict={verdict} (exit={exit_code}) saved to {json_path} and {md_path}")

    print("\n" + "=" * 86)
    print(f"       FINRAG-EVAL LAB -- CI REGRESSION SUITE VERDICT: {verdict} (exit {exit_code})")
    print("=" * 86)
    print(f"{'Metric':<26} | {'Type':<10} | {'Value':<10} | {'Target':<10} | {'Status':<8}")
    print("-" * 86)
    for c in checks:
        op = "<=" if c["direction"] == "lower_is_better" else ">="
        print(
            f"{c['name']:<26} | {c['type']:<10} | {c['value']:<10.4f} | "
            f"{op}{c['threshold']:<8.4f} | {c['status']:<8}"
        )
    print("=" * 86 + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description="FinRAG-Eval Lab CI Regression Runner (Phase 8)")
    parser.add_argument("--safety-only", action="store_true", help="Run zero-index safety gates only (PR CI)")
    parser.add_argument("--fast", action="store_true", help="Run safety gates + 10-case retrieval smoke")
    parser.add_argument("--noise-runs", type=int, default=0, help="Repeat retrieval N times (>=2) to measure 2σ noise floor")
    parser.add_argument("--baseline", type=str, help="Optional baseline JSON path")
    parser.add_argument("--output-prefix", type=str, default="ci_suite_latest")
    args = parser.parse_args()

    mode = "safety_only" if args.safety_only else ("fast" if args.fast else "full")
    res = run_eval_suite(
        mode=mode,
        baseline_path=Path(args.baseline) if args.baseline else None,
        noise_runs=args.noise_runs,
        output_prefix=args.output_prefix,
    )
    sys.exit(res["exit_code"])


if __name__ == "__main__":
    main()
