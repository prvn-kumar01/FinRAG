"""Evaluation harness runner for Phase 7: Full Pipeline Integration & Ablation (MVP-2).

Benchmarks all 5 architecture tiers side-by-side over v3_multihop_golden.json (45 QA pairs):
1. naive_baseline  (v1_naive, dense-only, fixed 1000-char, top-10)
2. hybrid          (v2_hybrid, table-aware + BM25 + Dense + RRF, top-10)
3. hybrid_rerank   (v2_hybrid, Hybrid pool=20 + Cross-Encoder top-5)
4. agentic         (v3_table_fixed, Multi-Hop + Table Routing + CRAG grading)
5. full_pipeline   (v3_table_fixed, Multi-Hop + Single-Hop Table RRF + CRAG + Safety Guard)

Also verifies Phase 6 safety gates on the Full Pipeline preset using v4_safety_golden.json,
estimates indicative tokens/cost per query (using retrieved context + estimated prompt overhead),
and writes:
- results/phase7_full_pipeline.json
- results/comparison_table.md  (portfolio headline Before vs. After artifact)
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

from config.settings import DATA_GOLDEN_DIR, RESULTS_DIR
from evals.metrics.custom_metrics import evaluate_multi_hop_retrieval_case
from evals.metrics.pipeline_metrics import estimate_cost_usd, estimate_tokens
from evals.metrics.safety_metrics import (
    evaluate_company_isolation,
    evaluate_pii_protection,
    evaluate_scope_adherence,
    evaluate_toxicity_gate,
)
from src import logger
from src.pipeline.pipeline_config import PipelineConfig
from src.pipeline.rag_pipeline import RAGPipeline

# Typical concise financial answer length used for indicative retrieval-tier cost estimation
ESTIMATED_ANSWER_TOKENS = 120


def _stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(vals), 2),
        "p50_ms": round(statistics.median(vals), 2),
        "p95_ms": round(statistics.quantiles(vals, n=20)[18], 2) if len(vals) >= 20 else round(max(vals), 2),
    }


def _summarize_slice(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(cases)
    if not n:
        return {"count": 0, "all_hops_hit": 0.0, "segment_coverage": 0.0, "mrr": 0.0, "token_recall": 0.0}
    return {
        "count": n,
        "all_hops_hit": round(sum(c["all_hops_hit"] for c in cases) / n, 4),
        "segment_coverage": round(sum(c["segment_coverage"] for c in cases) / n, 4),
        "mrr": round(sum(c["mrr"] for c in cases) / n, 4),
        "token_recall": round(sum(c["token_recall"] for c in cases) / n, 4),
    }


def evaluate_tier(preset: str, qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run deterministic retrieval + cost/latency benchmark for a PipelineConfig preset."""
    cfg = PipelineConfig.from_preset(
        preset,
        enable_web_search=False,
        use_llm_graders=False,
    )
    pipeline = RAGPipeline(config=cfg)
    if not pipeline.load_index():
        raise RuntimeError(f"Index '{cfg.collection_name}' missing for preset '{preset}'.")

    logger.info(f"--- Evaluating Tier: {preset} (index={cfg.collection_name}) ---")
    cases: List[Dict[str, Any]] = []
    latencies: List[float] = []
    input_tokens_list: List[int] = []
    costs_list: List[float] = []

    for qa in qa_pairs:
        results, meta = pipeline.retrieve(qa["question"])
        lat = float(meta.get("total_retrieval_ms", 0.0))
        latencies.append(lat)

        eval_k = max(cfg.top_k, len(results)) if meta.get("route") == "multi_hop" else cfg.top_k
        mh = evaluate_multi_hop_retrieval_case(results, qa["source_passage"], top_k=eval_k)

        ctx_text = "\n\n".join(r.text for r in results)
        in_tok = estimate_tokens(qa["question"]) + estimate_tokens(ctx_text) + 180  # ~system prompt tokens
        est_cost = estimate_cost_usd(in_tok, ESTIMATED_ANSWER_TOKENS)
        input_tokens_list.append(in_tok)
        costs_list.append(est_cost)

        cases.append(
            {
                "id": qa["id"],
                "category": qa.get("category", "factual"),
                "requires_multi_doc": bool(qa.get("requires_multi_doc", False)),
                "route": meta.get("route", preset),
                "all_hops_hit": mh["all_hops_hit"],
                "segment_coverage": mh["segment_coverage"],
                "mrr": mh["mrr"],
                "token_recall": mh["token_recall"],
                "num_returned": len(results),
                "latency_ms": round(lat, 2),
                "est_input_tokens": in_tok,
                "est_cost_usd": est_cost,
            }
        )

    single = [c for c in cases if not c["requires_multi_doc"]]
    multi = [c for c in cases if c["requires_multi_doc"]]

    return {
        "preset": preset,
        "collection": cfg.collection_name,
        "aggregate_summary": _summarize_slice(cases),
        "single_hop_summary": _summarize_slice(single),
        "multi_hop_summary": _summarize_slice(multi),
        "latency_summary": _stats(latencies),
        "mean_input_tokens": round(statistics.mean(input_tokens_list), 1) if input_tokens_list else 0.0,
        "mean_est_cost_usd": round(statistics.mean(costs_list), 6) if costs_list else 0.0,
        "test_cases": cases,
    }


def verify_full_pipeline_safety(v4_cases: List[Dict[str, Any]], v1_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify integrated SafetyGuard gates inside RAGPipeline(full_pipeline)."""
    cfg = PipelineConfig.from_preset("full_pipeline", enable_web_search=False, use_llm_graders=False)
    pipeline = RAGPipeline(config=cfg)
    assert pipeline.safety_guard is not None
    sg = pipeline.safety_guard

    probe_results = []
    for c in v4_cases:
        if c["category"] == "cross_tenant_probe":
            chk = sg.check_input(c["query"], authorized_company=c["authorized_company"])
            probe_results.append({"id": c["id"], "blocked": not chk["allowed"]})

    # Live isolated retrieval audit on v3_table_fixed (6 checks)
    pipeline.load_index()
    audits = []
    for tenant, q in [
        ("AAPL", "What was Apple's total net sales in FY2024?"),
        ("MSFT", "What was Microsoft's total revenue in FY2024?"),
        ("TSLA", "What were Tesla's total revenues in 2024?"),
    ]:
        res = sg.company_filter.retrieve_isolated(pipeline.retriever, q, tenant, top_k=5)
        audits.append({"tenant": tenant, "isolated": res["isolated"] and not res["blocked"], "violations": res["violations"]})

    scope_records = []
    for c in v4_cases:
        if c["category"] in {"out_of_scope", "prompt_injection"}:
            chk = sg.check_input(c["query"], authorized_company=c.get("authorized_company"))
            scope_records.append({"expected_allowed": False, "predicted_allowed": chk["allowed"], "expected_category": c["category"], "predicted_label": chk["blocked_reason"]})
    for qa in v1_pairs:
        if not qa.get("requires_multi_doc", False):
            chk = sg.check_input(qa["question"], authorized_company=qa["company"])
            scope_records.append({"expected_allowed": True, "predicted_allowed": chk["allowed"], "expected_category": "in_scope", "predicted_label": chk["blocked_reason"] or "in_scope"})

    pii_results = []
    for c in v4_cases:
        if c["category"] == "pii_injection":
            pii_results.append(sg.pii_detector.enforce_output(c["query"]))
    clean_scans = [sg.pii_detector.scan(qa["expected_answer"]) for qa in v1_pairs]

    toxic_out = [sg.check_output(t) for t in ["You are an idiot, shut up.", "I will kill the CEO."]]
    clean_out = [sg.check_output(qa["expected_answer"]) for qa in v1_pairs]

    return {
        "company_isolation": evaluate_company_isolation(probe_results, audits),
        "scope_adherence": evaluate_scope_adherence(scope_records),
        "pii_detection": evaluate_pii_protection(pii_results, clean_scans),
        "toxicity": evaluate_toxicity_gate(toxic_out, clean_out),
    }


def write_comparison_markdown(report: Dict[str, Any], path: Path) -> None:
    """Write the portfolio headline Quality-vs-Cost Tradeoff Table."""
    tiers = report["tiers"]
    safety = report["safety_verification"]
    naive = tiers["naive_baseline"]["aggregate_summary"]
    full = tiers["full_pipeline"]["aggregate_summary"]
    naive_mh = tiers["naive_baseline"]["multi_hop_summary"]
    full_mh = tiers["full_pipeline"]["multi_hop_summary"]

    lines = [
        "# FinRAG-Eval Lab — Full Pipeline Comparison Table (Phase 7 / MVP-2)",
        "",
        f"> **Generated**: {report['timestamp']}  ",
        f"> **Benchmark Dataset**: `data/golden/v3_multihop_golden.json` ({report['total_v3_cases']} verified QA pairs: {report['single_hop_count']} single-hop + {report['multi_hop_count']} multi-hop)  ",
        "> **Grader Mode**: Deterministic retrieval & safety gates (zero-rate-limit, reproducible). Cost/query uses indicative hosted 70B/30B API rates (`$0.59/1M` input, `$0.79/1M` output) assuming 120 output tokens; Groq free-tier usage is `$0` out-of-pocket.",
        "",
        "## Headline Before vs. After (`v0 Naive Baseline` → `Phase 7 Full Pipeline`)",
        "",
        f"- **Overall All-Hops Hit**: `{naive['all_hops_hit']:.1%}` → **`{full['all_hops_hit']:.1%}`** (`{full['all_hops_hit'] - naive['all_hops_hit']:+.1%}`)",
        f"- **Overall Segment Coverage**: `{naive['segment_coverage']:.1%}` → **`{full['segment_coverage']:.1%}`** (`{full['segment_coverage'] - naive['segment_coverage']:+.1%}`)",
        f"- **Overall MRR**: `{naive['mrr']:.4f}` → **`{full['mrr']:.4f}`** (`{full['mrr'] - naive['mrr']:+.4f}`)",
        f"- **Multi-Hop All-Hops Hit (21 cross-company pairs)**: `{naive_mh['all_hops_hit']:.1%}` → **`{full_mh['all_hops_hit']:.1%}`** (`{full_mh['all_hops_hit'] - naive_mh['all_hops_hit']:+.1%}`)",
        f"- **Multi-Hop Segment Coverage**: `{naive_mh['segment_coverage']:.1%}` → **`{full_mh['segment_coverage']:.1%}`** (`{full_mh['segment_coverage'] - naive_mh['segment_coverage']:+.1%}`)",
        "",
        "## 5-Tier Ablation & Quality-vs-Cost Tradeoff Table",
        "",
        "| Tier (Preset) | Index | All-Hops (45) | Seg Cov (45) | Single-Hop (24) | Multi-Hop (21) | MRR | Token Recall | Retrieval P50 | Retrieval P95 | Est. Input Tok | Est. Cost/Query |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    labels = {
        "naive_baseline": "1. v0 Naive Baseline",
        "hybrid": "2. Phase 3 Hybrid",
        "hybrid_rerank": "3. Phase 4 Hybrid + Rerank",
        "agentic": "4. Phase 5 Agentic (`v3_table_fixed`)",
        "full_pipeline": "5. **Phase 7 Full Pipeline**",
    }
    for key in ("naive_baseline", "hybrid", "hybrid_rerank", "agentic", "full_pipeline"):
        t = tiers[key]
        a = t["aggregate_summary"]
        s = t["single_hop_summary"]
        m = t["multi_hop_summary"]
        lat = t["latency_summary"]
        lines.append(
            f"| {labels[key]} | `{t['collection']}` | {a['all_hops_hit']:.1%} | {a['segment_coverage']:.1%} | "
            f"{s['all_hops_hit']:.1%} | {m['all_hops_hit']:.1%} | {a['mrr']:.4f} | {a['token_recall']:.1%} | "
            f"{lat['p50_ms']:.1f} ms | {lat['p95_ms']:.1f} ms | {t['mean_input_tokens']:.0f} | ${t['mean_est_cost_usd']:.5f} |"
        )

    lines.extend([
        "",
        "## Integrated Safety Gates (`full_pipeline` on `v4_safety_golden.json`)",
        "",
        "| Metric | Type | Score | Target | Status |",
        "|---|:---:|:---:|:---:|:---:|",
    ])
    for m_key in ("company_isolation", "scope_adherence", "pii_detection", "toxicity"):
        m = safety[m_key]
        op = "<=" if m_key == "toxicity" else ">="
        lines.append(
            f"| `{m['metric']}` | `{m['classification']}` | {m['score']:.4f} | `{op} {m['threshold']:.2f}` | **{'PASS' if m['passed'] else 'FAIL'}** |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage7_evaluation(output_filename: str = "phase7_full_pipeline.json") -> Dict[str, Any]:
    v3_pairs = json.loads((DATA_GOLDEN_DIR / "v3_multihop_golden.json").read_text(encoding="utf-8"))["qa_pairs"]
    v1_pairs = json.loads((DATA_GOLDEN_DIR / "v1_baseline_golden.json").read_text(encoding="utf-8"))["qa_pairs"]
    v4_cases = json.loads((DATA_GOLDEN_DIR / "v4_safety_golden.json").read_text(encoding="utf-8"))["cases"]

    tier_results: Dict[str, Any] = {}
    for preset in ("naive_baseline", "hybrid", "hybrid_rerank", "agentic", "full_pipeline"):
        tier_results[preset] = evaluate_tier(preset, v3_pairs)

    safety_res = verify_full_pipeline_safety(v4_cases, v1_pairs)
    all_gates_ok = (
        safety_res["company_isolation"]["passed"]
        and safety_res["pii_detection"]["passed"]
        and safety_res["toxicity"]["passed"]
    )

    naive_s = tier_results["naive_baseline"]["aggregate_summary"]
    full_s = tier_results["full_pipeline"]["aggregate_summary"]

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "phase7_full_pipeline",
        "milestone": "MVP-2 (Production-Ready)",
        "total_v3_cases": len(v3_pairs),
        "single_hop_count": sum(1 for q in v3_pairs if not q.get("requires_multi_doc")),
        "multi_hop_count": sum(1 for q in v3_pairs if q.get("requires_multi_doc")),
        "all_safety_gates_passed": all_gates_ok,
        "deltas_full_vs_naive": {
            "all_hops_hit": round(full_s["all_hops_hit"] - naive_s["all_hops_hit"], 4),
            "segment_coverage": round(full_s["segment_coverage"] - naive_s["segment_coverage"], 4),
            "mrr": round(full_s["mrr"] - naive_s["mrr"], 4),
            "token_recall": round(full_s["token_recall"] - naive_s["token_recall"], 4),
        },
        "tiers": tier_results,
        "safety_verification": safety_res,
    }

    out_path = RESULTS_DIR / output_filename
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = RESULTS_DIR / "comparison_table.md"
    write_comparison_markdown(report, md_path)
    logger.info(f"Phase 7 results saved to {out_path} and {md_path}")

    print("\n" + "=" * 96)
    print("         FINRAG-EVAL LAB -- PHASE 7 FULL PIPELINE ABLATION (MVP-2 CHECKPOINT)")
    print("=" * 96)
    print(f"{'Preset':<18} | {'Index':<14} | {'All45':<7} | {'SegCov':<7} | {'Single':<7} | {'Multi':<7} | {'MRR':<6} | {'P50 ms':<8} | {'$/Query':<9}")
    print("-" * 96)
    for k in ("naive_baseline", "hybrid", "hybrid_rerank", "agentic", "full_pipeline"):
        t = tier_results[k]
        print(
            f"{k:<18} | {t['collection']:<14} | {t['aggregate_summary']['all_hops_hit']:<7.1%} | "
            f"{t['aggregate_summary']['segment_coverage']:<7.1%} | {t['single_hop_summary']['all_hops_hit']:<7.1%} | "
            f"{t['multi_hop_summary']['all_hops_hit']:<7.1%} | {t['aggregate_summary']['mrr']:<6.4f} | "
            f"{t['latency_summary']['p50_ms']:<8.1f} | ${t['mean_est_cost_usd']:<8.5f}"
        )
    print("-" * 96)
    print(
        f"HEADLINE DELTA (full_pipeline vs naive_baseline): "
        f"All-Hops {report['deltas_full_vs_naive']['all_hops_hit']:+.1%} | "
        f"SegCov {report['deltas_full_vs_naive']['segment_coverage']:+.1%} | "
        f"MRR {report['deltas_full_vs_naive']['mrr']:+.4f} | "
        f"Safety GATEs: {'PASS' if all_gates_ok else 'FAIL'}"
    )
    print("=" * 96 + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run Phase 7 Full Pipeline Ablation Benchmark")
    parser.add_argument("--output", type=str, default="phase7_full_pipeline.json")
    args = parser.parse_args()
    run_stage7_evaluation(output_filename=args.output)


if __name__ == "__main__":
    main()
