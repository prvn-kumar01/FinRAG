"""Unit tests for Phase 8 ops metrics, metric registry, noise floor, and reports."""
import time

from evals.harness.metric_registry import (
    REGISTRY_BY_NAME,
    evaluate_metric_against_registry,
)
from evals.harness.noise_floor import compute_noise_floor, measure_noise_floor
from evals.metrics.ops_metrics import CostTracker, ErrorTracker, LatencyTracker
from evals.reports.report_generator import generate_suite_markdown_report


class TestOpsMetrics:
    def test_latency_cost_and_error_trackers(self):
        lt = LatencyTracker()
        for v in (10.0, 20.0, 30.0, 40.0, 50.0):
            lt.record("retrieve", v)
        with lt.track("generate"):
            time.sleep(0.005)
        pct = lt.percentiles("retrieve")
        assert pct["count"] == 5
        assert pct["p50_ms"] == 30.0
        assert pct["p95_ms"] >= 45.0
        assert lt.percentiles("generate")["count"] == 1

        ct = CostTracker()
        cost = ct.record_tokens(1000, 200)
        assert cost > 0
        cs = ct.summary()
        assert cs["total_queries"] == 1
        assert cs["total_input_tokens"] == 1000

        et = ErrorTracker()
        et.record_success()
        et.record_error("TimeoutError")
        assert et.error_rate == 0.5
        assert et.summary()["error_types"]["TimeoutError"] == 1


class TestMetricRegistryAndNoiseFloor:
    def test_gate_guardrail_info_verdicts(self):
        iso = REGISTRY_BY_NAME["company_isolation"]
        assert evaluate_metric_against_registry(iso, 1.0, 1.0)["status"] == "PASS"
        assert evaluate_metric_against_registry(iso, 0.9, 1.0)["status"] == "BLOCK"

        hit = REGISTRY_BY_NAME["all_hops_hit"]
        assert evaluate_metric_against_registry(hit, 0.74, 0.75)["status"] == "PASS"
        assert evaluate_metric_against_registry(hit, 0.66, 0.75)["status"] == "REVIEW"

        cost = REGISTRY_BY_NAME["cost_per_query_usd"]
        assert evaluate_metric_against_registry(cost, 99.0, 0.001)["status"] == "PASS"

    def test_noise_floor_2_sigma_tolerance(self):
        runs = [
            {"faithfulness": 0.80},
            {"faithfulness": 0.82},
            {"faithfulness": 0.84},
            {"faithfulness": 0.80},
            {"faithfulness": 0.84},
        ]
        nf = compute_noise_floor(runs, sigma_multiplier=2.0)
        assert nf["faithfulness"]["runs"] == 5
        assert nf["faithfulness"]["mean"] == 0.82
        assert nf["faithfulness"]["std_dev"] > 0
        assert nf["faithfulness"]["tolerance"] == round(2.0 * nf["faithfulness"]["std_dev"], 6)

        calls = iter([{"m": 1.0}, {"m": 2.0}, {"m": 3.0}])
        nf2 = measure_noise_floor(lambda: next(calls), num_runs=3)
        assert nf2["m"]["mean"] == 2.0

    def test_markdown_report_generator(self):
        md = generate_suite_markdown_report(
            {
                "verdict": "PASS",
                "mode": "safety_only",
                "exit_code": 0,
                "timestamp": "2026-12-22T12:00:00Z",
                "passed_count": 1,
                "review_count": 0,
                "block_count": 0,
                "checks": [
                    {
                        "name": "company_isolation",
                        "type": "GATE",
                        "value": 1.0,
                        "threshold": 1.0,
                        "baseline": 1.0,
                        "delta": 0.0,
                        "tolerance": 0.0,
                        "direction": "higher_is_better",
                        "status": "PASS",
                    }
                ],
                "ops_summary": {"errors": {"total_requests": 10, "error_count": 0, "error_rate": 0.0}, "cost": {"mean_cost_per_query_usd": 0.0}},
            }
        )
        assert "PASS" in md
        assert "company_isolation" in md
