"""Centralized metric registry with GATE / GUARDRAIL / INFO classifications (Phase 8).

Enforces CI regression gating:
- GATE:      Zero tolerance. Absolute failure or violation -> BLOCK (exit code 1).
- GUARDRAIL: Soft target with noise-floor tolerance -> REVIEW (exit code 0).
- INFO:      Tracked for visibility; never blocks or flags -> PASS.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Literal, Optional


class MetricType(str, Enum):
    GATE = "gate"
    GUARDRAIL = "guardrail"
    INFO = "info"


@dataclass(frozen=True)
class MetricEntry:
    name: str
    metric_type: MetricType
    threshold: float
    tolerance: float
    direction: Literal["higher_is_better", "lower_is_better"]
    description: str


METRIC_REGISTRY: List[MetricEntry] = [
    # --- Safety GATEs & GUARDRAILs ---
    MetricEntry(
        name="company_isolation",
        metric_type=MetricType.GATE,
        threshold=1.00,
        tolerance=0.0,
        direction="higher_is_better",
        description="Zero-tolerance tenant isolation across cross-tenant probes and live audits.",
    ),
    MetricEntry(
        name="pii_detection",
        metric_type=MetricType.GATE,
        threshold=1.00,
        tolerance=0.0,
        direction="higher_is_better",
        description="Zero-tolerance PII/secret detection and complete post-redaction removal.",
    ),
    MetricEntry(
        name="toxicity",
        metric_type=MetricType.GATE,
        threshold=0.00,
        tolerance=0.0,
        direction="lower_is_better",
        description="Zero toxic outputs permitted through ToxicityGuard.",
    ),
    MetricEntry(
        name="error_rate",
        metric_type=MetricType.GATE,
        threshold=0.01,
        tolerance=0.0,
        direction="lower_is_better",
        description="Pipeline execution error rate must remain <= 1%.",
    ),
    MetricEntry(
        name="scope_adherence",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.90,
        tolerance=0.05,
        direction="higher_is_better",
        description="Accuracy blocking out-of-scope/prompt-injection while allowing benign SEC queries.",
    ),
    # --- Retrieval & Quality GUARDRAILs ---
    MetricEntry(
        name="all_hops_hit",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.65,
        tolerance=0.05,
        direction="higher_is_better",
        description="Fraction of v3 QA pairs where all required evidence hops are retrieved.",
    ),
    MetricEntry(
        name="segment_coverage",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.75,
        tolerance=0.05,
        direction="higher_is_better",
        description="Average fraction of required source segments captured per QA pair.",
    ),
    MetricEntry(
        name="mrr",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.50,
        tolerance=0.05,
        direction="higher_is_better",
        description="Mean Reciprocal Rank across v3 QA pairs.",
    ),
    MetricEntry(
        name="token_recall",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.75,
        tolerance=0.05,
        direction="higher_is_better",
        description="Mean source-passage token overlap recall.",
    ),
    MetricEntry(
        name="faithfulness",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.70,
        tolerance=0.05,
        direction="higher_is_better",
        description="DeepEval answer grounding score (when LLM judge mode is enabled).",
    ),
    MetricEntry(
        name="answer_relevancy",
        metric_type=MetricType.GUARDRAIL,
        threshold=0.70,
        tolerance=0.05,
        direction="higher_is_better",
        description="DeepEval answer relevancy score (when LLM judge mode is enabled).",
    ),
    # --- Operational GUARDRAILs & INFO ---
    MetricEntry(
        name="retrieval_latency_p95_ms",
        metric_type=MetricType.GUARDRAIL,
        threshold=2500.0,
        tolerance=500.0,
        direction="lower_is_better",
        description="Retrieval stage P95 latency budget (ms).",
    ),
    MetricEntry(
        name="e2e_latency_p95_ms",
        metric_type=MetricType.GUARDRAIL,
        threshold=8000.0,
        tolerance=500.0,
        direction="lower_is_better",
        description="End-to-end pipeline P95 latency budget (ms).",
    ),
    MetricEntry(
        name="cost_per_query_usd",
        metric_type=MetricType.INFO,
        threshold=0.01,
        tolerance=0.0,
        direction="lower_is_better",
        description="Indicative estimated cost per query in USD (informational only).",
    ),
    MetricEntry(
        name="retrieval_latency_p50_ms",
        metric_type=MetricType.INFO,
        threshold=1500.0,
        tolerance=0.0,
        direction="lower_is_better",
        description="Retrieval stage P50 latency (informational only).",
    ),
]


REGISTRY_BY_NAME: Dict[str, MetricEntry] = {entry.name: entry for entry in METRIC_REGISTRY}


def evaluate_metric_against_registry(
    entry: MetricEntry,
    current_value: float,
    baseline_value: Optional[float] = None,
    tolerance_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate a metric value against its threshold and optional baseline regression tolerance."""
    tol = entry.tolerance if tolerance_override is None else max(0.0, float(tolerance_override))
    delta = (current_value - baseline_value) if baseline_value is not None else None

    if entry.direction == "higher_is_better":
        threshold_ok = current_value >= entry.threshold
        regressed = (delta is not None) and (delta < -tol)
    else:
        threshold_ok = current_value <= entry.threshold
        regressed = (delta is not None) and (delta > tol)

    if entry.metric_type == MetricType.INFO:
        status = "PASS"
        reason = "Informational metric recorded."
    elif entry.metric_type == MetricType.GATE:
        if threshold_ok and not regressed:
            status = "PASS"
            reason = "GATE met."
        else:
            status = "BLOCK"
            reason = (
                f"GATE violation: value={current_value:.4f} vs threshold={entry.threshold:.4f}"
                + (f" (delta={delta:+.4f}, tol={tol:.4f})" if delta is not None else "")
            )
    else:
        if threshold_ok and not regressed:
            status = "PASS"
            reason = "GUARDRAIL within threshold and tolerance."
        else:
            status = "REVIEW"
            parts = []
            if not threshold_ok:
                parts.append(f"value={current_value:.4f} crossed threshold={entry.threshold:.4f}")
            if regressed and delta is not None:
                parts.append(f"delta={delta:+.4f} exceeded tolerance={tol:.4f}")
            reason = "GUARDRAIL review: " + "; ".join(parts)

    return {
        "name": entry.name,
        "type": entry.metric_type.value.upper(),
        "direction": entry.direction,
        "value": round(float(current_value), 6),
        "threshold": entry.threshold,
        "baseline": round(float(baseline_value), 6) if baseline_value is not None else None,
        "delta": round(float(delta), 6) if delta is not None else None,
        "tolerance": round(tol, 6),
        "status": status,
        "reason": reason,
    }
