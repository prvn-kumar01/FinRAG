"""Operational metrics trackers for Phase 8 (latency percentiles, cost, error rate)."""
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

from evals.metrics.pipeline_metrics import estimate_cost_usd, estimate_tokens


class LatencyTracker:
    """Tracks per-component and end-to-end latencies (ms) with p50/p95/p99 summaries."""

    def __init__(self):
        self._samples: Dict[str, List[float]] = defaultdict(list)

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - t0) * 1000.0)

    def record(self, stage: str, elapsed_ms: float) -> None:
        self._samples[stage].append(round(max(0.0, float(elapsed_ms)), 4))

    def percentiles(self, stage: str) -> Dict[str, float]:
        vals = sorted(self._samples.get(stage, []))
        if not vals:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}

        def _pct(p: float) -> float:
            idx = (len(vals) - 1) * p
            lo = int(idx)
            hi = min(lo + 1, len(vals) - 1)
            frac = idx - lo
            return vals[lo] * (1.0 - frac) + vals[hi] * frac

        return {
            "count": len(vals),
            "mean_ms": round(statistics.mean(vals), 2),
            "p50_ms": round(_pct(0.50), 2),
            "p95_ms": round(_pct(0.95), 2),
            "p99_ms": round(_pct(0.99), 2),
            "max_ms": round(vals[-1], 2),
        }

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {stage: self.percentiles(stage) for stage in sorted(self._samples)}


class CostTracker:
    """Tracks token consumption and indicative API cost per query."""

    def __init__(self):
        self.total_queries = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0


    def record_tokens(self, input_tokens: int, output_tokens: int) -> float:
        cost = estimate_cost_usd(int(input_tokens), int(output_tokens))
        self.total_queries += 1
        self.total_input_tokens += int(input_tokens)
        self.total_output_tokens += int(output_tokens)
        self.total_cost_usd += cost
        return cost

    def record_texts(self, input_text: str, output_text: str) -> float:
        return self.record_tokens(estimate_tokens(input_text), estimate_tokens(output_text))

    def summary(self) -> Dict[str, Any]:
        mean_cost = (self.total_cost_usd / self.total_queries) if self.total_queries else 0.0
        mean_in = (self.total_input_tokens / self.total_queries) if self.total_queries else 0.0
        mean_out = (self.total_output_tokens / self.total_queries) if self.total_queries else 0.0
        return {
            "total_queries": self.total_queries,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "mean_input_tokens": round(mean_in, 1),
            "mean_output_tokens": round(mean_out, 1),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "mean_cost_per_query_usd": round(mean_cost, 6),
        }


class ErrorTracker:
    """Tracks pipeline request reliability and error rate."""

    def __init__(self):
        self.total = 0
        self.errors = 0
        self.error_types: Dict[str, int] = defaultdict(int)

    def record_success(self) -> None:
        self.total += 1

    def record_error(self, error_type: str = "Exception") -> None:
        self.total += 1
        self.errors += 1
        self.error_types[error_type] += 1

    @property
    def error_rate(self) -> float:
        return (self.errors / self.total) if self.total else 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total,
            "error_count": self.errors,
            "error_rate": round(self.error_rate, 4),
            "error_types": dict(self.error_types),
        }
