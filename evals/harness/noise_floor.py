"""Noise-floor estimation for distinguishing real regressions from variance (Phase 8).

Runs repeated evaluations (default N=5), calculates sample standard deviation per metric,
and sets regression tolerance = 2 * std_dev (with optional minimum floor).
"""
import statistics
from typing import Callable, Dict, List, Optional


def compute_noise_floor(
    run_metrics: List[Dict[str, float]],
    sigma_multiplier: float = 2.0,
    min_tolerance: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """Compute mean, std_dev, and sigma-based tolerance per metric across repeated runs."""
    if not run_metrics:
        return {}

    metric_names = sorted({k for run in run_metrics for k in run.keys()})
    result: Dict[str, Dict[str, float]] = {}

    for name in metric_names:
        values = [float(run[name]) for run in run_metrics if name in run and run[name] is not None]
        if not values:
            continue
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) >= 2 else 0.0
        tol = max(min_tolerance, sigma_multiplier * std_val)
        result[name] = {
            "runs": len(values),
            "mean": round(mean_val, 6),
            "std_dev": round(std_val, 6),
            "tolerance": round(tol, 6),
            "min": round(min(values), 6),
            "max": round(max(values), 6),
        }

    return result


def measure_noise_floor(
    eval_fn: Callable[[], Dict[str, float]],
    num_runs: int = 5,
    sigma_multiplier: float = 2.0,
    min_tolerance: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """Execute eval_fn num_runs times and return per-metric noise floor statistics."""
    if num_runs < 2:
        raise ValueError("num_runs must be >= 2 to compute standard deviation.")
    runs: List[Dict[str, float]] = [eval_fn() for _ in range(num_runs)]
    return compute_noise_floor(
        runs,
        sigma_multiplier=sigma_multiplier,
        min_tolerance=min_tolerance,
    )


def apply_noise_floor_tolerances(
    noise_floor: Dict[str, Dict[str, float]],
    defaults: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Merge measured noise-floor tolerances with optional default minimum tolerances."""
    out: Dict[str, float] = dict(defaults or {})
    for metric_name, stats in noise_floor.items():
        measured = float(stats.get("tolerance", 0.0))
        out[metric_name] = max(out.get(metric_name, 0.0), measured)
    return out
