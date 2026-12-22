"""Markdown report generator for CI regression suites (Phase 8)."""
from typing import Any, Dict, List


def generate_suite_markdown_report(suite_result: Dict[str, Any]) -> str:
    """Render a CI-friendly Markdown report for run_suite.py output."""
    verdict = suite_result.get("verdict", "UNKNOWN")
    mode = suite_result.get("mode", "full")
    timestamp = suite_result.get("timestamp", "")
    checks: List[Dict[str, Any]] = suite_result.get("checks", [])

    lines = [
        f"# FinRAG-Eval Lab — CI Evaluation Suite Report (`{verdict}`)",
        "",
        f"> **Timestamp**: {timestamp}  ",
        f"> **Mode**: `{mode}` | **Exit Code**: `{suite_result.get('exit_code', 0)}`  ",
        f"> **Summary**: `{suite_result.get('passed_count', 0)}` passed · "
        f"`{suite_result.get('review_count', 0)}` review · "
        f"`{suite_result.get('block_count', 0)}` blocked",
        "",
        "## Metric Gate Results",
        "",
        "| Metric | Type | Value | Threshold | Baseline | Delta | Tolerance | Status |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for c in checks:
        op = "<=" if c["direction"] == "lower_is_better" else ">="
        base_str = f"{c['baseline']:.4f}" if c["baseline"] is not None else "—"
        delta_str = f"{c['delta']:+.4f}" if c["delta"] is not None else "—"
        lines.append(
            f"| `{c['name']}` | `{c['type']}` | {c['value']:.4f} | `{op} {c['threshold']:.4f}` | "
            f"{base_str} | {delta_str} | ±{c['tolerance']:.4f} | **{c['status']}** |"
        )

    nf = suite_result.get("noise_floor")
    if nf:
        lines.extend([
            "",
            "## Measured Noise Floor (2σ Tolerance)",
            "",
            "| Metric | Runs | Mean | Std Dev | Tolerance (2σ) |",
            "|---|:---:|:---:|:---:|:---:|",
        ])
        for name, st in nf.items():
            lines.append(
                f"| `{name}` | {st['runs']} | {st['mean']:.4f} | {st['std_dev']:.4f} | ±{st['tolerance']:.4f} |"
            )

    ops = suite_result.get("ops_summary")
    if ops:
        err = ops.get("errors", {})
        cost = ops.get("cost", {})
        lines.extend([
            "",
            "## Operational Summary",
            "",
            f"- **Requests**: `{err.get('total_requests', 0)}` | **Errors**: `{err.get('error_count', 0)}` (`{err.get('error_rate', 0.0):.2%}`)",
            f"- **Mean Cost / Query (indicative)**: `${cost.get('mean_cost_per_query_usd', 0.0):.6f}`",
        ])

    return "\n".join(lines) + "\n"
