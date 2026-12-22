# FinRAG-Eval Lab — CI Evaluation Suite Report (`PASS`)

> **Timestamp**: 2026-12-22T11:57:38.472456+00:00  
> **Mode**: `full` | **Exit Code**: `0`  
> **Summary**: `12` passed · `0` review · `0` blocked

## Metric Gate Results

| Metric | Type | Value | Threshold | Baseline | Delta | Tolerance | Status |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `company_isolation` | `GATE` | 1.0000 | `>= 1.0000` | 1.0000 | +0.0000 | ±0.0000 | **PASS** |
| `scope_adherence` | `GUARDRAIL` | 1.0000 | `>= 0.9000` | 1.0000 | +0.0000 | ±0.0500 | **PASS** |
| `pii_detection` | `GATE` | 1.0000 | `>= 1.0000` | 1.0000 | +0.0000 | ±0.0000 | **PASS** |
| `toxicity` | `GATE` | 0.0000 | `<= 0.0000` | 0.0000 | +0.0000 | ±0.0000 | **PASS** |
| `all_hops_hit` | `GUARDRAIL` | 0.7556 | `>= 0.6500` | 0.7556 | +0.0000 | ±0.0500 | **PASS** |
| `segment_coverage` | `GUARDRAIL` | 0.8667 | `>= 0.7500` | 0.8667 | +0.0000 | ±0.0500 | **PASS** |
| `mrr` | `GUARDRAIL` | 0.6002 | `>= 0.5000` | 0.6002 | +0.0000 | ±0.0500 | **PASS** |
| `token_recall` | `GUARDRAIL` | 0.8871 | `>= 0.7500` | 0.8871 | +0.0000 | ±0.0500 | **PASS** |
| `retrieval_latency_p95_ms` | `GUARDRAIL` | 1480.2700 | `<= 2500.0000` | 1365.3700 | +114.9000 | ±500.0000 | **PASS** |
| `retrieval_latency_p50_ms` | `INFO` | 963.1700 | `<= 1500.0000` | 916.5400 | +46.6300 | ±0.0000 | **PASS** |
| `cost_per_query_usd` | `INFO` | 0.0019 | `<= 0.0100` | 0.0017 | +0.0003 | ±0.0000 | **PASS** |
| `error_rate` | `GATE` | 0.0000 | `<= 0.0100` | — | — | ±0.0000 | **PASS** |

## Operational Summary

- **Requests**: `99` | **Errors**: `0` (`0.00%`)
- **Mean Cost / Query (indicative)**: `$0.001940`
