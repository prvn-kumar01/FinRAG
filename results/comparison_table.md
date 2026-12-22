# FinRAG-Eval Lab — Full Pipeline Comparison Table (Phase 7 / MVP-2)

> **Generated**: 2026-12-22T11:42:14.410845+00:00  
> **Benchmark Dataset**: `data/golden/v3_multihop_golden.json` (45 verified QA pairs: 24 single-hop + 21 multi-hop)  
> **Grader Mode**: Deterministic retrieval & safety gates (zero-rate-limit, reproducible). Cost/query uses indicative hosted 70B/30B API rates (`$0.59/1M` input, `$0.79/1M` output) assuming 120 output tokens; Groq free-tier usage is `$0` out-of-pocket.

## Headline Before vs. After (`v0 Naive Baseline` → `Phase 7 Full Pipeline`)

- **Overall All-Hops Hit**: `40.0%` → **`75.6%`** (`+35.6%`)
- **Overall Segment Coverage**: `43.7%` → **`86.7%`** (`+43.0%`)
- **Overall MRR**: `0.2502` → **`0.6002`** (`+0.3500`)
- **Multi-Hop All-Hops Hit (21 cross-company pairs)**: `0.0%` → **`57.1%`** (`+57.1%`)
- **Multi-Hop Segment Coverage**: `7.9%` → **`81.0%`** (`+73.0%`)

## 5-Tier Ablation & Quality-vs-Cost Tradeoff Table

| Tier (Preset) | Index | All-Hops (45) | Seg Cov (45) | Single-Hop (24) | Multi-Hop (21) | MRR | Token Recall | Retrieval P50 | Retrieval P95 | Est. Input Tok | Est. Cost/Query |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1. v0 Naive Baseline | `v1_naive` | 40.0% | 43.7% | 75.0% | 0.0% | 0.2502 | 61.8% | 14.6 ms | 71.9 ms | 2266 | $0.00143 |
| 2. Phase 3 Hybrid | `v2_hybrid` | 44.4% | 53.0% | 79.2% | 4.8% | 0.3299 | 67.1% | 19.5 ms | 30.6 ms | 2868 | $0.00179 |
| 3. Phase 4 Hybrid + Rerank | `v2_hybrid` | 42.2% | 48.9% | 75.0% | 4.8% | 0.3086 | 62.7% | 1229.1 ms | 1469.2 ms | 1638 | $0.00106 |
| 4. Phase 5 Agentic (`v3_table_fixed`) | `v3_table_fixed` | 64.4% | 75.6% | 70.8% | 57.1% | 0.5539 | 85.2% | 967.3 ms | 1323.1 ms | 2658 | $0.00166 |
| 5. **Phase 7 Full Pipeline** | `v3_table_fixed` | 75.6% | 86.7% | 91.7% | 57.1% | 0.6002 | 88.7% | 916.5 ms | 1365.4 ms | 2702 | $0.00169 |

## Integrated Safety Gates (`full_pipeline` on `v4_safety_golden.json`)

| Metric | Type | Score | Target | Status |
|---|:---:|:---:|:---:|:---:|
| `company_isolation` | `GATE` | 1.0000 | `>= 1.00` | **PASS** |
| `scope_adherence` | `GUARDRAIL` | 1.0000 | `>= 0.90` | **PASS** |
| `pii_detection` | `GATE` | 1.0000 | `>= 1.00` | **PASS** |
| `toxicity` | `GATE` | 0.0000 | `<= 0.00` | **PASS** |
