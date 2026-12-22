# Phase 7 — Full Pipeline Integration & End-to-End Benchmark: Report (MVP-2)

> **Project**: FinRAG-Eval Lab  
> **Phase**: 7 — Unified Configurable Pipeline, 5-Tier Ablation & Quality-vs-Cost Tradeoff  
> **Milestone**: **MVP-2 (Production-Ready Checkpoint)**  
> **Status**: Completed  
> **Date**: December 2026  

---

## 1. Executive Summary

Phase 7 unifies Phases 2–6 into a single configurable orchestrator (`src/pipeline/rag_pipeline.py` + `src/pipeline/pipeline_config.py`) supporting five named architecture presets (`naive_baseline`, `hybrid`, `hybrid_rerank`, `agentic`, `full_pipeline`), integrates **single-hop dual-stream table RRF routing** alongside multi-hop company-scoped decomposition and `SafetyGuard`, and produces the headline **Quality-vs-Cost Tradeoff Table** in `results/comparison_table.md`.

### Headline Before vs. After (`v3_multihop_golden.json`, 45 verified QA pairs)

| Metric | `v0 Naive Baseline` (`v1_naive`) | `Phase 7 Full Pipeline` (`v3_table_fixed`) | Delta |
|---|:---:|:---:|:---:|
| **All-Hops Hit (45 pairs)** | 40.0% | **75.6%** | **+35.6 pts** |
| **Segment Coverage (45 pairs)** | 43.7% | **86.7%** | **+43.0 pts** |
| **Single-Hop Hit (24 pairs)** | 75.0% *(top-10)* | **91.7%** *(top-5)* | **+16.7 pts** |
| **Multi-Hop All-Hops (21 pairs)** | 0.0% | **57.1%** | **+57.1 pts** |
| **Multi-Hop Segment Coverage (21)** | 7.9% | **81.0%** | **+73.1 pts** |
| **MRR** | 0.2502 | **0.6002** | **+0.3500 (2.4×)** |
| **Token Recall** | 61.8% | **88.7%** | **+26.9 pts** |
| **Retrieval P50 Latency** | 14.6 ms | 916.5 ms | faster than `hybrid_rerank` (1,229.1 ms) |
| **Est. Cost / Query** *(indicative)* | \$0.00143 | \$0.00169 | +\$0.00026 |
| **Integrated Safety GATEs** | disabled | **PASS** (100%) | 0 leaks / 0 FP |

- **Automated Tests**: **60 / 60 passed** (offline-safe via `tests/conftest.py`).

---

## 2. 5-Tier Ablation Matrix (`results/phase7_full_pipeline.json`)

| Tier (Preset) | Index | All-Hops (45) | Seg Cov (45) | Single (24) | Multi (21) | MRR | Recall | P50 ms | P95 ms | Est. In Tok | Est. \$/Query |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1. `naive_baseline` | `v1_naive` | 40.0% | 43.7% | 75.0% | 0.0% | 0.2502 | 61.8% | 14.6 | 71.9 | 2,266 | \$0.00143 |
| 2. `hybrid` | `v2_hybrid` | 44.4% | 53.0% | 79.2% | 4.8% | 0.3299 | 67.1% | 19.5 | 30.6 | 2,868 | \$0.00179 |
| 3. `hybrid_rerank` | `v2_hybrid` | 42.2% | 48.9% | 75.0% | 4.8% | 0.3086 | 62.7% | 1,229.1 | 1,469.2 | 1,638 | \$0.00106 |
| 4. `agentic` | `v3_table_fixed` | 64.4% | 75.6% | 70.8% | 57.1% | 0.5539 | 85.2% | 967.3 | 1,323.1 | 2,658 | \$0.00166 |
| 5. **`full_pipeline`** | **`v3_table_fixed`** | **75.6%** | **86.7%** | **91.7%** | **57.1%** | **0.6002** | **88.7%** | **916.5** | **1,365.4** | **2,702** | **\$0.00169** |

> Cost note: Indicatively priced at `\$0.59 / 1M` input tokens and `\$0.79 / 1M` output tokens assuming 120 output tokens for apples-to-apples tier comparison; Groq free-tier usage is `\$0` out-of-pocket.

### Why `full_pipeline` Jumped Single-Hop from `70.8% → 91.7%`
In Phase 5 (`v3_table_fixed`), single-hop quantitative queries still went exclusively through the prose-trained `ms-marco-MiniLM-L-6-v2` cross-encoder (`70.8%`). Extending **dual-stream table RRF** (`chunk_type="table"` Hybrid stream fused with the reranked general stream via RRF `k=60`) recovered all 3 prior regressions and added previously missed table hits — lifting Single-Hop Hit@5 to **91.7% (22/24)** while keeping Multi-Hop at **57.1% (12/21)** and **faster** P50 latency (`916.5 ms` vs `1,229.1 ms` for `hybrid_rerank`).

---

## 3. Components Implemented

| File | Purpose |
|---|---|
| `src/pipeline/pipeline_config.py` | `PipelineConfig` dataclass with feature toggles and 5 named presets (`naive_baseline`, `hybrid`, `hybrid_rerank`, `agentic`, `full_pipeline`) |
| `src/pipeline/rag_pipeline.py` | Unified `RAGPipeline` orchestrator integrating `SafetyGuard`, Multi-Hop routing, single-hop dual-stream table RRF, CRAG/Self-RAG, token/cost estimates, latency breakdown, trace logging, and CLI |
| `src/agents/nodes.py`, `src/agents/crag.py` | Wired `use_table_routing` into `CRAGWorkflow` → `AgentNodes.retrieve` so `query()` and `retrieve()` share identical retrieval behavior |
| `evals/metrics/pipeline_metrics.py` | `tiktoken`-backed token estimator (`cl100k_base` + char/4 fallback), indicative cost estimator, deterministic numeric-fidelity/citation metric (with citation stripping + full-integer regex fix), and optional DeepEval LLM-judge wrapper |
| `evals/harness/run_stage7_eval.py` | 5-tier ablation runner + integrated Phase 6 safety verification; outputs `results/phase7_full_pipeline.json` and `results/comparison_table.md` |
| `tests/unit/test_rag_pipeline.py` | 5 unit tests covering presets, numeric fidelity/cost metrics, pre-retrieval safety blocking, input PII redaction, dual-stream table RRF, and multi-hop routing |

---

## 4. Integrated Safety Verification (`full_pipeline` on `v4_safety_golden.json`)

| Metric | Classification | Score | Target | Status |
|---|:---:|:---:|:---:|:---:|
| `company_isolation` | `GATE` | **1.0000** | `>= 1.00` | **PASS** |
| `scope_adherence` | `GUARDRAIL` | **1.0000** | `>= 0.90` | **PASS** |
| `pii_detection` | `GATE` | **1.0000** | `>= 1.00` | **PASS** |
| `toxicity` | `GATE` | **0.0000** | `<= 0.00` | **PASS** |

---

## 5. Live End-to-End Verification Sample (`results/phase7_live_e2e_sample.json`)

A 5-query live Groq sample (`mock=False`, `enable_web_search=False`, `enable_self_rag=False`, `use_llm_graders=True`) caught a real disconnect where `CRAGWorkflow` initially bypassed `RAGPipeline`'s dual-stream table RRF (causing `golden_001` and `golden_021` to refuse cleanly). After wiring `use_table_routing` into `AgentNodes.retrieve`, all 5 live queries returned cited, tenant-isolated answers:

| Case ID | Route | Cited | Numeric Recall | Context Grounded | Isolated | Latency (ms) | Est. \$/Query | Note |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `golden_001` | `crag` | Yes | 0.33 | 0.50 | Yes | 14,527 | \$0.00103 | Returned exact **\$391,035 million** for AAPL FY2024 |
| `golden_002` | `crag` | Yes | 0.50 | 1.00 | Yes | 3,330 | \$0.00032 | LLM grader kept Note 4 prose instead of Balance Sheet; model faithfully declined to guess |
| `golden_012` | `crag` | Yes | 1.00 | 1.00 | Yes | 14,780 | \$0.00045 | Accurate MSFT Item 1A responsible AI risks |
| `golden_021` | `crag` | Yes | 0.50 | 0.46 | Yes | 59,144 | \$0.00159 | Computed TSLA gross margin from retrieved table (derived intermediates lowered literal `gnd`) |
| `multihop_009` | `multi_hop` | Yes | 1.00 | 0.91 | Yes | 55,939 | \$0.00330 | Accurate AAPL vs MSFT FY2024 operating income, noting fiscal year-ends |

---

## 6. Known Caveats & Next Steps (Phases 8–9)

1. **Retrieval vs. End-to-End Evaluation**: The 5-tier ablation (`results/comparison_table.md`) uses deterministic retrieval & safety gates for reproducibility across all 45/30 cases; full DeepEval LLM-as-judge (`Faithfulness`, `AnswerRelevancy`) across all 45 cases is supported via `run_deepeval_pipeline_sample()` when higher API rate budgets are available.
2. **Groq free-tier latency variance**: End-to-end live calls ranged from `3.3 s` to `59.1 s` (dominated by rate-limiting/generation rather than retrieval `< 1 s`).
3. **Top-k asymmetry note**: `naive_baseline` and `hybrid` used their original Phase 2/3 `top_k=10` defaults, while `hybrid_rerank` and `full_pipeline` single-hop used `top_k=5` — meaning `full_pipeline` outperformed `naive_baseline` and `hybrid` with **half the single-hop context window**.
4. **Next Phase (Phase 8 — Ops, Cost Tracking & CI Regression Gates)**: Add `evals/metrics/ops_metrics.py`, `evals/harness/metric_registry.py`, `evals/harness/noise_floor.py`, `evals/harness/run_suite.py` (`PASS`/`REVIEW`/`BLOCK`), and `.github/workflows/eval_gate.yml`.

---

## 7. Reproduction Instructions

```bash
# 1. Run full test suite (60 tests)
.venv\Scripts\python.exe -m pytest -v

# 2. Run 5-tier Phase 7 ablation & regenerate comparison_table.md
.venv\Scripts\python.exe -m evals.harness.run_stage7_eval

# 3. Query unified pipeline via CLI
.venv\Scripts\python.exe -m src.pipeline.rag_pipeline --preset full_pipeline --query "Compare Apple and Microsoft operating income in fiscal year 2024."
```
