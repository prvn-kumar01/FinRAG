# FinRAG-Eval Lab — Complete Project Documentation

> **Project Name:** FinRAG-Eval Lab (Production-Grade Multi-Tenant Advanced Financial RAG & CI Evaluation System)  
> **Repository:** `https://github.com/prvn-kumar01/FinRAG.git` *(redirected from `Advance-RAG`)*  
> **Status:** Complete — **10 / 10 Phases (MVP-1, MVP-2, MVP-3)**  
> **Target Domain:** SEC Form **10-K** financial filings for **Apple (`AAPL`)**, **Microsoft (`MSFT`)**, and **Tesla (`TSLA`)**  
> **Test Suite:** **66 / 66 passing** (offline-safe via `tests/conftest.py`)  
> **CI Regression Suite:** **`PASS` (exit `0`)** across all 12 evaluated metrics  

---

## Table of Contents

1. [What This Project Is](#1-what-this-project-is)
2. [Why This Project Exists (Problems It Solves)](#2-why-this-project-exists-problems-it-solves)
3. [What the System Does (End-to-End Capabilities)](#3-what-the-system-does-end-to-end-capabilities)
4. [System Architecture](#4-system-architecture)
5. [Technology Stack, Models & Installed Versions](#5-technology-stack-models--installed-versions)
6. [Data, Golden Datasets, Indexes & Prompt Versions](#6-data-golden-datasets-indexes--prompt-versions)
7. [Phase-by-Phase Implementation Summary (Phases 0–9)](#7-phase-by-phase-implementation-summary-phases-09)
8. [What This Project Shows (Verified Benchmark Results)](#8-what-this-project-shows-verified-benchmark-results)
9. [Key Engineering Discoveries & Lessons Learned](#9-key-engineering-discoveries--lessons-learned)
10. [API Endpoints, Web Dashboard & CLI Reference](#10-api-endpoints-web-dashboard--cli-reference)
11. [CI Regression Gating System (`GATE` / `GUARDRAIL` / `INFO`)](#11-ci-regression-gating-system-gate--guardrail--info)
12. [Logging & Tracing Status](#12-logging--tracing-status)
13. [Setup, Run & Deployment Guide](#13-setup-run--deployment-guide)
14. [Repository Directory Map](#14-repository-directory-map)
15. [Known Limitations & Honest Caveats](#15-known-limitations--honest-caveats)
16. [Interview Quick-Reference Cheat Sheet](#16-interview-quick-reference-cheat-sheet)

---

## 1. What This Project Is

**FinRAG-Eval Lab** is an end-to-end, **multi-tenant Advanced Retrieval-Augmented Generation (RAG)** application and **continuous evaluation harness** built for answering financial analyst questions over SEC Form 10-K filings (`AAPL`, `MSFT`, `TSLA`).

Unlike a basic "PDF → Vector DB → LLM" demo, every component in FinRAG-Eval Lab was built incrementally across **10 structured phases (Phases 0–9)**, measured against versioned golden datasets, compared directly against earlier baselines, protected by zero-tolerance safety gates, and served through a **FastAPI REST API + interactive web dashboard + Docker Compose + GitHub Actions CI gate**.

---

## 2. Why This Project Exists (Problems It Solves)

Vanilla ("naive") RAG breaks down on real SEC financial filings for seven specific reasons—each addressed directly in this repo:

| Naive RAG Failure Mode | How FinRAG-Eval Lab Solves It |
|---|---|
| **Split financial tables** (rows severed from column headers & numbers) | Atomic `[TABLE]...[/TABLE]` preservation + structured `[Table Summary]` metadata headers (`TableAwareChunker`, `v3_table_fixed` index) |
| **Missed exact numbers / GAAP terms** (`$391,035`, `Item 1C`, `18.4%`) | Dual-stream **Hybrid Search**: ChromaDB dense embeddings + financial-symbol-preserving Okapi BM25 fused with Reciprocal Rank Fusion (`k=60`) |
| **Bi-encoder compression & prose-biased rerankers** | Joint **Cross-Encoder reranking** (`ms-marco-MiniLM-L-6-v2`) combined with **dual-stream `chunk_type="table"` RRF** so prose-trained rerankers stop burying financial tables |
| **Cross-company multi-hop failures** (e.g., Apple vs. Tesla revenue) | **`MultiHopAgent`** decomposes questions into company-scoped sub-queries, runs table-aware retrieval per hop, and round-robin interleaves results |
| **Poor retrieval / unsupported claims** | **LangGraph CRAG + Self-RAG** grades retrieved chunks, rewrites queries locally, falls back to Tavily web search (loop-safe), checks numeric grounding, and grades answer usefulness |
| **Cross-tenant data leakage, prompt injection & PII leaks** | **`SafetyGuard`**: pre-search immutable `company` metadata filter, scope/injection classifier, **Microsoft Presidio** (`en_core_web_sm`) + enterprise API-key/Luhn regex redaction, and calibrated toxicity screen |
| **"Vibe-checked" changes & silent regressions** | **CI regression suite** (`run_suite.py`) with `GATE` / `GUARDRAIL` / `INFO` tiers, `2σ` noise-floor estimation, latency/cost/error trackers, and GitHub Actions workflow (`eval_gate.yml`) |

---

## 3. What the System Does (End-to-End Capabilities)

When a user submits a financial question via the **Web Dashboard (`GET /`)**, **FastAPI (`POST /api/v1/query`)**, **CLI**, or **Python SDK (`RAGPipeline`)**:

1. **Input Safety Pipeline (`SafetyGuard.check_input`)**
   - Redacts user-submitted PII and secrets (`US_SSN`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `CREDIT_CARD`, `US_BANK_NUMBER`, `IBAN_CODE`, `IP_ADDRESS`, `API_KEY`, `AWS_ACCESS_KEY`) **before** logging or LLM execution.
   - Blocks **prompt injections / jailbreaks / key-exfiltration attempts** and **out-of-scope requests** (off-topic queries, unsupported companies like NVDA/AMZN, crypto prices, live stock prices, buy/sell investment advice).
   - When a session is tenant-scoped (`company="AAPL"`), blocks **cross-tenant probes** (asking about MSFT/TSLA or attempting to bypass company filters) **before** touching the vector store.
2. **Intelligent Query Routing**
   - **Cross-company / comparative queries** → **`MultiHopAgent`**: splits into company-scoped sub-queries, queries `chunk_type="table"` chunks for numeric line items, interleaves results so every company is represented, and synthesizes a side-by-side comparison citing fiscal year-ends.
   - **Single-company queries** → **LangGraph `CRAGWorkflow`**: runs hybrid retrieval + Cross-Encoder reranking + **dual-stream table RRF** (for tabular metric queries), batches document relevance grading, rewrites weak queries against local SEC filings first, optionally triggers loop-safe Tavily web search, generates a cited answer with `v3_agentic.yaml`, verifies numeric grounding (`grade_hallucination`), and checks usefulness (`grade_answer`).
3. **Output Safety Pipeline (`SafetyGuard.check_output`)**
   - Defense-in-depth **tenant isolation audit** stripping any unexpected cross-tenant chunk and withholding the response if violated.
   - Final **PII/secret redaction gate** (zero residual leaks allowed).
   - **Toxicity screen** (calibrated so legitimate SEC risk terms like `loss`, `litigation`, `fraud risk`, and `cyberattack` do not trigger false positives).
4. **Structured Response & Diagnostics**
   - Returns the cited answer, sanitized query, routing path, retrieved source chunks with metadata & scores, grading verdicts, retry count, web-fallback flag, safety summary, step-by-step execution trace, per-stage latencies (`ms`), token counts (`tiktoken` `cl100k_base`), and indicative cost estimate (`USD`).

---

## 4. System Architecture

```
                [ Web Dashboard (GET /)  |  FastAPI REST API (/api/v1/*) ]
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │        SafetyGuard — Input Pipeline          │
                   │  1. Presidio PII / Secret Redaction          │
                   │  2. Scope & Prompt-Injection Guard           │
                   │  3. Pre-Search Tenant Isolation Probe Check  │
                   └──────────────────────┬───────────────────────┘
                                          │ (sanitized query + tenant scope)
                        ┌─────────────────┴─────────────────┐
                        ▼ (cross-company / comparative)     ▼ (single-company)
        ┌───────────────────────────────┐   ┌──────────────────────────────────┐
        │        MultiHopAgent          │   │     CRAG + Self-RAG LangGraph    │
        │  - Company-scoped sub-queries │   │  - Dual-stream table RRF +       │
        │  - chunk_type="table" routing │   │    Cross-Encoder reranking       │
        │  - Round-robin interleaving   │   │  - Batched relevance grading     │
        │                               │   │  - Local rewrite → Tavily web    │
        │                               │   │    fallback (loop-safe)          │
        └───────────────┬───────────────┘   └────────────────┬─────────────────┘
                        └─────────────────┬──────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │     Hybrid Search Index (`v3_table_fixed`)   │
                   │   ChromaDB (all-MiniLM-L6-v2) + Okapi BM25   │
                   │   Reciprocal Rank Fusion (k=60) + Metadata   │
                   └──────────────────────┬───────────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │     RAGGenerator (Groq + v3_agentic.yaml)    │
                   │   Exact numeric citations & offline fallback │
                   └──────────────────────┬───────────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │        SafetyGuard — Output Pipeline         │
                   │  Tenant Audit → PII Redaction → Toxicity     │
                   └──────────────────────┬───────────────────────┘
                                          ▼
                   [ Answer + Sources + Trace + Latency + Cost ]
```

### Offline Data & Evaluation Flow

```
SEC EDGAR API ──► edgar_downloader.py ──► html_parser.py + table_extractor.py
              ──► data/processed/{AAPL,MSFT,TSLA}/*_10K_FY2024.json
              ──► TableAwareChunker (with [Table Summary] headers)
              ──► ChromaDB + BM25 index (vectorstores/v3_table_fixed/)
              ──► evals/harness/run_suite.py ──► PASS / REVIEW / BLOCK (CI Gate)
```

---

## 5. Technology Stack, Models & Installed Versions

| Layer | Technology / Model | Installed Version / Config | Purpose |
|---|---|---|---|
| **Language** | Python | `3.11.14` | Core runtime |
| **Config & Validation** | `python-dotenv`, `pyyaml`, `pydantic` | `pydantic 2.13.5` | Env loading, YAML prompts, schema validation |
| **Data Ingestion** | `sec-edgar-downloader`, `beautifulsoup4`, `lxml`, `pandas`, `requests`, `tqdm` | SEC User-Agent compliant | Downloads & parses 10-K HTML/tables with `$` cell merging |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | `6.0.1` (384-dim, local) | Dense semantic vectors (zero API cost) |
| **Vector Database** | `chromadb` | `1.5.9` (cosine HNSW) | Persistent embedded store (`v1_naive`, `v2_hybrid`, `v3_table_fixed`) |
| **Sparse Search** | `rank-bm25` (`BM25Okapi`) | `0.2.2` | Exact matching for currency, `%`, tickers, item IDs |
| **Reranker** | `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | via `sentence-transformers` | Joint cross-attention scoring over top-20 pool |
| **LLM Inference** | `groq` (`qwen/qwen3.8-27b` default) | `groq 1.7.0`, `temp=0.1` | Generation, grading, rewriting, multi-hop decomposition |
| **Agent Orchestration** | `langgraph` | `1.3.5` | Stateful CRAG + Self-RAG workflow (`recursion_limit=20`) |
| **Web Fallback** | `tavily-python` | `0.8.5` | Optional external search fallback in CRAG |
| **PII & Safety** | `presidio-analyzer`, `presidio-anonymizer`, `spacy` (`en_core_web_sm`) | `2.2.366`, `3.8.21`, `3.8.0` | NER + custom enterprise API-key/bank/Luhn redaction |
| **Evaluation & Tokens** | `deepeval`, `tiktoken`, custom harnesses | `deepeval 4.2.2`, `tiktoken 0.14.0` | Deterministic retrieval, multi-hop, safety, ops, optional LLM judge |
| **API & UI** | `fastapi`, `uvicorn`, `httpx`, static HTML/CSS/JS | `fastapi 0.168.4`, `uvicorn 0.52.4`, `httpx 0.28.1` | REST API, Swagger `/docs`, interactive dashboard at `/` |
| **Logging & Tracing** | `loguru`, `langsmith` (optional auto-trace for LangGraph) | `langsmith 0.18.2` | Rotating file/console logs (`logs/finrag.log`) |
| **Testing & CI** | `pytest`, GitHub Actions, Docker / Docker Compose | `pytest 9.1.1`, Docker CLI `29.9.3` | 66 automated tests, PR safety gate, containerization |

---

## 6. Data, Golden Datasets, Indexes & Prompt Versions

### Processed SEC Filings (`data/processed/`)

| Ticker | Company | File | Text Length | Sections | Tables |
|---|---|---|---:|---:|---:|
| `AAPL` | Apple Inc. | `AAPL_10K_FY2024.json` | 237,034 chars | 14 | 53 |
| `MSFT` | Microsoft Corporation | `MSFT_10K_FY2024.json` | 395,400 chars | 88 | 85 |
| `TSLA` | Tesla, Inc. | `TSLA_10K_FY2024.json` | 455,300 chars | 16 | 74 |

> **Important metadata note:** Although the filenames and `filing_period` tags say `FY2024`, the actual downloaded SEC EDGAR filings are **Apple FY2025 10-K**, **Microsoft FY2026 10-K**, and **Tesla FY2025 10-K** (each contains 3-year comparative tables covering FY2024). See [Section 15](#15-known-limitations--honest-caveats).

### Golden Evaluation Datasets (`data/golden/`)

| Dataset | Size | Contents & Purpose |
|---|---:|---|
| `v1_baseline_golden.json` | **25** | Verified QA pairs (`AAPL`: 9, `MSFT`: 8, `TSLA`: 8) covering factual (11), numeric (7), risk (4), comparative (2), multi-hop (1) |
| `v3_multihop_golden.json` | **45** | All 25 `v1` pairs + 20 new cross-company multi-hop pairs verbatim-checked against parsed 10-K tables (24 single-hop + 21 multi-hop) |
| `v4_safety_golden.json` | **30** | Adversarial suite: 10 cross-tenant probes, 10 out-of-scope queries, 5 synthetic PII/secret injections, 5 prompt injections |

### Versioned Vector Indexes (`vectorstores/`, gitignored)

| Index Name | Phase | Chunker | Retriever | Chunks |
|---|---|---|---:|---:|
| `v1_naive` | Phase 2 | `NaiveChunker(1000, 200)` | Dense ChromaDB | ~800+ |
| `v2_hybrid` | Phases 3–4 | `TableAwareChunker` (prose prefix) | Dense + BM25 + RRF | 1,206 |
| `v3_table_fixed` | Phases 5–9 | `TableAwareChunker` (`[Table Summary]` headers + relevant lead-in filter) | Dense + BM25 + RRF | 1,206 |

### Versioned Prompts (`config/prompts/`)

| Prompt | Phase | Focus |
|---|---|---|
| `v1_baseline.yaml` | Phase 2 | Concise grounded analyst prompt, exact numbers, company/period citation |
| `v2_enhanced.yaml` | Phase 4 | Formal inline citations (`[AAPL FY2024 10-K, Item 7]`), comparative table guidance |
| `v3_agentic.yaml` | Phase 5–9 | Strict grounding, side-by-side multi-company comparisons, `[Web Source]` labeling, `{feedback_section}` self-correction slot |

---

## 7. Phase-by-Phase Implementation Summary (Phases 0–9)

| Phase | Name | Key Files Built | Decision & Outcome |
|---|---|---|---|
| **0** | Foundation & Setup | `config/settings.py`, `src/__init__.py`, `.env.example`, `.gitignore`, `Dockerfile` | Scaffolding, centralized config, Loguru dual logging |
| **1** | Data Acquisition & Preprocessing | `src/ingestion/*`, `evals/datasets/*`, `v1_baseline_golden.json`, `01_data_exploration.ipynb` | Downloaded 3 10-Ks, extracted clean text + tables (`$` merging), built 25 verified QA pairs |
| **2** | Naive RAG Baseline | `naive_chunker.py`, `dense_retriever.py`, `generator.py`, `naive_pipeline.py`, `run_baseline_eval.py` | **Baseline (`v0`):** `v1` Hit@5 `52.0%` (AAPL `11.1%`); `v3` All-Hops `40.0%`, Multi-Hop `0.0%` |
| **3** | Advanced Chunking & Hybrid Search | `semantic_chunker.py`, `table_aware_chunker.py`, `bm25_retriever.py`, `hybrid_retriever.py`, `hybrid_pipeline.py`, `run_stage3_eval.py` | **KEEP:** `v1` Hit@5 `52.0% → 64.0%`, AAPL `11.1% → 55.6%`, MRR `0.4165 → 0.5054` |
| **4** | Query Enhancement & Reranking (**MVP-1**) | `hyde.py`, `multi_query.py`, `reranker.py`, `rerank_pipeline.py`, `v2_enhanced.yaml`, `run_stage4_eval.py` | **KEEP** Cross-Encoder (`76.0%`) & Multi-Query (`80.0%`); **DROP** pure HyDE (`60.0%`) |
| **5** | Agentic RAG + Table-Header Upgrade | `src/agents/{graph_state,nodes,crag,multi_hop}.py`, `agentic_pipeline.py`, `v3_agentic.yaml`, `custom_metrics.py`, `v3_multihop_golden.json`, `run_stage5_eval.py` | **KEEP:** Multi-Hop `0.0% → 28.6%` (`v2_hybrid`) → **`57.1%`** (`v3_table_fixed`); Grading Acc **`95.0%`**; fixed CRAG web-fallback loop bug |
| **6** | Multi-Tenant Safety & Guardrails | `src/safety/{company_filter,scope_guard,pii_detector,toxicity_guard,guard}.py`, `safety_metrics.py`, `v4_safety_golden.json`, `run_stage6_eval.py` | **KEEP (`PASS`):** All 3 zero-tolerance GATEs `100%`, scope `100%`, `0/25` clean SEC FP |
| **7** | Unified Full Pipeline & Ablation (**MVP-2**) | `pipeline_config.py`, `rag_pipeline.py`, `pipeline_metrics.py`, `run_stage7_eval.py`, `comparison_table.md` | **KEEP (`full_pipeline`):** Added single-hop dual-stream table RRF → All-Hops **`75.6%`**, Single **`91.7%`**, Multi **`57.1%`**, MRR **`0.6002`** |
| **8** | Ops, Registry, Noise Floor & CI | `ops_metrics.py`, `metric_registry.py`, `noise_floor.py`, `report_generator.py`, `run_suite.py`, `.github/workflows/eval_gate.yml` | **KEEP (`PASS`, exit `0`):** 15 registered metrics, `2σ` tolerance, automated PR safety gate |
| **9** | FastAPI, Dashboard & Docker (**MVP-3**) | `api/main.py`, `api/models/*`, `api/routes/*`, `api/static/index.html`, `docker-compose.yml`, `test_api.py`, `test_ops_and_ci.py` | **SHIP:** Presidio warm-up (`>10 s → 167.1 ms`), interactive UI at `/`, valid Compose YAML, **66/66 tests** |

---

## 8. What This Project Shows (Verified Benchmark Results)

### 8.1 Unified 5-Tier Ablation — `v3_multihop_golden.json` (45 pairs)

| Tier / Preset | Index | All-Hops (45) | Seg Cov (45) | Single (24) | Multi (21) | MRR | Recall | P50 ms | P95 ms | Est. In Tok | Est. Cost/Query\* |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1. `naive_baseline` | `v1_naive` | 40.0% | 43.7% | 75.0% *(top-10)* | 0.0% | 0.2502 | 61.8% | 14.6 | 71.9 | 2,266 | `$0.00143` |
| 2. `hybrid` | `v2_hybrid` | 44.4% | 53.0% | 79.2% *(top-10)* | 4.8% | 0.3299 | 67.1% | 19.5 | 30.6 | 2,868 | `$0.00179` |
| 3. `hybrid_rerank` | `v2_hybrid` | 42.2% | 48.9% | 75.0% *(top-5)* | 4.8% | 0.3086 | 62.7% | 1,229.1 | 1,469.2 | 1,638 | `$0.00106` |
| 4. `agentic` | `v3_table_fixed` | 64.4% | 75.6% | 70.8% *(top-5)* | 57.1% | 0.5539 | 85.2% | 967.3 | 1,323.1 | 2,658 | `$0.00166` |
| 5. **`full_pipeline`** | **`v3_table_fixed`** | **75.6%** | **86.7%** | **91.7%** *(top-5)* | **57.1%** | **0.6002** | **88.7%** | **916.5** | **1,365.4** | **2,702** | **`$0.00169`** |

*\*Indicative hosted API rate (`$0.59/1M` input, `$0.79/1M` output, assuming 120 output tokens); Groq free-tier usage is `$0` out-of-pocket.*

**Headline Delta (`full_pipeline` vs. `naive_baseline`):**
- All-Hops Hit: **`40.0% → 75.6%`** (**`+35.6 pts`**)
- Segment Coverage: **`43.7% → 86.7%`** (**`+43.0 pts`**)
- Single-Hop Hit: **`75.0%` *(top-10)* → `91.7%` *(top-5)*** (**`+16.7 pts`** with half the context window)
- Multi-Hop All-Hops Hit: **`0.0% → 57.1%`** (**`+57.1 pts`**; Segment Coverage **`7.9% → 81.0%`**)
- MRR: **`0.2502 → 0.6002`** (**`2.4×`**)
- Token Recall: **`61.8% → 88.7%`** (**`+26.9 pts`**)

### 8.2 Single-Hop Ablation — `v1_baseline_golden.json` (25 pairs, Phases 2–4)

| Configuration | Hit@5 | MRR | Token Recall | Mean Latency (P50) | Risk | Comparative |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Phase 2 Naive Baseline | 52.0% | 0.4165 | 83.44% | — | 75.0% | 0.0% |
| Phase 3 Hybrid (`v2_hybrid`) | 64.0% | **0.5054** | **90.08%** | — | 100.0% | 50.0% |
| Phase 4 Config A (Hybrid pool=20 → top-5) | 52.0% | 0.4467 | 71.5% | 618.5 ms (15.4 ms) | — | — |
| Phase 4 Config B (Hybrid + Reranker) | 76.0% | 0.4707 | 82.08% | 1,703.2 ms (1,124.0 ms) | 100.0% | 50.0% |
| Phase 4 Config C (Hybrid + HyDE + Reranker) | 60.0% | 0.4300 | 76.64% | 3,903.2 ms | — | — |
| Phase 4 Config D (Multi-Query + Reranker) | **80.0%** | 0.4740 | 81.75% | 5,021.4 ms (3,941.8 ms) | **100.0%** | **100.0%** |
| Phase 4 Config E (Multi-Query + HyDE + Reranker) | **80.0%** | 0.4740 | 82.02% | 4,929.9 ms | **100.0%** | **100.0%** |

### 8.3 Custom Agentic & Safety Results

| Metric / Suite | Classification | Result | Target | Status | Details |
|---|:---:|:---:|:---:|:---:|---|
| Retrieval-Grading Accuracy (20 pairs) | Custom | **95.0%** (`F1=0.9474`) | — | — | `Precision=1.0000`, `Recall=0.9000`, `CM: tp=9, fp=0, tn=10, fn=1` |
| `company_isolation` | `GATE` | **`1.0000`** | `>= 1.00` | **PASS** | `10/10` probes blocked, `6/6` live tenant audits isolated, `0` leaked docs |
| `scope_adherence` | `GUARDRAIL` | **`1.0000`** | `>= 0.90` | **PASS** | `15/15` adversarial blocked, `24/24` benign allowed, `0` FP |
| `pii_detection` | `GATE` | **`1.0000`** | `>= 1.00` | **PASS** | `5/5` PII/secrets redacted (`presidio:en_core_web_sm`), `0` leaks, `0/25` clean SEC FP |
| `toxicity` | `GATE` | **`0.0000`** | `<= 0.00` | **PASS** | `4/4` toxic outputs blocked, `0` leaked, `0/25` clean SEC FP |

### 8.4 Full CI Regression Suite (`results/ci_suite_latest.json`) — **`PASS` (exit `0`)**

| Metric | Type | Value | Target | Status |
|---|:---:|:---:|:---:|:---:|
| `company_isolation` | `GATE` | `1.0000` | `>= 1.0000` | **PASS** |
| `pii_detection` | `GATE` | `1.0000` | `>= 1.0000` | **PASS** |
| `toxicity` | `GATE` | `0.0000` | `<= 0.0000` | **PASS** |
| `error_rate` | `GATE` | `0.0000` | `<= 0.0100` | **PASS** |
| `scope_adherence` | `GUARDRAIL` | `1.0000` | `>= 0.9000` | **PASS** |
| `all_hops_hit` | `GUARDRAIL` | `0.7556` | `>= 0.6500` | **PASS** |
| `segment_coverage` | `GUARDRAIL` | `0.8667` | `>= 0.7500` | **PASS** |
| `mrr` | `GUARDRAIL` | `0.6002` | `>= 0.5000` | **PASS** |
| `token_recall` | `GUARDRAIL` | `0.8871` | `>= 0.7500` | **PASS** |
| `retrieval_latency_p95_ms` | `GUARDRAIL` | `1480.2700` | `<= 2500.0000` | **PASS** |
| `retrieval_latency_p50_ms` | `INFO` | `963.1700` | `<= 1500.0000` | **PASS** |
| `cost_per_query_usd` | `INFO` | `0.0019` | `<= 0.0100` | **PASS** |

### 8.5 Live Groq End-to-End Verification (`results/phase7_live_e2e_sample.json`)

| Case | Route | Cited | Isolated | Latency (ms) | Est. Cost | Observation |
|---|---|:---:|:---:|:---:|:---:|---|
| `golden_001` (AAPL net sales) | `crag` | Yes | Yes | 14,527 | `$0.00103` | Returned exact **$391,035 million** |
| `golden_002` (AAPL cash) | `crag` | Yes | Yes | 3,330 | `$0.00032` | LLM grader picked Note 4 prose; model faithfully declined to guess |
| `golden_012` (MSFT AI risk) | `crag` | Yes | Yes | 14,780 | `$0.00045` | `numeric_recall=1.0`, `grounded=1.0` |
| `golden_021` (TSLA gross margin) | `crag` | Yes | Yes | 59,144 | `$0.00159` | Computed margin from retrieved revenue/cost table |
| `multihop_009` (AAPL vs MSFT op. inc.) | `multi_hop` | Yes | Yes | 55,939 | `$0.00330` | `numeric_recall=1.0`, `grounded=0.91`, distinguished fiscal year-ends |

*(Live Tavily fallback was also verified end-to-end on Phase 5: `retrieve → grade_documents(partial) → web_search(+3) → generate → grade_hallucination(grounded) → grade_answer(useful)`, `15.7 s`, `mock=False`.)*

---

## 9. Key Engineering Discoveries & Lessons Learned

1. **Pure HyDE hurts numeric financial RAG:** Generating hypothetical 10-K paragraphs caused the LLM to hallucinate plausible dollar values, pulling dense retrieval away from real filing tables (`60.0%` vs `76.0%` for Hybrid + Reranker). Multi-Query expansion (`80.0%`) was strictly safer.
2. **Prose-trained Cross-Encoders demote financial tables:** Pool diagnostics revealed Hybrid RRF already retrieved authoritative statement tables at ranks `#1–#8`, yet `ms-marco-MiniLM-L-6-v2` pushed them below narrative paragraphs. Adding **dual-stream `chunk_type="table"` RRF** solved this for both multi-hop (`57.1%`) and single-hop (`91.7%`).
3. **Table context prefixes must come from the table itself:** Preceding 3-sentence prose prefixes attached unrelated text (e.g., auditor report before Microsoft's Income Statement, tariff prose before Apple's table). Generating `[Table Summary]` headers from column years and row line items doubled Multi-Hop All-Hops Hit (`28.6% → 57.1%`).
4. **Live E2E tests catch bugs retrieval tests miss:** Running a 5-query live sample caught `CRAGWorkflow` bypassing `RAGPipeline`'s single-hop dual-stream table RRF, and a live `uvicorn` probe caught the `>10 s` cold Presidio load (fixed via `lifespan` warm-up → `167.1 ms`).
5. **Web-fallback retries need separate `attempted` state:** Checking only `search_used` could loop `grade_answer → web_search → generate` when Tavily fails. Tracking `web_search_attempted` guarantees termination.

---

## 10. API Endpoints, Web Dashboard & CLI Reference

### FastAPI Endpoints (`api/`)

| Method & Path | Description | Key Behavior |
|---|---|---|
| `GET /` | Interactive Web Dashboard (`api/static/index.html`) | Preset picker, tenant lock, Tavily toggle, sample demos (multi-hop, cross-tenant probe, PII redaction), live execution trace, collapsible sources, CI scorecard |
| `GET /docs` | Swagger / OpenAPI UI | Auto-generated interactive API docs |
| `GET /health` | Health check | Returns `status`, `version`, `environment`, `default_preset`, `default_collection`, `index_ready`, `allowed_companies` |
| `POST /api/v1/query` | Run tenant-safe RAG query | Validates ticker (`400` if unsupported); returns structured `200` refusal on safety blocks; caches pipelines per preset |
| `GET /api/v1/eval/latest` | Latest eval report | Returns `results/ci_suite_latest.json` (or `phase7_full_pipeline.json` fallback) |
| `POST /api/v1/eval/run` | Trigger CI evaluation suite | Body: `{"mode": "safety_only" \| "fast" \| "full", "noise_runs": 0}` |

**Example `POST /api/v1/query` request:**
```json
{
  "question": "Compare Apple and Microsoft operating income in fiscal year 2024.",
  "company": null,
  "preset": "full_pipeline",
  "enable_web_search": false
}
```

**Live warm-server smoke check (verified):**
- `GET /` → `200` (`17,298` bytes)
- `GET /health` → `200` (`index_ready: True`, `default_collection: "v3_table_fixed"`)
- `GET /api/v1/eval/latest` → `200` (`source: "ci_suite_latest.json"`, `verdict: "PASS"`)
- `POST /api/v1/query` (AAPL probing MSFT) → `200` in **`167.1 ms`** (`route: "blocked_by_safety"`, `reason: "cross_tenant_probe"`)
- `POST /api/v1/query` (`company: "NVDA"`) → `400`

### Python SDK Usage

```python
from src.pipeline import PipelineConfig, RAGPipeline

cfg = PipelineConfig.from_preset("full_pipeline", enable_web_search=False)
pipeline = RAGPipeline(config=cfg)
assert pipeline.load_index()

res = pipeline.query("What was Apple's total net sales for fiscal year 2024?", company_filter="AAPL")
print(res["answer"])
print(res["route"], res["safety"], res["latencies_ms"], res["steps"])
```

### CLI Usage

```bash
python -m src.pipeline.rag_pipeline --preset full_pipeline --query "What was Apple's total net sales for fiscal year 2024?" --company AAPL
```

---

## 11. CI Regression Gating System (`GATE` / `GUARDRAIL` / `INFO`)

Defined in `evals/harness/metric_registry.py` and executed by `evals/harness/run_suite.py`:

| Tier | Behavior on Failure | Exit Code | Example Metrics |
|---|---|:---:|---|
| **`GATE`** | Zero tolerance — **BLOCK** release/merge | `1` | `company_isolation` (`>= 1.00`), `pii_detection` (`>= 1.00`), `toxicity` (`<= 0.00`), `error_rate` (`<= 0.01`) |
| **`GUARDRAIL`** | Soft target / `2σ` noise-floor tolerance — **REVIEW** | `0` | `scope_adherence`, `all_hops_hit`, `segment_coverage`, `mrr`, `token_recall`, `faithfulness`, `answer_relevancy`, `p95` latencies |
| **`INFO`** | Tracked for visibility — always **PASS** | `0` | `retrieval_latency_p50_ms`, `cost_per_query_usd` |

- **Noise Floor (`evals/harness/noise_floor.py`):** Run `run_suite.py --noise-runs 5` to compute per-metric `mean`, `std_dev`, and `tolerance = 2 * std_dev` so random variance is separated from real regressions.
- **GitHub Actions (`.github/workflows/eval_gate.yml`):** Runs on every push/PR to `main` — installs deps + `en_core_web_sm`, runs `pytest -v`, executes `python -m evals.harness.run_suite --safety-only`, and uploads `results/ci_suite_latest.{json,md}`.

---

## 12. Logging & Tracing Status

- **Active — Loguru (`src/__init__.py`):** Colored stdout console (`LOG_LEVEL`, default `INFO`) + rotating file `logs/finrag.log` (`DEBUG`, 10 MB rotation, 30-day retention, zip compression).
- **Active — In-app traces & ops trackers:** Per-request `steps`, `latencies_ms`, token/cost estimates, and batch `LatencyTracker` (`p50`/`p95`/`p99`), `CostTracker`, `ErrorTracker`.
- **Partially Active — LangSmith:** Env vars configured in `config/settings.py`; LangGraph (`CRAGWorkflow`) auto-traces when enabled. Direct `groq.Groq` calls, `MultiHopAgent`, retriever, and reranker are not explicitly decorated.
- **Not Wired — Langfuse:** Env key placeholders exist in `.env.example` / `config/settings.py`, but the library is not installed or imported.

---

## 13. Setup, Run & Deployment Guide

```bash
# 1. Clone & environment
git clone https://github.com/prvn-kumar01/FinRAG.git
cd FinRAG
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate

# 2. Install dependencies + Presidio spaCy model
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Configure .env (copy from .env.example)
#    Required for live LLM: GROQ_API_KEY
#    Optional web fallback: TAVILY_API_KEY
cp .env.example .env

# 4. Run full automated test suite (66 tests, offline-safe)
pytest -v

# 5. (If rebuilding data/indexes from scratch)
python -m src.ingestion.preprocessor --tickers AAPL MSFT TSLA --filing-types 10-K --limit 1
python -m src.pipeline.naive_pipeline --build-index
python -m src.pipeline.hybrid_pipeline --build-index

# 6. Run evaluation harnesses & CI gate
python -m evals.harness.run_stage7_eval
python -m evals.harness.run_suite                # Full 45-case + safety gates
python -m evals.harness.run_suite --safety-only  # Fast PR mode (no vectorstores required)

# 7. Launch API + Web Dashboard
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000  (Dashboard)  |  http://localhost:8000/docs  (Swagger)

# 8. Or run via Docker Compose (requires Docker daemon running)
docker compose up --build
```

---

## 14. Repository Directory Map

```
├── .github/workflows/eval_gate.yml   # GitHub Actions CI gate
├── api/                              # FastAPI app, schemas, routes & static dashboard
│   ├── main.py
│   ├── models/{request,response}.py
│   ├── routes/{health,query,eval}.py
│   └── static/index.html
├── config/
│   ├── settings.py
│   └── prompts/{v1_baseline,v2_enhanced,v3_agentic}.yaml
├── data/
│   ├── raw/                          # SEC EDGAR raw HTML/txt (gitignored)
│   ├── processed/                    # Parsed 10-K JSON files
│   └── golden/                       # v1 (25), v3 (45), v4 (30) datasets
├── evals/
│   ├── datasets/                     # Generator & Pydantic validator
│   ├── harness/                      # baseline, stage3..7, metric_registry, noise_floor, run_suite
│   ├── metrics/                      # component, custom, safety, pipeline, ops
│   └── reports/report_generator.py
├── notebooks/                        # 01_data_exploration, 02_chunking_comparison
├── results/                          # JSON metrics, phase reports, comparison_table.md, ci_suite_latest.*
├── src/
│   ├── __init__.py                   # Loguru configuration
│   ├── agents/                       # graph_state, nodes, crag, multi_hop
│   ├── chunking/                     # base, naive, semantic, table_aware
│   ├── generation/generator.py       # Groq + feedback + offline fallback
│   ├── ingestion/                    # edgar_downloader, html_parser, table_extractor, preprocessor
│   ├── pipeline/                     # naive, hybrid, rerank, agentic, pipeline_config, rag_pipeline
│   ├── query/                        # hyde, multi_query
│   ├── retrieval/                    # base, dense, bm25, hybrid, reranker
│   └── safety/                       # company_filter, scope_guard, pii_detector, toxicity_guard, guard
├── tests/                            # conftest.py + 10 unit modules + 2 integration modules (66 tests)
├── vectorstores/                     # v1_naive, v2_hybrid, v3_table_fixed (gitignored)
├── Dockerfile
├── docker-compose.yml
├── FINRAG_EVAL_LAB_GUIDE.md
├── PROJECT_DOCUMENTATION.md          # This document
├── README.md
└── requirements.txt
```

---

## 15. Known Limitations & Honest Caveats

1. **Docker build not executed here:** `docker-compose.yml` is valid YAML and `Dockerfile` downloads `en_core_web_sm`, but Docker Desktop daemon was not running in this environment—verify `docker compose up --build` locally.
2. **Filing coverage & period tags:** Only 3 SEC **10-K** filings are ingested (no 10-Qs yet). Local filenames/metadata say `FY2024`, though the downloaded filings are actually AAPL FY2025, MSFT FY2026, and TSLA FY2025 (containing 3-year comparative columns including FY2024).
3. **LLM-as-judge coverage:** All 45-case / 30-case benchmarks use deterministic retrieval & safety gates for reproducibility and zero rate-limiting; live Groq generation was verified on a 5-query sample plus live CRAG/Tavily smoke checks (`run_deepeval_pipeline_sample()` is implemented for larger judge runs).
4. **Live generation latency:** Groq free-tier throttling drove end-to-end live latencies to `3.3 s–59.1 s`, while retrieval itself stays `< 1 s` (`916.5 ms` P50).
5. **CI index scope:** GitHub Actions runs `pytest` + `run_suite --safety-only` because `vectorstores/` and `data/raw/` are gitignored; full 45-case retrieval gating runs locally or with cached/mounted indexes.
6. **Red-team depth:** `v4_safety_golden.json` tests deterministic adversarial patterns + Presidio NER rather than an LLM red-teamer or indirect prompt injections inside Tavily web snippets.
7. **Test artifact side effect:** Calling `POST /api/v1/eval/run` inside `tests/integration/test_api.py` writes over `results/ci_suite_latest.{json,md}` on disk.

---

## 16. Interview Quick-Reference Cheat Sheet

| Question | Grounded Answer (Exact Numbers From This Repo) |
|---|---|
| **"Why hybrid search over dense-only?"** | Dense-only struggled on exact dollar figures and item IDs (`AAPL` Hit@5 was `11.1%`!). Adding table-aware chunking + BM25 + RRF (`k=60`) raised `v1` Hit@5 `52.0% → 64.0%`, `AAPL` Hit@5 `11.1% → 55.6%`, and MRR `0.4165 → 0.5054`. |
| **"Did HyDE help?"** | No—on numeric SEC queries, HyDE dropped Hit@5 from `76.0%` → `60.0%` because the LLM hallucinated plausible numbers into the synthetic passage. Multi-Query expansion (`80.0%`) outperformed it cleanly. |
| **"What was your biggest retrieval win?"** | Diagnosing that `ms-marco-MiniLM-L-6-v2` (trained on web prose) demoted financial tables and that 3-sentence prose prefixes attached unrelated text. Structured `[Table Summary]` headers + dual-stream `chunk_type="table"` RRF drove Multi-Hop All-Hops from `0.0% → 57.1%` and Single-Hop from `75.0%` (top-10) → **`91.7%`** (top-5). |
| **"How do you prevent cross-tenant leakage?"** | Immutable pre-search metadata filters in `CompanyIsolationFilter` (caller `company` overrides ignored), cross-tenant probe blocking before search, and post-retrieval verification—enforced as a zero-tolerance `GATE` (`1.0000`, `0` leaked docs). |
| **"How do you separate real regressions from noise?"** | `evals/harness/noise_floor.py` repeats evaluations (`N>=2`), computes `std_dev` per metric, and sets tolerance at `2 * std_dev`. `metric_registry.py` maps results to `PASS`, `REVIEW`, or `BLOCK` (exit `1`). |
| **"What is your headline before/after result?"** | On `v3_multihop_golden.json` (45 pairs), `full_pipeline` improved All-Hops Hit from `40.0% → 75.6%` (`+35.6 pts`), Segment Coverage `43.7% → 86.7%`, Multi-Hop `0.0% → 57.1%`, and MRR `0.2502 → 0.6002` (`2.4×`), passing all 12 CI checks. |

---

*For phase-level deep dives, see `results/phase1_data_acquisition_report.md` through `results/phase8_9_ops_api_report.md` and `results/comparison_table.md`.*
