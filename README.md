# FinRAG-Eval Lab — Multi-Tenant Advanced Financial RAG & CI Evaluation System

[![CI/CD & Eval Gate](https://github.com/prvn-kumar01/FinRAG/actions/workflows/eval_gate.yml/badge.svg)](https://github.com/prvn-kumar01/FinRAG/actions/workflows/eval_gate.yml)
[![GHCR Image](https://img.shields.io/badge/GHCR-ghcr.io%2Fprvn--kumar01%2Ffinrag-2496ED?logo=docker&logoColor=white)](https://github.com/prvn-kumar01/FinRAG/pkgs/container/finrag)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/Status-MVP--3%20Complete%20(10%2F10%20Phases)-brightgreen.svg)]()
[![CI Gate](https://img.shields.io/badge/CI%20Suite-PASS%20(12%2F12%20Metrics)-brightgreen.svg)]()
[![Tests](https://img.shields.io/badge/tests-66%20passed-brightgreen.svg)]()
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Dashboard-009688.svg)]()
[![Safety](https://img.shields.io/badge/Safety-Presidio%20%7C%20Tenant%20Isolation-orange.svg)]()

A production-oriented, multi-tenant **Advanced RAG + continuous evaluation** system built over SEC **10-K** filings for **Apple (`AAPL`)**, **Microsoft (`MSFT`)**, and **Tesla (`TSLA`)**.

Designed to fix the real failure modes of naive RAG in high-stakes financial disclosures—fractured financial tables, prose-biased cross-encoder demotion, cross-company multi-hop failures, cross-tenant leakage, PII exposure, and silent regressions—verified at every phase through versioned benchmarks and a **`PASS` / `REVIEW` / `BLOCK` CI regression harness**.

---

## 📊 Headline Results (Verified Benchmarks)

### 1. End-to-End 5-Tier Ablation — Phase 7 / MVP-2 (`data/golden/v3_multihop_golden.json`, 45 pairs)

| Preset | Index | All-Hops (45) | Seg Cov (45) | Single-Hop (24) | Multi-Hop (21) | MRR | Recall | Retrieval P50 | Est. Cost/Query\* |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `naive_baseline` | `v1_naive` | 40.0% | 43.7% | 75.0% *(top-10)* | 0.0% | 0.2502 | 61.8% | 14.6 ms | $0.00143 |
| `hybrid` | `v2_hybrid` | 44.4% | 53.0% | 79.2% *(top-10)* | 4.8% | 0.3299 | 67.1% | 19.5 ms | $0.00179 |
| `hybrid_rerank` | `v2_hybrid` | 42.2% | 48.9% | 75.0% *(top-5)* | 4.8% | 0.3086 | 62.7% | 1,229.1 ms | $0.00106 |
| `agentic` | `v3_table_fixed` | 64.4% | 75.6% | 70.8% *(top-5)* | 57.1% | 0.5539 | 85.2% | 967.3 ms | $0.00166 |
| **`full_pipeline`** | **`v3_table_fixed`** | **75.6%** | **86.7%** | **91.7%** *(top-5)* | **57.1%** | **0.6002** | **88.7%** | **916.5 ms** | **$0.00169** |

> **Before vs. After (`naive_baseline` → `full_pipeline`):** All-Hops Hit **`+35.6 pts`**, Segment Coverage **`+43.0 pts`**, Multi-Hop **`0.0% → 57.1%`** (`81.0%` seg cov), Single-Hop **`75.0%` (top-10) → `91.7%` (top-5)**, and MRR **`0.2502 → 0.6002` (`2.4×`)**—while running faster at P50 than `hybrid_rerank` (`916.5 ms` vs `1,229.1 ms`).
>
> \*Indicative reference pricing (`$0.59/1M` input, `$0.79/1M` output, assuming 120 output tokens) for apples-to-apples tier comparison. Groq free-tier usage is `$0` out-of-pocket. Full stage-by-stage write-up: [results/comparison_table.md](results/comparison_table.md).

### 2. Earlier Single-Hop & Component Benchmarks

| Dataset / Suite | Key Measured Results |
|---|---|
| **`v1_baseline_golden.json`** (25 pairs, Phases 2–4) | Naive Hit@5 **`52.0%`** (AAPL `11.1%`) → Hybrid **`64.0%`** (MRR `0.5054`) → Hybrid + Cross-Encoder **`76.0%`** (P50 `1,124.0 ms`, mean `1,703.2 ms`) → Multi-Query + Reranker **`80.0%`** (P50 `3,941.8 ms`, mean `5,021.4 ms`). Pure HyDE dropped to **`60.0%`** due to hallucinated numbers. |
| **Table-Header Upgrade** (`v2_hybrid` → `v3_table_fixed`) | Adding structured `[Table Summary]` headers derived from each table's columns and line items doubled Multi-Hop All-Hops Hit (**`28.6% → 57.1%`**), boosted Multi-Hop Seg Cov (**`56.4% → 81.0%`**), and Multi-Hop Recall (**`71.4% → 90.5%`**). |
| **Retrieval-Grading Accuracy** (20 balanced pairs) | **`95.0%` Accuracy** · `1.0000` Precision · `0.9000` Recall · `0.9474` F1 (`tp=9, fp=0, tn=10, fn=1`). |
| **Safety Gates** (`v4_safety_golden.json`, 30 adversarial + controls) | **`PASS`** — `company_isolation` **`1.0000`** (`GATE`), `pii_detection` **`1.0000`** (`GATE`, `0/25` clean SEC FP, `presidio:en_core_web_sm`), `toxicity` **`0.0000`** (`GATE`, `0/25` clean SEC FP), `scope_adherence` **`1.0000`** (`GUARDRAIL`). |
| **CI Regression Suite** (`evals.harness.run_suite`) | **`PASS` (exit `0`)** across all 12 evaluated `GATE` / `GUARDRAIL` / `INFO` metrics (`results/ci_suite_latest.md`). |
| **Live 5-Query End-to-End Sample** (Groq `qwen/qwen3.8-27b`) | `5/5` answered (0 refusals), `5/5` cited, `5/5` tenant-isolated (`mock=False`); live latencies ranged `3.3 s–59.1 s` (Groq free-tier rate-limit bound vs `<1 s` retrieval). |

---

## 🏗️ System Architecture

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
        │                               │   │  - Query rewrite + Tavily web    │
        │                               │   │    fallback (loop-safe)          │
        └───────────────┬───────────────┘   └────────────────┬─────────────────┘
                        └─────────────────┬──────────────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │   Hybrid Search Index (`v3_table_fixed`)     │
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

---

## ⚡ Core Engineering Highlights

1. **Structured Table-Aware & Semantic Chunking (`src/chunking/`)**
   - Keeps `[TABLE]...[/TABLE]` blocks atomic and attaches structured `[Table Summary]` metadata headers (company, section, column years, line-item labels) while filtering out unrelated preceding prose (e.g., auditor boilerplate or tariff paragraphs).
   - Splits narrative sections using embedding-based cosine similarity breakpoints.
2. **Dual-Stream Hybrid Search & Table Routing (`src/retrieval/`, `src/pipeline/`)**
   - Combines ChromaDB (`all-MiniLM-L6-v2`, cosine) with financial-symbol-preserving Okapi BM25 (`rank-bm25`) via Reciprocal Rank Fusion (`k=60`).
   - Diagnostics showed the prose-trained `ms-marco-MiniLM-L-6-v2` cross-encoder demotes pipe-delimited financial tables. Adding **dual-stream table RRF** (`chunk_type="table"` Hybrid hits fused with reranked general hits) lifted Single-Hop Hit@5 to **`91.7%`** and Multi-Hop All-Hops to **`57.1%`**.
3. **Query Enhancement (`src/query/`)**
   - Implements Multi-Query expansion (RRF-fused) and HyDE, keeping empirical proof of why HyDE underperforms on numeric GAAP queries (`60.0%` vs `76.0%` reranked).
4. **Agentic RAG via LangGraph (`src/agents/`)**
   - **CRAG:** Batched relevance grading, local SEC query rewrite before external search, loop-safe Tavily fallback (`web_search_attempted` flag).
   - **Self-RAG:** Hallucination check (verifying exact numeric grounding offline) + answer usefulness grading, retry-capped (`<= 3`, `recursion_limit=20`).
   - **Multi-Hop:** Company-scoped decomposition with per-hop table filtering and round-robin interleaving.
5. **Multi-Tenant Safety & Guardrails (`src/safety/`)**
   - **Pre-search immutable company isolation** (`company` filter key cannot be overridden by callers) + post-retrieval audit.
   - **Scope & injection guard** blocking off-topic queries, unsupported tickers (`NVDA`, `AMZN`, etc.), crypto/investment advice, and jailbreaks.
   - **Microsoft Presidio (`en_core_web_sm`)** + custom enterprise recognizers (`API_KEY`, `AWS_ACCESS_KEY`, `US_BANK_NUMBER`) + Luhn credit-card check, with SEC number/CIK/accession whitelisting (`0/25` clean financial FP).
   - **Toxicity guard** calibrated to ignore normal SEC risk-factor phrasing (`loss`, `litigation`, `fraud risk`, `cyberattack`).
6. **Production Evaluation & CI Regression Gating (`evals/`, `.github/workflows/`)**
   - Metric registry (`evals/harness/metric_registry.py`) classifying metrics into:
     - `GATE` (**`BLOCK`**, exit `1`): `company_isolation == 1.00`, `pii_detection == 1.00`, `toxicity == 0.00`, `error_rate <= 0.01`.
     - `GUARDRAIL` (**`REVIEW`**, exit `0`): `scope_adherence >= 0.90`, `all_hops_hit >= 0.65`, `segment_coverage >= 0.75`, `mrr >= 0.50`, `token_recall >= 0.75`, `faithfulness >= 0.70`, `answer_relevancy >= 0.70`, `retrieval_latency_p95_ms <= 2500`, `e2e_latency_p95_ms <= 8000`.
     - `INFO` (**`PASS`**): `retrieval_latency_p50_ms`, `cost_per_query_usd`.
   - `2σ` noise-floor estimator (`evals/harness/noise_floor.py`), ops trackers (`LatencyTracker`, `CostTracker`, `ErrorTracker`), Markdown report generator, and GitHub Actions workflow (`eval_gate.yml`).
7. **FastAPI Service & Interactive Dashboard (`api/`)**
   - Preloads the default `full_pipeline` and warms Presidio/spaCy inside `lifespan` (cutting first `/api/v1/query` latency from `>10 s` timeout to **`167.1 ms`** on a blocked probe).
   - Serves a self-contained web dashboard at `GET /` with preset selector, tenant filter, sample demos (including cross-tenant probe and PII redaction), trace viewer, collapsible sources, and live CI scorecard.

---

## 📁 Repository Structure

```
├── .github/workflows/eval_gate.yml # 3-job CI/CD: pytest + safety gate, Trivy scan, GHCR push
├── api/
│   ├── main.py                     # FastAPI app, lifespan preload & dashboard route
│   ├── models/                     # Pydantic v2 request/response schemas
│   ├── routes/                     # health.py, query.py, eval.py
│   └── static/index.html           # Interactive web dashboard (GET /)
├── config/
│   ├── settings.py                 # Centralized environment & threshold config
│   └── prompts/                    # v1_baseline.yaml, v2_enhanced.yaml, v3_agentic.yaml
├── data/
│   ├── raw/                        # Downloaded SEC EDGAR 10-K filings (gitignored)
│   ├── processed/                  # Cleaned JSON documents with tables & sections
│   └── golden/
│       ├── v1_baseline_golden.json # 25 verified QA pairs
│       ├── v3_multihop_golden.json # 45 pairs (25 v1 + 20 verbatim-checked multi-hop)
│       └── v4_safety_golden.json   # 30 adversarial safety test cases
├── deploy/
│   ├── k8s/                        # Kustomize manifests (ConfigMap, Deployment, Service, HPA)
│   ├── nginx.conf                  # Reverse proxy, security headers, rate limit, 120s LLM timeouts
│   └── DEPLOYMENT.md               # Compose, Cloud Run, Kubernetes & HF Spaces runbook
├── evals/
│   ├── datasets/                   # golden_dataset_generator.py, dataset_validator.py
│   ├── harness/                    # run_baseline_eval, run_stage3..7_eval, metric_registry, noise_floor, run_suite
│   ├── metrics/                    # component, custom, safety, pipeline, ops metrics
│   └── reports/                    # report_generator.py
├── notebooks/                      # 01_data_exploration.ipynb, 02_chunking_comparison.ipynb
├── results/                        # JSON benchmarks, phase reports, comparison_table.md, ci_suite_latest.*
├── scripts/
│   └── bootstrap_index.py          # Idempotent startup builder for v3_table_fixed
├── src/
│   ├── agents/                     # graph_state.py, nodes.py, crag.py, multi_hop.py
│   ├── chunking/                   # base, naive, semantic, table_aware chunkers
│   ├── generation/                 # generator.py (Groq + feedback + offline fallback)
│   ├── ingestion/                  # edgar_downloader, html_parser, table_extractor, preprocessor
│   ├── pipeline/                   # naive, hybrid, rerank, agentic, pipeline_config, rag_pipeline
│   ├── query/                      # hyde.py, multi_query.py
│   ├── retrieval/                  # base, dense, bm25, hybrid, reranker
│   └── safety/                     # company_filter, scope_guard, pii_detector, toxicity_guard, guard
├── tests/
│   ├── conftest.py                 # Offline-safe pytest defaults
│   ├── unit/                       # 10 unit test modules
│   └── integration/                # test_ingestion_pipeline.py, test_api.py
├── .dockerignore
├── Dockerfile                      # Multi-stage CPU-only PyTorch, non-root UID 10001
├── docker-compose.yml              # Hardened local stack (cap_drop ALL, 2g/2vCPU limits)
├── Makefile                        # Unified test, eval, index, Docker & K8s targets
├── PROJECT_DOCUMENTATION.md        # Complete Hindi/English system walkthrough
├── FINRAG_EVAL_LAB_GUIDE.md        # Original multi-phase implementation roadmap
├── requirements-deploy.txt         # Slim production runtime deps
└── requirements.txt
```

---

## 🚀 Quickstart & Setup

### 1. Clone & Install

```bash
git clone https://github.com/prvn-kumar01/FinRAG.git
cd FinRAG

python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Key variables (matching [config/settings.py](config/settings.py)):

```ini
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GENERATION_MODEL=qwen/qwen3.8-27b
EMBEDDING_MODEL=all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
SEC_EDGAR_COMPANY_NAME=FinRAGLab
SEC_EDGAR_EMAIL=researcher@example.com
PRESIDIO_SPACY_MODEL=en_core_web_sm
```

### 3. Run the Test Suite (66 Tests)

```bash
pytest -v
```

`tests/conftest.py` sets `HF_HUB_OFFLINE=1` and disables tracing by default so unit and integration tests run cleanly offline.

---

## 🔍 Programmatic & CLI Usage

### Unified `RAGPipeline` (Recommended)

```python
from src.pipeline import PipelineConfig, RAGPipeline

config = PipelineConfig.from_preset("full_pipeline", enable_web_search=False)
pipeline = RAGPipeline(config=config)
assert pipeline.load_index()

result = pipeline.query(
    "Compare Apple and Microsoft operating income in fiscal year 2024."
)

print(result["answer"])
print("Route:", result["route"], "| Safety:", result["safety"])
print("Trace:", result["steps"])
print("Latency (ms):", result["latencies_ms"], "| Est. Cost: $", result["estimated_cost_usd"])
```

### CLI

```bash
python -m src.pipeline.rag_pipeline --preset full_pipeline --query "What was Apple's total net sales for fiscal year 2024?" --company AAPL
```

---

## 🧪 Evaluation Harnesses & CI Gates

```bash
python -m evals.harness.run_baseline_eval                       # Phase 2 naive baseline
python -m evals.harness.run_stage3_eval                         # Phase 3 hybrid search
python -m evals.harness.run_stage4_eval                         # Phase 4 5-config ablation
python -m evals.harness.run_stage5_eval --collection v3_table_fixed
python -m evals.harness.run_stage6_eval                         # Phase 6 safety gates
python -m evals.harness.run_stage7_eval                         # Phase 7 5-tier ablation & comparison_table.md
python -m evals.harness.run_suite                               # Full 45-case + safety CI suite (PASS/REVIEW/BLOCK)
python -m evals.harness.run_suite --safety-only                 # PR CI mode (no vectorstore needed)
```

---

## 🌐 FastAPI Server, Dashboard & Docker

```bash
# Run locally
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Or via Docker Compose (requires Docker Desktop / daemon running)
docker compose up --build
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Interactive FinRAG-Eval Lab web dashboard |
| `GET /docs` | Swagger / OpenAPI documentation |
| `GET /health` | Service status, default preset/collection, `index_ready`, allowed companies |
| `POST /api/v1/query` | `{"question": "...", "company": "AAPL", "preset": "full_pipeline", "enable_web_search": false}` |
| `GET /api/v1/eval/latest` | Latest saved CI suite or Phase 7 benchmark report |
| `POST /api/v1/eval/run` | Trigger CI suite (`{"mode": "safety_only" \| "fast" \| "full"}`) |

---

## 📈 Roadmap Status (10 / 10 Complete)

- [x] **Phase 0**: Project scaffolding, config management, Loguru logging, Dockerfile.
- [x] **Phase 1**: SEC EDGAR 10-K ingestion, table extraction, `v1_baseline_golden.json` (25 pairs).
- [x] **Phase 2**: Naive RAG baseline (`v1_naive`, `v0` reference scores).
- [x] **Phase 3**: Semantic & table-aware chunking, BM25 + ChromaDB + RRF (`v2_hybrid`).
- [x] **Phase 4**: HyDE, Multi-Query expansion, Cross-Encoder reranking (**MVP-1** — `80.0%` Hit@5 on `v1`).
- [x] **Phase 5**: Agentic RAG — LangGraph CRAG/Self-RAG, Multi-Hop decomposition, `v3_table_fixed` index, `v3_multihop_golden.json` (45 pairs).
- [x] **Phase 6**: Multi-Tenant Safety — pre-search company isolation, scope/injection guard, Presidio PII (`en_core_web_sm`), toxicity guard, `v4_safety_golden.json` (30 adversarial cases).
- [x] **Phase 7**: Unified `RAGPipeline`, dual-stream table RRF, 5-tier ablation, `results/comparison_table.md` (**MVP-2** — `75.6%` All-Hops / `91.7%` Single-Hop / `57.1%` Multi-Hop).
- [x] **Phase 8**: Ops trackers (`p50`/`p95`/`p99`, cost, error rate), `METRIC_REGISTRY`, `2σ` noise floor, `run_suite.py`, `.github/workflows/eval_gate.yml`.
- [x] **Phase 9**: FastAPI service, Presidio warm-up, interactive web dashboard (`GET /`), `docker-compose.yml`, stage-by-stage write-up (**MVP-3**).

---

## 🛠️ Technology Stack

| Layer | Technology | Role |
|---|---|---|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Local 384-dim dense embeddings (zero inference cost) |
| **Vector Store** | ChromaDB | Persistent embedded cosine similarity store (`v1_naive`, `v2_hybrid`, `v3_table_fixed`) |
| **Lexical Search** | `rank-bm25` (`BM25Okapi`) | Exact matching for dollar amounts, percentages, and GAAP terms |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-attention passage reranking |
| **LLM Inference** | Groq (`qwen/qwen3.8-27b` default) | Fast inference for generation, grading, rewriting, and decomposition |
| **Web Fallback** | `tavily-python` | Optional CRAG external search fallback |
| **Orchestration** | `langgraph` | State-machine CRAG & Self-RAG control flow |
| **Safety & PII** | `presidio-analyzer` / `presidio-anonymizer` (`en_core_web_sm`) | PII & API-key redaction with SEC benign whitelisting |
| **Evaluation** | DeepEval + custom harnesses + `tiktoken` | Component, multi-hop, safety, ops, and CI regression gating |
| **API & UI** | FastAPI + Uvicorn + static HTML/JS dashboard | REST endpoints, OpenAPI docs, interactive workbench |
| **Logging & CI** | Loguru + LangSmith (optional for LangGraph) + GitHub Actions | Rotating file/console logs and automated PR safety gating |

---

## 🚢 DevOps, CI/CD & Production Deployment

Full runbook: [deploy/DEPLOYMENT.md](deploy/DEPLOYMENT.md)

- **3-Job GitHub Actions Pipeline ([`.github/workflows/eval_gate.yml`](.github/workflows/eval_gate.yml)) — Passing `3 / 3`:**
  1. **`Tests & Safety Eval Gate`:** caches `~/.cache/huggingface`, runs all 66 `pytest` checks + `evals.harness.run_suite --safety-only`, and uploads eval artifacts.
  2. **`Secret & Dependency Scan (Trivy)`:** runs `aquasecurity/trivy-action@v0.36.0` filesystem scan across `vuln`, `secret`, and `misconfig`.
  3. **`Build, Scan & Push Image (GHCR)`:** builds the multi-stage image with Docker Buildx + GHA layer cache, runs a Trivy container scan on PRs, and publishes `ghcr.io/prvn-kumar01/finrag:latest` + `:sha-<commit>` on `main`.
- **Hardened Multi-Stage Container ([`Dockerfile`](Dockerfile), [`requirements-deploy.txt`](requirements-deploy.txt), [`.dockerignore`](.dockerignore)):** CPU-only PyTorch wheel, isolated `/opt/venv`, spaCy `en_core_web_sm`, non-root `appuser` (UID `10001`), dynamic `${PORT:-8000}`, Python `HEALTHCHECK`, optional `--build-arg PREBUILD_INDEX=1`, and idempotent index startup via [`scripts/bootstrap_index.py`](scripts/bootstrap_index.py).
- **Hardened Local Stack ([`docker-compose.yml`](docker-compose.yml)):** `no-new-privileges:true`, `cap_drop: [ALL]`, `2g` / `2.0` vCPU limits, `:ro` data mounts, named volumes (`finrag_vectorstores`, `finrag_hf_cache`), and `tmpfs /tmp`.
- **Kubernetes & Edge Proxy ([`deploy/k8s/`](deploy/k8s/), [`deploy/nginx.conf`](deploy/nginx.conf)):** Kustomize-ready `ConfigMap`, `Secret` template, zero-downtime `Deployment` (`maxUnavailable: 0`, startup/readiness/liveness probes, non-root `securityContext`), `Service`, and `HPA` (1–4 pods), paired with an Nginx config featuring security headers, `10r/m` rate limiting on `/api/`, and `120s` LLM timeouts.
- **Developer Workflow ([`Makefile`](Makefile)):** `make test`, `make eval-ci`, `make eval-full`, `make index`, `make serve`, `make docker-up`, and `make k8s-dry-run`.

```bash
# Pull the published GHCR image directly (set package visibility to Public if private)
docker pull ghcr.io/prvn-kumar01/finrag:latest

# Validate Kubernetes manifests offline
kubectl kustomize deploy/k8s/
```

---

## ⚠️ Known Caveats & Scope Notes

- **Filing coverage:** Currently includes 3 SEC **10-K** filings (`AAPL`, `MSFT`, `TSLA`)—no 10-Qs yet. Note that the local files in `data/processed/` are still named/tagged `FY2024` even though the downloaded SEC filings are Apple FY2025, Microsoft FY2026, and Tesla FY2025 (containing 3-year comparative columns including FY2024).
- **Eval mode:** The full 45-case ablation (`results/comparison_table.md`) and CI suite use deterministic retrieval & safety gates for reproducibility; live Groq generation was verified on a 5-query sample and live CRAG/Multi-Hop smoke checks.
- **GitHub Actions CI:** Runs 3 jobs (`pytest` + `--safety-only`, Trivy filesystem scan, and multi-stage Docker build/push to GHCR) because `vectorstores/` and `data/raw/` are gitignored; full 45-case retrieval gating runs locally or with mounted/cached indexes. Trivy currently runs in non-blocking audit mode (`exit-code: "0"`).
- **Docker:** The multi-stage `Dockerfile` builds and pushes cleanly in GitHub Actions; `docker compose up --build` has not been executed locally on this machine because Docker Desktop daemon is stopped.
- **Test hygiene:** `tests/integration/test_api.py` calls `POST /api/v1/eval/run` (`safety_only`), which overwrites `results/ci_suite_latest.{json,md}` locally.

---

## 📄 License

MIT License
