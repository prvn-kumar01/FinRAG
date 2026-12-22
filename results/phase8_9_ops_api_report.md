# Phases 8 & 9 — Ops, CI Regression Harness, FastAPI & Deployment: Report (MVP-3)

> **Project**: FinRAG-Eval Lab  
> **Phases**: 8 (Ops, Cost Tracking & Regression Gates) + 9 (API Layer, Docker & Polish)  
> **Milestone**: **MVP-3 (Deployment-Ready Checkpoint — 10/10 Phases Complete)**  
> **Date**: December 2026  

---

## 1. Phase 8 Summary — Ops, Metric Registry & CI Regression Gates

| Component | File | Purpose |
|---|---|---|
| Ops Metrics | `evals/metrics/ops_metrics.py` | `LatencyTracker` (per-stage `p50`/`p95`/`p99`), `CostTracker` (`tiktoken`-backed indicative USD cost), `ErrorTracker` (`error_rate`) |
| Metric Registry | `evals/harness/metric_registry.py` | 15 registered metrics classified into `GATE` (`BLOCK`/exit `1`), `GUARDRAIL` (`REVIEW`/exit `0`), and `INFO` (`PASS`) |
| Noise Floor | `evals/harness/noise_floor.py` | Computes `mean`, `std_dev`, and `2 * std_dev` tolerance across repeated runs (`N >= 2`) |
| Report Generator | `evals/reports/report_generator.py` | Renders CI Markdown tables showing values, thresholds, baseline deltas, tolerances, and ops stats |
| CI Runner | `evals/harness/run_suite.py` | Supports `--safety-only`, `--fast`, full 45-case mode, and `--noise-runs N`; outputs `results/ci_suite_latest.{json,md}` |
| GitHub Actions | `.github/workflows/eval_gate.yml` | Installs deps + `en_core_web_sm`, runs `pytest -v`, runs `run_suite --safety-only`, uploads eval artifacts |

### Full CI Suite Run (`results/ci_suite_latest.json`) — Verdict: **`PASS` (exit `0`)**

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
| `retrieval_latency_p95_ms` | `GUARDRAIL` | `1480.27` | `<= 2500.00` | **PASS** |
| `retrieval_latency_p50_ms` | `INFO` | `963.17` | `<= 1500.00` | **PASS** |
| `cost_per_query_usd` | `INFO` | `0.0019` | `<= 0.0100` | **PASS** |

---

## 2. Phase 9 Summary — FastAPI Layer, Docker & Portfolio Polish

| Component | File | Endpoints / Responsibility |
|---|---|---|
| Schemas | `api/models/request.py`, `api/models/response.py` | Pydantic v2 contracts for `/health`, `/api/v1/query`, `/api/v1/eval/{latest,run}` |
| Health Route | `api/routes/health.py` | `GET /health` (status, version, preset, `index_ready`, allowed companies) |
| Query Route | `api/routes/query.py` | `POST /api/v1/query` (cached pipeline, ticker validation -> HTTP 400, blocked safety probes -> structured HTTP 200 refusal) |
| Eval Route | `api/routes/eval.py` | `GET /api/v1/eval/latest`, `POST /api/v1/eval/run` (`safety_only` / `fast` / `full`) |
| App Entrypoint | `api/main.py` | FastAPI app with `lifespan` preload, CORS, and OpenAPI docs (`/docs`) |
| Containerization | `Dockerfile`, `docker-compose.yml` | Installs `requirements.txt` + `en_core_web_sm`, exposes `8000`, mounts `data/`/`vectorstores/`/`results/`, adds `/health` healthcheck |
| Stage Write-Up | `results/comparison_table.md` | Full Hypothesis → Result → Decision → Tradeoff summary across Phases 2–9 |
| Tests | `tests/unit/test_ops_and_ci.py`, `tests/integration/test_api.py` | **66 / 66** tests green across the entire repo |

### Honest Verification Note
- All **66/66** pytest tests (including FastAPI `TestClient` integration tests for `/health`, `/api/v1/query`, `/api/v1/eval/latest`, and `/api/v1/eval/run`) and the full 45-case `run_suite` passed (`PASS`, exit `0`).
- `docker build` / `docker compose up` was **not executed** in this environment; verify container build locally with `docker compose up --build`.
- GitHub Actions runs `pytest` + `run_suite --safety-only` because `vectorstores/` and `data/raw/` are gitignored; full retrieval gating runs locally or when indexes are mounted/cached.

---

## 3. Reproduction Commands

```bash
# 1. Full test suite (66 tests)
.venv\Scripts\python.exe -m pytest -v

# 2. CI regression suite (full 45-case + safety gates)
.venv\Scripts\python.exe -m evals.harness.run_suite

# 3. CI-safe PR gate (no vectorstore required)
.venv\Scripts\python.exe -m evals.harness.run_suite --safety-only

# 4. Run FastAPI server locally
.venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# 5. Or run with Docker Compose
docker compose up --build
```
