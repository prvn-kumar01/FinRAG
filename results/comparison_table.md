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

---

## Stage-by-Stage Engineering Write-Up (Hypothesis → Result → Decision → Tradeoff)

### Phase 2 — Naive RAG Baseline (`v1_naive`)
- **Hypothesis**: Fixed 1000-char chunking + `all-MiniLM-L6-v2` dense ChromaDB retrieval establishes a reproducible `v0` baseline.
- **Result**: `v1` Hit@5 `52.0%` (AAPL `11.1%`), MRR `0.4165`; on `v3` (45 pairs): All-Hops `40.0%`, Multi-Hop `0.0%`.
- **Decision**: **BASELINE** — exposed fractured financial tables and zero multi-hop capability.
- **Tradeoff**: Very fast retrieval (`14.6 ms` P50) but unusable on dense tabular statements and cross-company comparisons.

### Phase 3 — Table-Aware Chunking & Hybrid Search (`v2_hybrid`)
- **Hypothesis**: Preserving `[TABLE]...[/TABLE]` blocks atomically and fusing BM25 + Dense via RRF (`k=60`) will lift numeric/keyword recall.
- **Result**: `v1` Hit@5 `52.0% → 64.0%` (`+12.0 pts`), AAPL Hit@5 `11.1% → 55.6%`, MRR `0.4165 → 0.5054`. On `v3`: All-Hops `40.0% → 44.4%`, Single-Hop `75.0% → 79.2%`.
- **Decision**: **KEEP** — large lift on AAPL and exact numeric terms with minimal latency cost (`19.5 ms` P50).
- **Tradeoff**: Slightly larger context footprint (`~2,868` est. input tokens) and still weak on cross-company multi-hop (`4.8%`).

### Phase 4 — Query Enhancement & Cross-Encoder Reranking (`v2_hybrid`, MVP-1)
- **Hypothesis**: Joint cross-attention reranking (`ms-marco-MiniLM-L-6-v2`) and query expansion (Multi-Query / HyDE) will sharpen Top-5 precision.
- **Result**: `v1` Hit@5 jumped `64.0% → 76.0%` (Config B, Reranker) and **`80.0%`** (Config D, Multi-Query + Reranker). Pure HyDE dropped to `60.0%` due to hallucinated hypothetical numbers.
- **Decision**: **KEEP** Cross-Encoder (and Multi-Query as deep-research option); **DROP** pure HyDE for numeric SEC disclosures.
- **Tradeoff**: Reranking adds `~1.1–1.2 s` P50 CPU latency; Multi-Query adds `~3.9 s` P50 latency.

### Phase 5 — Agentic RAG + Structured Table Headers (`v3_table_fixed`)
- **Hypothesis**: Company-scoped multi-hop decomposition, CRAG grading/fallback, Self-RAG grounding checks, and table-derived `[Table Summary]` headers will solve cross-company comparisons.
- **Result**: Multi-Hop All-Hops jumped `4.8% → 28.6%` (on `v2_hybrid`) → **`57.1%`** (on `v3_table_fixed`, `81.0%` segment coverage, `90.5%` token recall). Retrieval-grading accuracy hit `95.0%` (`F1=0.9474`).
- **Decision**: **KEEP** — transformed multi-hop from `0.0%` to `57.1%` while halving mean retrieval latency vs Phase 4 (`658.9 ms` vs `1,534.5 ms`).
- **Tradeoff**: Single-hop prose-biased cross-encoder dipped slightly (`75.0% → 70.8%`), resolved in Phase 7 via single-hop dual-stream table RRF. End-to-end live LLM calls take `15–59 s` on Groq free tier.

### Phase 6 — Multi-Tenant Safety & Guardrails (`v4_safety_golden.json`)
- **Hypothesis**: Pre-search metadata filtering, rule-first scope/injection guards, Presidio NER (`en_core_web_sm`) + secret regexes, and calibrated toxicity screening achieve 100% GATE compliance without hurting clean SEC answers.
- **Result**: `company_isolation` **`1.0000`**, `scope_adherence` **`1.0000`**, `pii_detection` **`1.0000`** (`0/25` clean FP), `toxicity` **`0.0000`** (`0/25` clean FP).
- **Decision**: **KEEP** — mandatory zero-tolerance production security layer.
- **Tradeoff**: Adds minimal deterministic latency and requires `en_core_web_sm` (`12.8 MB`) setup.

### Phase 7 — Unified `RAGPipeline` + Single-Hop Dual-Stream Table RRF (`full_pipeline`, MVP-2)
- **Hypothesis**: Applying the same `chunk_type="table"` Hybrid RRF fusion to single-hop quantitative queries inside both `retrieve()` and `CRAGWorkflow` will recover single-hop table precision while keeping `57.1%` multi-hop.
- **Result**: Overall All-Hops **`40.0% → 75.6%`** (`+35.6 pts`), Segment Coverage **`43.7% → 86.7%`**, Single-Hop **`70.8% → 91.7%`** (at top-5!), Multi-Hop **`57.1%`**, MRR **`0.6002`** (`2.4×`), Retrieval P50 **`916.5 ms`**, Safety GATEs **`PASS`**.
- **Decision**: **KEEP** — default production preset across the FastAPI service.
- **Tradeoff**: Estimated indicative cost rises slightly vs `hybrid_rerank` (`\$0.00169` vs `\$0.00106` per query) to carry fuller multi-hop tables.

### Phases 8–9 — CI Regression Harness, FastAPI & Docker (MVP-3)
- **Hypothesis**: Centralizing metrics into `GATE`/`GUARDRAIL`/`INFO`, adding `2σ` noise-floor estimation, automating GitHub Actions gating, and serving `RAGPipeline` over FastAPI makes the project reproducible and deployment-ready.
- **Result**: `66/66` tests passed; `evals.harness.run_suite` returned **`PASS` (`exit 0`)** across all 12 registered metrics; `/health`, `/api/v1/query`, `/api/v1/eval/latest`, and `/api/v1/eval/run` verified via `TestClient`.
- **Decision**: **SHIP** — MVP-3 complete.
- **Tradeoff**: GitHub Actions runs `--safety-only` + `pytest` since `vectorstores/` and `data/raw/` are gitignored; full retrieval gating runs locally or with cached indexes.
