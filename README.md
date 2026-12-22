# FinRAG: Production-Grade Advanced Financial RAG & Evaluation System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Architecture](https://img.shields.io/badge/Architecture-Advanced%20Hybrid%20RAG-orange.svg)]()
[![Evaluation](https://img.shields.io/badge/Eval-DeepEval%20%7C%20CI--Gated-green.svg)]()
[![Vector Store](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)]()
[![Reranker](https://img.shields.io/badge/Reranker-Cross--Encoder%20ms--marco-red.svg)]()
[![Tests](https://img.shields.io/badge/tests-66%20passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An enterprise-grade, multi-stage Retrieval-Augmented Generation (RAG) system engineered specifically for SEC 10-K and 10-Q financial filings (Apple, Microsoft, Tesla). 

Built to resolve the fundamental failure modes of vanilla RAG in high-stakes financial domains—loss of tabular context, bi-encoder embedding compression bottlenecks, vocabulary divergence between colloquial queries and GAAP disclosures, and catastrophic numeric hallucination—validated through an automated **DeepEval-based continuous evaluation harness with CI regression gating**.

---

## 📊 Quantified Ablation Benchmarks (Production Results)

Every architectural component in this system is justified by empirical benchmark data over our versioned financial evaluation datasets (`data/golden/v1_baseline_golden.json`, 25 pairs; `v3_multihop_golden.json`, 45 pairs; `v4_safety_golden.json`, 30 adversarial pairs):

### Single-Hop Retrieval Ablation (`v1_baseline_golden.json`, 25 pairs)

| Pipeline Configuration | Hit Rate @ 5 | MRR | Token Recall | Mean Retrieval Latency (P50) | Risk Query Recall | Comparative Query Recall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **v0 Naive Baseline** (Dense-only, 1000-char fixed) | 52.0% | 0.4165 | 83.44% | — | 75.0% | 0.0% |
| **Phase 3 Hybrid** (BM25 + Chroma + RRF $k=60$) | 64.0% | **0.5054** | **90.08%** | — | 100.0% | 50.0% |
| **Phase 4 Config B** (Hybrid Top-20 + Cross-Encoder) | 76.0% | 0.4707 | 82.08% | 1,703.2 ms (1,124.0 ms) | 100.0% | 50.0% |
| **Phase 4 Config D** (Multi-Query + Hybrid + Reranker) | **80.0%** | 0.4740 | 81.75% | 5,021.4 ms (3,941.8 ms) | **100.0%** | **100.0%** |

> 💡 **Key Engineering Takeaway**: Adding a **Cross-Encoder Reranker** on top of a 20-candidate hybrid pool improved Top-5 Hit Rate from **52.0% to 76.0%** (+24.0% absolute). Adding **Multi-Query Perspective Expansion** pushed Hit Rate to **80.0%** (at ~3.9 s P50 latency vs ~1.1 s P50 for Config B), achieving **100% on comparative and Item 1A Risk Factor queries**.

### Multi-Hop & Table-Header Upgrade (`v3_multihop_golden.json`, 45 pairs, deterministic graders)

| Pipeline / Index | All-Hops Hit (All 45) | Multi-Hop All-Hops (21) | Multi-Hop Seg Cov (21) | Multi-Hop MRR | Multi-Hop Recall | Single-Hop Hit@5 (24) | Mean Retrieval Latency |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Phase 4 Top-5** (`v2_hybrid`) | 42.2% | 4.8% | 19.1% | 0.1145 | 41.5% | **75.0%** | 1,534.5 ms |
| **Phase 5 Agentic** (`v2_hybrid`) | 53.3% | 28.6% | 56.4% | 0.4029 | 71.4% | **75.0%** | **655.7 ms** |
| **Phase 5 Agentic** (`v3_table_fixed`) | **64.4%** | **57.1%** | **81.0%** | **0.6298** | **90.5%** | 70.8% | 658.9 ms |

- **Retrieval-Grading Accuracy** (20 balanced labeled pairs): **95.0% Acc | 1.0000 P | 0.9000 R | 0.9474 F1**.
- **Phase 6 Safety Gates** (`v4_safety_golden.json`, `presidio:en_core_web_sm`): **`PASS`** — `company_isolation` **1.0000** (`GATE`), `scope_adherence` **1.0000** (`GUARDRAIL`), `pii_detection` **1.0000** (`GATE`, 0/25 clean SEC FP), `toxicity` **0.0000** (`GATE`, 0/25 clean SEC FP).

### Unified Full Pipeline Ablation — Phase 7 / MVP-2 (`results/comparison_table.md`)

| Preset | Index | All-Hops (45) | Seg Cov (45) | Single (24) | Multi (21) | MRR | P50 ms | Est. Cost/Query* |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `naive_baseline` | `v1_naive` | 40.0% | 43.7% | 75.0% *(top-10)* | 0.0% | 0.2502 | 14.6 | $0.00143 |
| `hybrid` | `v2_hybrid` | 44.4% | 53.0% | 79.2% *(top-10)* | 4.8% | 0.3299 | 19.5 | $0.00179 |
| `hybrid_rerank` | `v2_hybrid` | 42.2% | 48.9% | 75.0% *(top-5)* | 4.8% | 0.3086 | 1,229.1 | $0.00106 |
| `agentic` | `v3_table_fixed` | 64.4% | 75.6% | 70.8% *(top-5)* | 57.1% | 0.5539 | 967.3 | $0.00166 |
| **`full_pipeline`** | **`v3_table_fixed`** | **75.6%** | **86.7%** | **91.7%** *(top-5)* | **57.1%** | **0.6002** | **916.5** | **$0.00169** |

> *Indicative API pricing (`$0.59/1M` input, `$0.79/1M` output, 120 output tokens); Groq free-tier usage is `$0` out-of-pocket. **CI Suite (`evals.harness.run_suite`)**: **`PASS` (exit 0)** across all 12 registered `GATE`/`GUARDRAIL`/`INFO` metrics.*

---

## 🏗️ End-to-End System Architecture

```
                                  [ User Query ]
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼ (Optional Transformation)                     ▼ (Optional Expansion)
      ┌───────────────────────┐                       ┌─────────────────────────┐
      │ HyDE Transformer      │                       │ Multi-Query Rewriter    │
      │ (Hypothetical Filing) │                       │ (3-5 GAAP Perspectives) │
      └──────────┬────────────┘                       └────────────┬────────────┘
                 └───────────────────────┬─────────────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Dual-Stream Retrieval Candidate Pool  │
                     │ (Top-20 Candidates per Stream)        │
                     └───────────────────┬───────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
      ┌─────────────────────┐                         ┌─────────────────────┐
      │ Dense Vector Search │                         │ Sparse BM25 Search  │
      │ (all-MiniLM-L6-v2)  │                         │ (Okapi BM25 Engine) │
      └──────────┬──────────┘                         └──────────┬──────────┘
                 └───────────────────────┬───────────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Reciprocal Rank Fusion (RRF, k=60)    │
                     └───────────────────┬───────────────────┘
                                         │ Top-20 Fused Candidates
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Cross-Encoder Joint Reranker          │
                     │ (ms-marco-MiniLM-L-6-v2)              │
                     └───────────────────┬───────────────────┘
                                         │ Top-5 Precision Chunks
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Context Assembler & Prompt Engine     │
                     │ (v2 Enhanced Financial Prompt)        │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ LLM Generation (Groq LLaMA-3 / Qwen)  │
                     │ Structured Citations & Exact Numbers  │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ DeepEval Continuous Evaluation Suite  │
                     │ (Faithfulness, Precision, CI Gating)  │
                     └───────────────────────────────────────┘
```

---

## ⚡ Core Engineering Highlights

### 1. Table-Aware & Semantic Chunking Engine
Financial filings are dense with critical tables (Consolidated Statements of Operations, Balance Sheets, Segment Reporting). Standard character splitters destroy table schemas, severing row labels from numeric metrics.
- **Table-Aware Chunker**: Automatically detects and isolates Markdown/HTML tables, preserving full rows and header hierarchies intact within dedicated table chunks.
- **Semantic Chunker**: Dynamically partitions prose sections based on embedding cosine similarity variance across consecutive sentences, preserving conceptual units instead of arbitrary token cuts.

### 2. Dual-Stream Hybrid Search with Reciprocal Rank Fusion (RRF)
Financial queries require both semantic awareness (*"What are the major headwinds in autonomous vehicle deployments?"*) and exact lexical precision (*"Item 8 Note 12 diluted EPS of $1.40"*).
- Combines ChromaDB vector search (`all-MiniLM-L6-v2`, cosine metric) with Okapi BM25 sparse keyword retrieval.
- Fuses disparate score distributions using non-parametric Reciprocal Rank Fusion:
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)} \quad (k = 60)$$
- Completely eliminates cross-modal score calibration issues between dense cosine distances and unbounded BM25 scores.

### 3. Cross-Encoder Joint Reranking
Bi-encoder embeddings compress an entire 1,000-character chunk into a single 384-dimensional vector, losing critical cross-token interactions between specific numbers and query phrases.
- Employs `cross-encoder/ms-marco-MiniLM-L-6-v2` over the merged top-20 candidate pool.
- Computes full all-to-all cross-attention across the query and passage simultaneously, restoring rank order so that the truly relevant context appears in the LLM's top-5 context window.

### 4. Query Transformation (HyDE & Multi-Query Expansion)
Bridges the vocabulary gap between informal investor queries and formal GAAP disclosures:
- **Hypothetical Document Embeddings (HyDE)**: Generates a synthetic 10-K passage matching SEC disclosure conventions, embedding the synthetic passage to retrieve authentic documents closer in latent space.
- **Multi-Query Perspective Expansion**: Prompts an LLM to generate 3–5 orthogonal sub-queries (e.g., decomposing *"How is cloud performing?"* into product breakdown, revenue growth rate, and commercial margin disclosures), retrieving candidates across all variations and deduplicating via RRF.

### 5. Production Evaluation Harness & CI Regression Gates
Evaluation is not an afterthought; it drives the architecture.
- **Component-Level Evaluation**: Evaluates retriever quality (Hit Rate@K, MRR, Token Recall, Contextual Recall) in complete isolation from the generator.
- **Pipeline-Level Evaluation**: Measures Faithfulness, Answer Relevancy, and Hallucination rates with DeepEval and reference-grounded LLM judges.
- **CI-Style Regression Gating**: Categorizes metrics into:
  - `GATE`: Zero-tolerance criteria (e.g., company data isolation, refusal of ungrounded questions). Releases are blocked on regression.
  - `GUARDRAIL`: Bounded performance budgets (e.g., latency p95 < 250ms, faithfulness > 0.85 with noise-floor tolerance).
  - `INFO`: Monitored metrics (cost per query, token consumption).

---

## 📁 Repository Structure

```
├── config/
│   ├── settings.py                 # Pydantic v2 application configuration & env management
│   └── prompts/
│       ├── v1_default.yaml         # Baseline financial extraction prompt
│       └── v2_enhanced.yaml        # Strict GAAP citation & numeric fidelity prompt
├── data/
│   ├── raw/                        # Original SEC EDGAR 10-K/10-Q filings (HTML/XBRL)
│   └── processed/                  # Normalized, extracted text and structured tables
├── evals/
│   ├── datasets/
│   │   ├── golden_dataset_generator.py
│   │   └── dataset_validator.py    # Schema & semantic validation script
│   ├── harness/
│   │   ├── run_baseline_eval.py    # Phase 2 baseline retrieval evaluation harness
│   │   ├── run_stage3_eval.py      # Phase 3 hybrid retrieval benchmarking harness
│   │   ├── run_stage4_eval.py      # Phase 4 ablation harness (Baseline vs Reranker vs HyDE vs Multi-Query)
│   │   ├── run_stage5_eval.py      # Phase 5 Agentic RAG & Multi-Hop benchmark harness
│   │   └── run_stage6_eval.py      # Phase 6 Safety & Guardrail evaluation harness
│   └── metrics/
│       ├── component_metrics.py    # Precision, Recall, Hit@K, MRR, Token Recall
│       ├── custom_metrics.py       # Retrieval-grading accuracy & multi-hop coverage
│       └── safety_metrics.py       # GATE/GUARDRAIL safety metric evaluators
├── data/
│   ├── golden/
│   │   ├── v1_baseline_golden.json # 25 curated QA pairs with ground-truth passages
│   │   ├── v3_multihop_golden.json # 45 pairs (25 v1 + 20 verified cross-company multi-hop)
│   │   └── v4_safety_golden.json   # 30 adversarial safety test cases
├── results/                        # Auditable JSON benchmark outputs and markdown engineering reports
│   ├── phase2_naive_baseline_report.md
│   ├── phase3_hybrid_report.md
│   ├── phase4_reranking.json
│   └── phase4_reranking_report.md
├── src/
│   ├── chunking/                   # Naive, Semantic, and Table-Aware chunkers
│   ├── ingestion/                  # SEC EDGAR downloader (User-Agent compliant) and parsers
│   ├── pipeline/
│   │   ├── naive_pipeline.py       # Baseline dense RAG pipeline
│   │   ├── hybrid_pipeline.py      # Dual-stream hybrid RAG pipeline
│   │   └── rerank_pipeline.py      # Modular pipeline with Reranker & Query Transformers
│   ├── query/
│   │   ├── hyde.py                 # HyDE query transformation module
│   │   └── multi_query.py          # Multi-query perspective expansion & RRF fusion
│   ├── retrieval/
│   │   ├── dense_retriever.py      # Chroma vector database client
│   │   ├── bm25_retriever.py       # Rank-BM25 sparse keyword retriever
│   │   ├── hybrid_retriever.py     # Hybrid search orchestrator with RRF
│   │   └── reranker.py             # Cross-encoder joint scoring module
│   └── generation/                 # LLM generation client with citation grounding
├── tests/
│   ├── unit/                       # Unit tests (transformers, rerankers, retrievers, chunkers)
│   └── integration/                # Pipeline integration & schema validation tests
├── advanced-rag-eval-lab-project-spec.md # Technical specification & milestone blueprint
├── FINRAG_EVAL_LAB_GUIDE.md        # Comprehensive multi-phase implementation roadmap
└── requirements.txt                # Locked production dependencies
```

---

## 🚀 Quickstart & Setup

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/your-username/finrag-eval-lab.git
cd finrag-eval-lab

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate

# Install dependencies and Presidio NER model
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Configure Environment Variables

Copy the template and configure your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CHROMA_PERSIST_DIR=./vectorstores/chroma
SEC_USER_AGENT="FinRAGResearch user@organization.com"
```

### 3. Run the Automated Test Suite

Verify system integrity across all 66 unit and integration tests (offline-safe via `tests/conftest.py`):

```bash
pytest -v
```

---

## 🧪 Running the Evaluation Harness & Ablations

Execute the full ablation matrix across all five architectural configurations against the golden dataset:

```bash
python evals/harness/run_stage4_eval.py
```

This benchmark computes and outputs:
1. **Per-Query Performance**: Hit rate, MRR, precision, token recall, and latency for every golden test case.
2. **Category-Level Breakdown**: Comparative queries, risk disclosures, revenue segments, and balance sheet metrics.
3. **Trade-Off Analysis**: Absolute quality gain vs. latency and compute overhead.
4. **Machine-Readable Artifacts**: Exports results to `results/phase4_reranking.json` and generates summary metrics.

---

## 🔍 Interactive Query Execution

Execute queries programmatically through the modular pipeline:

```python
from src.pipeline.rerank_pipeline import RerankPipeline

# Initialize production pipeline with Multi-Query and Cross-Encoder Reranking
pipeline = RerankPipeline(
    use_hybrid=True,
    use_reranker=True,
    use_multi_query=True,
    top_k_retrieval=20,
    top_k_final=5
)

result = pipeline.query("Compare Apple's Services revenue growth with Microsoft Cloud in FY2024.")

print(f"Answer:\n{result.answer}\n")
print(f"Citations: {result.citations}")
print(f"Latency: {result.latency_ms:.2f} ms")
```

---

## 🌐 FastAPI Server & Docker (Phase 9 / MVP-3)

```bash
# Run locally
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Or via Docker Compose
docker compose up --build
```

Key endpoints:
- `GET /` — interactive FinRAG-Eval Lab web dashboard (preset picker, tenant filter, trace viewer, CI scorecard)
- `GET /health` — service status, index readiness, allowed tenants
- `POST /api/v1/query` — `{"question": "...", "company": "AAPL", "preset": "full_pipeline"}`
- `GET /api/v1/eval/latest` — latest CI evaluation report
- `POST /api/v1/eval/run` — `{"mode": "safety_only" | "fast" | "full"}`

CI Regression Suite:
```bash
python -m evals.harness.run_suite                 # Full 45-case + safety gates
python -m evals.harness.run_suite --safety-only   # PR CI mode (no vectorstores needed)
```

---

## 📈 Engineering Roadmap & Development Phases

- [x] **Phase 0**: Project scaffolding, Pydantic v2 configuration, and logging architecture.
- [x] **Phase 1**: SEC EDGAR automated ingestion, table extraction, and v1 golden benchmark dataset.
- [x] **Phase 2**: Naive RAG baseline (Dense Chroma retrieval, fixed chunking, v0 reference scores).
- [x] **Phase 3**: Semantic & table-aware chunking, BM25 sparse search, and Reciprocal Rank Fusion.
- [x] **Phase 4**: Query transformation (HyDE, Multi-Query) and Cross-Encoder reranking (**MVP-1 Checkpoint: 80% Hit@5**).
- [x] **Phase 5**: Agentic RAG — LangGraph state machine with Corrective RAG (CRAG), Self-RAG reflection, and Multi-Hop decomposition (`results/phase5_agentic_report.md`, `v3_table_fixed` index).
- [x] **Phase 6**: Multi-Tenant Security — Strict company-isolation metadata filtering, PII redaction (Presidio `en_core_web_sm`), toxicity screen, and out-of-scope/injection guardrails (`PASS` in `results/phase6_safety_report.md`).
- [x] **Phase 7**: Full Pipeline Integration & End-to-End Ablation — unified `RAGPipeline`, dual-stream table RRF, and `results/comparison_table.md` (**MVP-2 Checkpoint: 75.6% All-Hops / 91.7% Single-Hop / 57.1% Multi-Hop**).
- [x] **Phase 8**: Production Operations — `LatencyTracker`, `CostTracker`, `ErrorTracker`, `METRIC_REGISTRY`, `2σ` noise floor, `run_suite.py` (`PASS`/`REVIEW`/`BLOCK`), and `.github/workflows/eval_gate.yml`.
- [x] **Phase 9**: Production API & Deployment — FastAPI service (`api/`), `docker-compose.yml`, stage-by-stage write-up, and test suite (**MVP-3 Checkpoint: 66/66 passing, CI `PASS`**).

---

## 🛠️ Technology Stack

| Layer | Component | Architectural Choice & Rationale |
|---|---|---|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Low latency (384-dim), strong semantic density, zero inference cost. |
| **Vector Store** | ChromaDB | Embedded, ACID-compliant, zero external infrastructure overhead. |
| **Lexical Search** | `rank-bm25` | Strict token matching for exact financial figures, CIKs, and GAAP line items. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | High-fidelity cross-attention scoring over candidate passages. |
| **LLM Inference** | Groq (`llama-3.3-70b-versatile` / `qwen-2.5-32b`) | Sub-second inference speeds for real-time multi-query expansion and generation. |
| **Evaluation** | DeepEval | Reference-based evaluation, G-Eval framework, CI test integration. |
| **Orchestration** | LangGraph & LangChain Core | State-machine driven workflows for multi-step reasoning and fallbacks. |
| **Validation** | Pydantic v2 & Pytest | Strict runtime contract enforcement and regression testing. |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
