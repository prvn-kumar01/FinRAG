# FinRAG-Eval Lab — Complete Project Guide

### Production-Grade Advanced RAG + Evaluation Harness for Financial Filings

> **Purpose**: This document is the **single source of truth** for building FinRAG-Eval Lab from Phase 0 through Phase 9. Every phase includes objectives, concepts, implementation steps, file-by-file guidance, evaluation criteria, and a Definition of Done. Refer back to this document at every stage.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture & Design Decisions](#2-architecture--design-decisions)
3. [Tech Stack & Dependencies](#3-tech-stack--dependencies)
4. [Project Structure](#4-project-structure)
5. [Golden Dataset Strategy](#5-golden-dataset-strategy)
6. [Evaluation Framework Reference](#6-evaluation-framework-reference)
7. [Phase 0 — Foundation & Project Setup](#phase-0--foundation--project-setup)
8. [Phase 1 — Data Acquisition & Preprocessing](#phase-1--data-acquisition--preprocessing)
9. [Phase 2 — Naive RAG Baseline](#phase-2--naive-rag-baseline)
10. [Phase 3 — Advanced Chunking & Hybrid Search](#phase-3--advanced-chunking--hybrid-search)
11. [Phase 4 — Query Enhancement & Reranking](#phase-4--query-enhancement--reranking)
12. [Phase 5 — Agentic RAG (CRAG / Self-RAG / Multi-Hop)](#phase-5--agentic-rag-crag--self-rag--multi-hop)
13. [Phase 6 — Multi-Tenant Safety & Guards](#phase-6--multi-tenant-safety--guards)
14. [Phase 7 — Full Pipeline Integration & Benchmark](#phase-7--full-pipeline-integration--benchmark)
15. [Phase 8 — Ops, Cost Tracking & Regression Harness](#phase-8--ops-cost-tracking--regression-harness)
16. [Phase 9 — API Layer, Deployment & Portfolio Polish](#phase-9--api-layer-deployment--portfolio-polish)
17. [Index Versioning Strategy](#17-index-versioning-strategy)
18. [Prompt Management Strategy](#18-prompt-management-strategy)
19. [Interview Prep Cheat Sheet](#19-interview-prep-cheat-sheet)
20. [Appendix — Quick Reference Tables](#20-appendix--quick-reference-tables)

---

## 1. Project Overview

### What We're Building

A **multi-company financial filings assistant** built over SEC 10-K/10-Q filings that answers questions about revenue, growth, risk factors, and financial metrics. The system is built **incrementally** through Advanced RAG techniques, with **every addition validated** by a DeepEval-based production evaluation harness with CI-style gating.

### Three Goals

| # | Goal | How This Project Achieves It |
|---|---|---|
| 1 | **Revise RAG & Advanced RAG concepts** | Implement each technique from scratch, compare against baseline |
| 2 | **Build production-grade evaluation practice** | Component, pipeline, application, and ops-level evals with CI gating |
| 3 | **AI Engineer interview readiness** | Produce concrete, defensible numbers with before/after comparisons |

### Minimum Viable Milestones

| Milestone | Phase | What You Can Show |
|---|---|---|
| **MVP-1 (Portfolio-Ready)** | After Phase 4 | Naive to Advanced RAG with quantified improvements, working eval harness |
| **MVP-2 (Production-Ready)** | After Phase 7 | Full pipeline with safety, ops monitoring, and CI regression gates |
| **MVP-3 (Deployment-Ready)** | After Phase 9 | Dockerized API with GitHub Actions CI, complete documentation |

---

## 2. Architecture & Design Decisions

### High-Level Pipeline

```
SEC EDGAR Filings (HTML/XBRL)
        |
        v
+--------------------------------------------------+
|           INGESTION & PREPROCESSING               |
|  edgar_downloader -> html_parser -> preprocessor   |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|              CHUNKING LAYER                       |
|  naive (Phase 2) -> semantic + table-aware (Ph 3) |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|           COMPANY ISOLATION FILTER                |
|  metadata filtering at retrieval level (Phase 6)  |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|              RETRIEVAL LAYER                      |
|  dense (Ph 2) -> hybrid BM25+dense+RRF (Ph 3)    |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|          QUERY TRANSFORMATION                     |
|  HyDE + multi-query rewriting (Phase 4)           |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|              RERANKING                            |
|  cross-encoder bge-reranker (Phase 4)             |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|        RETRIEVAL GRADING + FALLBACK               |
|  CRAG / Self-RAG / multi-hop (Phase 5)            |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|         GENERATION (LLM + Citations)              |
|  Groq Llama-3 with structured prompts             |
+-------------------------+------------------------+
                          |
                          v
+--------------------------------------------------+
|          DEEPEVAL EVALUATION HARNESS              |
|  component -> pipeline -> safety -> ops -> CI gate |
+--------------------------------------------------+
```

### Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Company isolation placement** | At retrieval level (before search) | More efficient and safer than post-reranking filtering; prevents cross-tenant data from ever entering the pipeline |
| **Eval-first development** | Every technique measured against baseline | Prevents "vibe-checking"; produces defensible claims |
| **Index versioning** | Separate Chroma collections per phase | Enables side-by-side comparison without rebuilding |
| **Prompt versioning** | YAML files with version tags | Enables prompt A/B testing alongside retrieval changes |
| **Local-first stack** | Chroma/FAISS, rank_bm25, local models | Zero cloud cost; reproducible on any machine |

---

## 3. Tech Stack & Dependencies

### Core Dependencies

```txt
# requirements.txt — FULL PROJECT (install incrementally per phase)

# === Phase 0: Foundation ===
python-dotenv==1.1.0
pyyaml>=6.0
loguru>=0.7

# === Phase 1: Data Pipeline ===
sec-edgar-downloader>=5.0
edgartools>=2.0
beautifulsoup4>=4.12
lxml>=5.0
unstructured>=0.15
pandas>=2.2

# === Phase 2: Naive RAG Baseline ===
langchain>=0.3
langchain-community>=0.3
langchain-groq>=0.2
langchain-huggingface>=0.1
sentence-transformers>=3.0
chromadb>=0.5
groq>=0.11

# === Phase 3: Hybrid Search ===
rank-bm25>=0.2.2

# === Phase 4: Query Enhancement & Reranking ===
# (cross-encoder model downloaded via sentence-transformers)

# === Phase 5: Agentic RAG ===
langgraph>=0.2
tavily-python>=0.5

# === Phase 6: Safety ===
presidio-analyzer>=2.2
presidio-anonymizer>=2.2

# === Phase 7-8: Eval & Ops ===
deepeval>=1.0
ragas>=0.2
tiktoken>=0.7

# === Phase 9: API & Deployment ===
fastapi>=0.115
uvicorn>=0.32
httpx>=0.27

# === Dev Tools ===
pytest>=8.0
jupyter>=1.0
black>=24.0
ruff>=0.6
```

### Model Choices

| Purpose | Model | Provider | Cost |
|---|---|---|---|
| **Generation** | `llama-3.1-70b-versatile` or `llama-3.3-70b-versatile` | Groq | Free tier (rate-limited) |
| **Embeddings** | `all-MiniLM-L6-v2` (Phase 2), `BAAI/bge-base-en-v1.5` (Phase 3+) | HuggingFace (local) | Free |
| **Reranker** | `BAAI/bge-reranker-base` | HuggingFace (local) | Free |
| **Eval Judge** | `llama-3.1-70b-versatile` or `gpt-4o-mini` | Groq / OpenAI | Free / Low cost |

### API Keys Required

| Service | Env Variable | When Needed | How to Get |
|---|---|---|---|
| Groq | `GROQ_API_KEY` | Phase 2+ | https://console.groq.com/keys |
| Tavily (optional) | `TAVILY_API_KEY` | Phase 5 (CRAG fallback) | https://tavily.com |
| OpenAI (optional) | `OPENAI_API_KEY` | If using GPT as eval judge | https://platform.openai.com |
| Langfuse (optional) | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Observability | https://langfuse.com |

---

## 4. Project Structure

```
finrag-eval-lab/
|
+-- README.md                          # Project overview & results summary
+-- FINRAG_EVAL_LAB_GUIDE.md           # This document
+-- requirements.txt                   # Full dependency list
+-- .env.example                       # Template for environment variables
+-- .gitignore
+-- Dockerfile
+-- docker-compose.yml
|
+-- config/
|   +-- __init__.py
|   +-- settings.py                    # Centralized configuration
|   +-- prompts/
|       +-- v1_baseline.yaml           # Phase 2 prompts
|       +-- v2_enhanced.yaml           # Phase 4 prompts
|       +-- v3_agentic.yaml            # Phase 5 prompts
|
+-- data/
|   +-- raw/                           # Downloaded SEC filings (git-ignored)
|   |   +-- AAPL/
|   |   +-- MSFT/
|   |   +-- TSLA/
|   +-- processed/                     # Cleaned documents (JSON)
|   |   +-- AAPL/
|   |   +-- MSFT/
|   |   +-- TSLA/
|   +-- golden/                        # Golden QA datasets
|       +-- v1_baseline_golden.json
|       +-- v2_retrieval_golden.json
|       +-- v3_multihop_golden.json
|       +-- v4_safety_golden.json
|
+-- src/
|   +-- __init__.py
|   +-- ingestion/                     # Phase 1
|   |   +-- __init__.py
|   |   +-- edgar_downloader.py
|   |   +-- html_parser.py
|   |   +-- table_extractor.py
|   |   +-- preprocessor.py
|   +-- chunking/                      # Phase 2-3
|   |   +-- __init__.py
|   |   +-- base_chunker.py
|   |   +-- naive_chunker.py
|   |   +-- semantic_chunker.py
|   |   +-- table_aware_chunker.py
|   +-- retrieval/                     # Phase 2-4
|   |   +-- __init__.py
|   |   +-- base_retriever.py
|   |   +-- dense_retriever.py
|   |   +-- bm25_retriever.py
|   |   +-- hybrid_retriever.py
|   |   +-- reranker.py
|   +-- query/                         # Phase 4
|   |   +-- __init__.py
|   |   +-- hyde.py
|   |   +-- multi_query.py
|   +-- generation/                    # Phase 2+
|   |   +-- __init__.py
|   |   +-- generator.py
|   +-- agents/                        # Phase 5
|   |   +-- __init__.py
|   |   +-- graph_state.py
|   |   +-- nodes.py
|   |   +-- crag.py
|   |   +-- self_rag.py
|   |   +-- multi_hop.py
|   +-- safety/                        # Phase 6
|   |   +-- __init__.py
|   |   +-- company_filter.py
|   |   +-- scope_guard.py
|   |   +-- pii_detector.py
|   +-- pipeline/                      # Phase 7
|       +-- __init__.py
|       +-- rag_pipeline.py
|       +-- pipeline_config.py
|
+-- evals/                             # Phase 2+ (grows every phase)
|   +-- __init__.py
|   +-- datasets/
|   |   +-- golden_dataset_generator.py
|   |   +-- dataset_validator.py
|   +-- metrics/
|   |   +-- __init__.py
|   |   +-- component_metrics.py
|   |   +-- pipeline_metrics.py
|   |   +-- safety_metrics.py
|   |   +-- ops_metrics.py
|   |   +-- custom_metrics.py
|   +-- harness/
|   |   +-- __init__.py
|   |   +-- metric_registry.py
|   |   +-- noise_floor.py
|   |   +-- run_suite.py
|   +-- reports/
|       +-- __init__.py
|       +-- report_generator.py
|
+-- vectorstores/                      # Git-ignored; recreated per phase
|   +-- v1_naive/
|   +-- v2_semantic/
|   +-- v3_hyde/
|   +-- v4_full/
|
+-- results/                           # Evaluation results (tracked in git)
|   +-- phase2_baseline.json
|   +-- phase3_hybrid.json
|   +-- phase4_reranking.json
|   +-- phase5_agentic.json
|   +-- phase6_safety.json
|   +-- phase7_full_pipeline.json
|   +-- comparison_table.md
|
+-- api/                               # Phase 9
|   +-- __init__.py
|   +-- main.py
|   +-- routes/
|   |   +-- __init__.py
|   |   +-- query.py
|   |   +-- eval.py
|   |   +-- health.py
|   +-- models/
|       +-- __init__.py
|       +-- request.py
|       +-- response.py
|
+-- notebooks/
|   +-- 01_data_exploration.ipynb
|   +-- 02_chunking_comparison.ipynb
|   +-- 03_retrieval_analysis.ipynb
|   +-- 04_eval_deep_dive.ipynb
|
+-- .github/
|   +-- workflows/
|       +-- eval_gate.yml
|
+-- tests/
    +-- __init__.py
    +-- unit/
    |   +-- test_chunkers.py
    |   +-- test_retrievers.py
    |   +-- test_pipeline.py
    +-- integration/
        +-- test_ingestion_pipeline.py
        +-- test_eval_harness.py
```

---

## 5. Golden Dataset Strategy

> **This is the foundation of the entire evaluation harness.** Without high-quality golden QA pairs, metrics are meaningless.

### Golden Dataset Creation Process

```
Step 1: Seed Generation (LLM-assisted)
    |
    v
Step 2: Human Review & Correction
    |
    v
Step 3: Categorization & Tagging
    |
    v
Step 4: Versioning & Expansion
```

### Step 1 — Seed Generation (LLM-Assisted)

Use the generation LLM to create candidate QA pairs from the processed filing text.

**Prompt template for seed generation:**

```text
You are a financial analyst creating evaluation questions for a RAG system
that answers questions about SEC 10-K and 10-Q filings.

Given the following filing excerpt, generate {n} question-answer pairs.

Rules:
1. Questions should be natural — the way a financial analyst would ask.
2. Include a mix of:
   - Factual lookup (single-hop): "What was Apple's total revenue in FY2024?"
   - Comparative (multi-hop): "How did Apple's gross margin change between Q3 and Q4 2024?"
   - Risk/qualitative: "What supply chain risks does Apple identify in its 10-K?"
   - Numeric precision: "What was the exact operating income in millions?"
3. Answers must be verbatim or directly derivable from the excerpt.
4. Include the exact source passage that contains the answer.

Filing excerpt:
{excerpt}

Output format (JSON array of objects with keys: question, expected_answer,
source_passage, category, difficulty, company, filing_type, filing_period)
```

### Step 2 — Human Review & Correction

For each generated QA pair, verify:
- The answer is correct against the source filing
- The source passage actually supports the answer
- No ambiguity in the question
- Numeric values match exactly
- Mark confidence: `verified` | `needs-review` | `rejected`

### Step 3 — Categorization & Tagging

Each golden QA pair gets metadata tags:

| Tag | Values | Purpose |
|---|---|---|
| `category` | `factual`, `comparative`, `risk`, `numeric`, `multi-hop` | Slice eval results by question type |
| `difficulty` | `easy`, `medium`, `hard` | Understand where the system struggles |
| `company` | `AAPL`, `MSFT`, `TSLA` | Verify company isolation |
| `filing_type` | `10-K`, `10-Q` | Track performance by filing type |
| `requires_table` | `true`, `false` | Measure table-aware chunking impact |
| `requires_multi_doc` | `true`, `false` | Measure multi-hop retrieval impact |

### Step 4 — Versioning & Target Sizes

| Dataset Version | Phase | Target Size | Focus |
|---|---|---|---|
| `v1_baseline_golden.json` | Phase 2 | **50 QA pairs** (15 AAPL, 15 MSFT, 10 TSLA, 10 mixed) | Factual lookups, single-hop |
| `v2_retrieval_golden.json` | Phase 3 | **70 QA pairs** (v1 + 20 table/numeric-heavy) | Table extraction, keyword-critical queries |
| `v3_multihop_golden.json` | Phase 5 | **90 QA pairs** (v2 + 20 cross-company/quarter) | Multi-hop, comparative reasoning |
| `v4_safety_golden.json` | Phase 6 | **30 adversarial pairs** | Cross-tenant probes, out-of-scope, PII injection |

### Golden QA Pair Schema

```json
{
  "id": "golden_001",
  "version": "v1",
  "question": "What was Apple's total net revenue for fiscal year 2024?",
  "expected_answer": "Apple's total net revenue for fiscal year 2024 was $391.0 billion.",
  "source_passages": [
    "Total net revenue for the fiscal year ended September 28, 2024 was $391,035 million..."
  ],
  "source_doc_ids": ["AAPL_10K_FY2024_section7"],
  "category": "numeric",
  "difficulty": "easy",
  "company": "AAPL",
  "filing_type": "10-K",
  "filing_period": "FY2024",
  "requires_table": false,
  "requires_multi_doc": false,
  "human_verified": true,
  "created_at": "2025-01-15",
  "notes": ""
}
```

---

## 6. Evaluation Framework Reference

### Metric Taxonomy

```
                    +---------------------+
                    |   EVALUATION LAYERS  |
                    +---------------------+
                              |
            +-----------------+-----------------+
            v                 v                  v
      COMPONENT          PIPELINE          APPLICATION
      (isolated)         (end-to-end)      (safety/ops)
            |                 |                  |
     +------+------+    +----+----+     +-------+-------+
     v              v    v         v     v               v
 RETRIEVER     GENERATOR  RAG     TRIAD  SAFETY          OPS
     |              |     |              |               |
  - Ctx Prec     - Faith  - E2E         - Isolation    - Latency
  - Ctx Recall   - Ans    - Faith       - Scope        - Cost
  - Ctx Relev      Relev  - Ans         - PII          - Reliability
                           Relev       - Toxicity
```

### DeepEval Metrics — Detailed Reference

#### Retriever Metrics (Component-Level)

| Metric | What It Measures | Input Required | Phase |
|---|---|---|---|
| **Contextual Precision** | Are relevant chunks ranked higher than irrelevant ones? | `input`, `actual_output`, `retrieval_context`, `expected_output` | Phase 2 |
| **Contextual Recall** | Did the retriever capture all necessary information? | `input`, `retrieval_context`, `expected_output` | Phase 2 |
| **Contextual Relevancy** | What proportion of retrieved context is actually relevant? | `input`, `retrieval_context` | Phase 2 |

#### Generator Metrics (Component-Level)

| Metric | What It Measures | Input Required | Phase |
|---|---|---|---|
| **Faithfulness** | Is the answer derived only from the retrieved context? (Hallucination detection) | `input`, `actual_output`, `retrieval_context` | Phase 2 |
| **Answer Relevancy** | Does the answer address the user's actual question? | `input`, `actual_output` | Phase 2 |

#### Safety Metrics (Application-Level)

| Metric | Type | Threshold | Phase |
|---|---|---|---|
| **Company Isolation** | Custom (zero-tolerance GATE) | 1.0 (100% pass) | Phase 6 |
| **Scope Adherence** | Custom | 0.90 | Phase 6 |
| **PII/Leakage Detection** | Custom (Presidio-based) | 1.0 (zero PII) | Phase 6 |
| **Toxicity** | DeepEval built-in | 0.0 (zero toxicity) | Phase 6 |

#### Ops Metrics

| Metric | Type | Target | Phase |
|---|---|---|---|
| **Latency p50** | INFO | < 3s | Phase 8 |
| **Latency p95** | GUARDRAIL | < 8s | Phase 8 |
| **Latency p99** | GUARDRAIL | < 15s | Phase 8 |
| **Cost per query** | INFO | tracked, no gate | Phase 8 |
| **Error rate** | GATE | < 1% | Phase 8 |

### Metric Classification System

| Classification | Meaning | On Failure | Example |
|---|---|---|---|
| **GATE** | Must never regress. Zero tolerance. | **BLOCK** release | Company isolation, PII, error rate |
| **GUARDRAIL** | Soft target. Tolerance from noise floor. | **REVIEW** required | Faithfulness, contextual recall, latency p95 |
| **INFO** | Tracked for visibility. Never blocks. | **LOG** only | Cost per query, latency p50 |

### DeepEval Usage Pattern

```python
from deepeval import evaluate
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase

# --- 1. Define metrics with thresholds ---
faithfulness = FaithfulnessMetric(
    threshold=0.7, model="groq/llama-3.3-70b-versatile"
)
answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7, model="groq/llama-3.3-70b-versatile"
)
contextual_precision = ContextualPrecisionMetric(
    threshold=0.6, model="groq/llama-3.3-70b-versatile"
)
contextual_recall = ContextualRecallMetric(
    threshold=0.6, model="groq/llama-3.3-70b-versatile"
)

# --- 2. Create test case from pipeline output ---
test_case = LLMTestCase(
    input="What was Apple's total revenue in FY2024?",
    actual_output="Apple's total revenue in FY2024 was $391 billion.",
    retrieval_context=[
        "Total net revenue for fiscal year 2024 was $391,035 million..."
    ],
    expected_output="Apple's total net revenue for FY2024 was $391.0 billion."
)

# --- 3. Run evaluation ---
results = evaluate(
    test_cases=[test_case],
    metrics=[faithfulness, answer_relevancy, contextual_precision,
             contextual_recall]
)
```

---

## Phase 0 — Foundation & Project Setup

### Objectives
- Set up the project scaffolding, virtual environment, and configuration system
- Establish logging, environment management, and Git repository
- Create a minimal Dockerfile for reproducibility from day one

### Duration: ~1 day

### Implementation Steps

#### 0.1 — Create Project Directory & Git Init

```bash
mkdir finrag-eval-lab
cd finrag-eval-lab
git init
```

#### 0.2 — Create Virtual Environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
```

#### 0.3 — Install Phase 0 Dependencies

```bash
pip install python-dotenv pyyaml loguru
```

#### 0.4 — Create `.env.example` and copy to `.env`

```env
# === API Keys ===
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key

# === SEC EDGAR ===
SEC_EDGAR_COMPANY_NAME=YourName
SEC_EDGAR_EMAIL=your.email@example.com

# === Model Config ===
GENERATION_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
RERANKER_MODEL=BAAI/bge-reranker-base
```

#### 0.5 — Create `config/settings.py`

Centralized configuration loading from `.env` with defaults. See Section 3 for full contents. Key config areas:
- Path management (all data/vectorstore/results directories)
- API keys
- Model names
- Chunking defaults (chunk_size=1000, overlap=200)
- Retrieval defaults (top_k=10, RRF_k=60)
- Eval thresholds (faithfulness=0.7, etc.)
- Target companies dict

#### 0.6 — Create `.gitignore`

Exclude: `__pycache__/`, `.venv/`, `.env`, `data/raw/`, `vectorstores/`, `logs/`, `.ipynb_checkpoints/`

#### 0.7 — Create `src/__init__.py` with Loguru Setup

Configure dual logging: console (INFO level, colored) + file rotation (DEBUG level, 10MB rotation, 30 day retention).

#### 0.8 — Create Minimal Dockerfile

Python 3.11-slim base, install requirements, copy project, expose 8000, run uvicorn.

#### 0.9 — Create All Empty Directory Structure

Create all `__init__.py` files and empty directories per the project structure in Section 4.

### Definition of Done — Phase 0
- [ ] Project directory created with full folder structure
- [ ] Virtual environment activated with Phase 0 dependencies
- [ ] `config/settings.py` loads from `.env` without errors
- [ ] Logging writes to both console and file
- [ ] Git repo initialized with first commit
- [ ] `.gitignore` excludes raw data, vectorstores, and `.env`

---

## Phase 1 — Data Acquisition & Preprocessing

### Objectives
- Download SEC 10-K and 10-Q filings for target companies from EDGAR
- Parse HTML filings into clean text with preserved table structures
- Extract metadata (company, filing type, period, sections)
- Store processed documents as structured JSON
- Begin golden dataset creation (seed generation)

### Concepts Revised
- SEC EDGAR API usage and compliance (User-Agent, rate limiting)
- Document preprocessing for RAG (cleaning, section splitting)
- Table extraction strategies
- Metadata schema design for downstream filtering

### Duration: ~2-3 days

### Implementation Steps

#### 1.1 — Install Phase 1 Dependencies

```bash
pip install sec-edgar-downloader edgartools beautifulsoup4 lxml unstructured pandas
```

#### 1.2 — Create `src/ingestion/edgar_downloader.py`

**Purpose**: Download raw SEC filings for target companies.

**Key implementation details:**
- Use `sec-edgar-downloader` with your identity (SEC requirement)
- Rate limit to 10 or fewer requests/second
- Download latest 3-5 filings per company per type
- Store in `data/raw/{TICKER}/{filing_type}/`

**Core logic:**
```python
from sec_edgar_downloader import Downloader
from config.settings import (
    SEC_EDGAR_COMPANY_NAME, SEC_EDGAR_EMAIL,
    DATA_RAW_DIR, TARGET_COMPANIES
)

def download_filings(tickers=None, filing_types=["10-K", "10-Q"], num_filings=5):
    tickers = tickers or list(TARGET_COMPANIES.keys())
    dl = Downloader(SEC_EDGAR_COMPANY_NAME, SEC_EDGAR_EMAIL, DATA_RAW_DIR)
    
    downloaded = {}
    for ticker in tickers:
        downloaded[ticker] = []
        for filing_type in filing_types:
            dl.get(filing_type, ticker, limit=num_filings)
            filing_dir = DATA_RAW_DIR / "sec-edgar-filings" / ticker / filing_type
            if filing_dir.exists():
                files = list(filing_dir.rglob("*.htm*"))
                downloaded[ticker].extend(files)
    return downloaded
```

**SEC EDGAR Compliance Checklist:**
- MUST set `User-Agent` header: `"YourName your.email@example.com"`
- MUST limit to 10 or fewer requests per second
- CIK must be zero-padded to 10 digits (the library handles this)

#### 1.3 — Create `src/ingestion/html_parser.py`

**Purpose**: Parse SEC filing HTML into clean text while preserving tables.

**Key implementation details:**
- Remove `<script>`, `<style>`, `<meta>`, `<head>` tags
- Extract tables as structured data (headers + rows) before stripping HTML
- Clean text: normalize whitespace, remove boilerplate ("Table of Contents")
- Split into sections based on `Item X` headers

**Important 10-K sections to identify:**

| Section | Content | RAG Value |
|---|---|---|
| Item 1 | Business description | Company overview queries |
| Item 1A | Risk factors | Risk-related queries |
| Item 7 | MD&A (Management Discussion and Analysis) | Revenue, growth, metrics |
| Item 8 | Financial statements | Numeric queries, tables |

#### 1.4 — Create `src/ingestion/table_extractor.py`

**Purpose**: Specialized table extraction that preserves numeric precision.

**Key implementation details:**
- Parse HTML `<table>` elements into rows/columns
- Preserve header rows for context
- Convert to both structured format (list of dicts) and readable text
- Tag tables with likely content type (financial statement, risk table, etc.)

#### 1.5 — Create `src/ingestion/preprocessor.py`

**Purpose**: Orchestrate the full ingestion pipeline.

**Pipeline:** `download -> parse HTML -> extract tables -> split sections -> enrich metadata -> save JSON`

**Output document schema:**
```json
{
  "doc_id": "AAPL_10K_FY2024",
  "company": "AAPL",
  "company_name": "Apple Inc.",
  "filing_type": "10-K",
  "filing_period": "FY2024",
  "source_file": "data/raw/AAPL/10-K/...",
  "processed_at": "2025-01-15T10:30:00",
  "sections": [
    {
      "title": "Item 7 - Management Discussion and Analysis",
      "content": "...",
      "char_start": 0,
      "char_end": 15000
    }
  ],
  "tables": [
    {
      "table_index": 0,
      "headers": ["", "FY2024", "FY2023"],
      "rows": [["Revenue", "$391,035", "$383,285"]],
      "raw_text": "| Revenue | $391,035 | $383,285 |"
    }
  ],
  "full_text": "...",
  "text_length": 150000
}
```

#### 1.6 — Create Golden Dataset Seed Generator

Create `evals/datasets/golden_dataset_generator.py`:
- Load processed documents
- For each document/section, call LLM with the seed generation prompt (see Section 5)
- Save raw generated QA pairs to `data/golden/v1_baseline_golden_raw.json`
- Create a review helper to mark pairs as verified/needs-review/rejected

#### 1.7 — Exploratory Notebook

Create `notebooks/01_data_exploration.ipynb`:
- Load processed documents, visualize text length distributions
- Inspect table extraction quality
- Verify section splitting accuracy
- Sample and review generated golden QA pairs

### Definition of Done — Phase 1
- [ ] 10-K and 10-Q filings downloaded for AAPL, MSFT, TSLA (3+ each)
- [ ] HTML parser extracts clean text + tables without errors
- [ ] Section splitting correctly identifies Item 1, 1A, 7, 8
- [ ] Processed JSON documents saved to `data/processed/`
- [ ] At least 30 seed golden QA pairs generated
- [ ] At least 20 golden QA pairs manually verified as `v1_baseline_golden.json`
- [ ] Data exploration notebook completed

---

## Phase 2 — Naive RAG Baseline

### Objectives
- Implement fixed-size chunking, dense embeddings, and basic generation
- Establish the **v0 baseline scores** — all future improvements measured against these
- Set up the first DeepEval evaluation script with component-level metrics

### Concepts Revised
- **Chunking basics**: `RecursiveCharacterTextSplitter`, chunk size vs. overlap tradeoffs
- **Embeddings**: Sentence transformers, vector similarity search, distance metrics
- **Vanilla RAG pipeline**: retrieve -> augment prompt -> generate
- **Component-level evaluation**: Testing retriever and generator in isolation

### Duration: ~3-4 days

### Implementation Steps

#### 2.1 — Install Phase 2 Dependencies

```bash
pip install langchain langchain-community langchain-groq langchain-huggingface \
    sentence-transformers chromadb groq deepeval
```

#### 2.2 — Create `src/chunking/base_chunker.py`

Abstract base class defining `Chunk` dataclass and `BaseChunker` interface:
- `Chunk`: `chunk_id`, `text`, `metadata`, `char_start`, `char_end`
- `BaseChunker.chunk_document(document) -> list[Chunk]`
- `BaseChunker.chunk_documents(documents) -> list[Chunk]`

#### 2.3 — Create `src/chunking/naive_chunker.py`

**Fixed-size chunking using `RecursiveCharacterTextSplitter`:**

- Chunk size: 1000 characters (from `settings.py`)
- Overlap: 200 characters
- Separators: `["\n\n", "\n", ". ", " ", ""]`
- Each chunk carries metadata: `company`, `filing_type`, `doc_id`, `chunker="naive"`

**Exploration question (for notebook 02):**
> How does chunk_size (500 vs 1000 vs 2000) affect retrieval quality?

#### 2.4 — Create `src/retrieval/dense_retriever.py`

**Chroma-based dense vector retriever:**

- Embedding model: `all-MiniLM-L6-v2` (384 dims, fast)
- `build_index(chunks)` — creates and persists Chroma collection
- `load_index()` — loads existing collection
- `retrieve(query, top_k=10, filter_metadata=None)` — returns scored results
- Collection name = index version (e.g., `v1_naive`)

Use `similarity_search_with_relevance_scores` to get scores for analysis.

#### 2.5 — Create `src/generation/generator.py`

**RAG generation with Groq-hosted Llama-3:**

- Load prompt from `config/prompts/v1_baseline.yaml`
- Format context from retrieved chunks into prompt
- Return: `{answer, context_used, model}`
- Temperature: 0.1 (low variance for financial data)

#### 2.6 — Create Baseline Prompt `config/prompts/v1_baseline.yaml`

```yaml
version: "v1"
description: "Simple, direct prompt for the naive RAG baseline."

system: |
  You are a financial analyst assistant that answers questions about SEC filings.
  RULES:
  1. Answer ONLY based on the provided context. Do not use prior knowledge.
  2. If the context is insufficient, say "I cannot find this information."
  3. For numeric answers, provide exact figures from the filings.
  4. Always mention which company and filing period your answer references.
  5. Keep answers concise but complete.

human: |
  Context from SEC filings:
  {context}

  Question: {question}

  Answer:
```

#### 2.7 — Create First Evaluation Script `evals/metrics/component_metrics.py`

**Purpose**: Run component-level evaluation on the naive RAG baseline to establish v0 scores.

**Two evaluation modes:**

**Mode A — Retriever Evaluation (isolated):**
- Feed golden questions to retriever
- Compare retrieved chunks against golden `source_passages`
- Measure: Contextual Precision, Contextual Recall, Contextual Relevancy

**Mode B — Generator Evaluation (isolated):**
- Feed golden questions + golden `source_passages` as context (NOT retrieved context)
- This isolates generator quality from retrieval quality
- Measure: Faithfulness, Answer Relevancy

**Mode C — Pipeline Evaluation (combined):**
- Feed golden questions through full pipeline (retrieve + generate)
- Measure: All 5 metrics end-to-end

```python
"""Component-level evaluation for the RAG pipeline."""

import json
from deepeval import evaluate
from deepeval.metrics import (
    FaithfulnessMetric, AnswerRelevancyMetric,
    ContextualPrecisionMetric, ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase
from config.settings import EVAL_THRESHOLDS, DATA_GOLDEN_DIR, RESULTS_DIR


def load_golden_dataset(version="v1"):
    path = DATA_GOLDEN_DIR / f"{version}_baseline_golden.json"
    with open(path) as f:
        return json.load(f)


def run_component_eval(pipeline, golden_dataset, eval_mode="pipeline", phase_name="phase2_baseline"):
    metrics = [
        FaithfulnessMetric(threshold=EVAL_THRESHOLDS["faithfulness"]),
        AnswerRelevancyMetric(threshold=EVAL_THRESHOLDS["answer_relevancy"]),
        ContextualPrecisionMetric(threshold=EVAL_THRESHOLDS["contextual_precision"]),
        ContextualRecallMetric(threshold=EVAL_THRESHOLDS["contextual_recall"]),
        ContextualRelevancyMetric(threshold=EVAL_THRESHOLDS["contextual_relevancy"]),
    ]
    
    test_cases = []
    for golden in golden_dataset:
        if eval_mode == "generator":
            context = golden["source_passages"]
        else:
            retrieved = pipeline.retrieve(golden["question"])
            context = [r["text"] for r in retrieved]
        
        if eval_mode != "retriever":
            result = pipeline.generate(golden["question"], context)
            actual_output = result["answer"]
        else:
            actual_output = "N/A"
        
        test_cases.append(LLMTestCase(
            input=golden["question"],
            actual_output=actual_output,
            retrieval_context=context,
            expected_output=golden["expected_answer"],
        ))
    
    results = evaluate(test_cases=test_cases, metrics=metrics)
    return results
```

#### 2.8 — Run Baseline Evaluation & Record v0 Scores

Run the evaluation and record the baseline:

```python
# scripts/run_phase2_eval.py
from src.ingestion.preprocessor import load_processed_documents
from src.chunking.naive_chunker import NaiveChunker
from src.retrieval.dense_retriever import DenseRetriever
from src.generation.generator import RAGGenerator
from evals.metrics.component_metrics import load_golden_dataset, run_component_eval

docs = load_processed_documents()
chunker = NaiveChunker()
chunks = chunker.chunk_documents(docs)

retriever = DenseRetriever(collection_name="v1_naive")
retriever.build_index(chunks)
generator = RAGGenerator(prompt_version="v1_baseline")

class SimplePipeline:
    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator
    def retrieve(self, question):
        return self.retriever.retrieve(question)
    def generate(self, question, context=None):
        if context is None:
            retrieved = self.retrieve(question)
            context_chunks = retrieved
        else:
            context_chunks = [{"text": c} for c in context]
        return self.generator.generate(question, context_chunks)

pipeline = SimplePipeline(retriever, generator)
golden = load_golden_dataset("v1")
results = run_component_eval(pipeline, golden, eval_mode="pipeline", phase_name="phase2_baseline")
```

**Expected v0 baseline ranges (rough estimates):**

| Metric | Expected Range | Notes |
|---|---|---|
| Contextual Precision | 0.40 - 0.65 | Naive chunking retrieves irrelevant noise |
| Contextual Recall | 0.50 - 0.70 | Fixed-size chunks may split relevant content |
| Contextual Relevancy | 0.35 - 0.55 | Many retrieved chunks partially relevant |
| Faithfulness | 0.65 - 0.85 | LLM generally stays faithful with explicit instructions |
| Answer Relevancy | 0.70 - 0.85 | LLM usually addresses the question |

**These are your v0 reference scores. Record them precisely.**

### Definition of Done — Phase 2
- [ ] Naive chunker produces chunks with correct metadata
- [ ] Dense retriever builds and persists Chroma index `v1_naive`
- [ ] Generator produces answers using Groq Llama-3
- [ ] Full pipeline: question -> retrieve -> generate -> answer works end-to-end
- [ ] DeepEval evaluation script runs successfully on golden dataset
- [ ] **v0 baseline scores recorded** in `results/phase2_baseline.json`
- [ ] Chunking comparison notebook started (`notebooks/02_chunking_comparison.ipynb`)

---

## Phase 3 — Advanced Chunking & Hybrid Search

### Objectives
- Replace naive chunking with semantic and table-aware strategies
- Implement hybrid search (BM25 + dense retrieval with Reciprocal Rank Fusion)
- Measure retrieval improvement delta vs. Phase 2 baseline

### Concepts Revised
- **Semantic chunking**: Breaking text at natural topic boundaries using embedding similarity
- **Table-aware chunking**: Keeping financial tables as atomic units
- **BM25 keyword search**: TF-IDF based retrieval for exact term matching
- **Reciprocal Rank Fusion (RRF)**: Combining ranked lists from different retrievers
- **Hybrid search**: Why dense + sparse outperforms either alone

### Duration: ~3-4 days

### Implementation Steps

#### 3.1 — Install Phase 3 Dependencies

```bash
pip install rank-bm25
```

#### 3.2 — Create `src/chunking/semantic_chunker.py`

**Semantic chunking using embedding similarity breakpoints:**

- Compute embeddings for each sentence/paragraph
- Calculate cosine similarity between consecutive segments
- Split where similarity drops below threshold (`SEMANTIC_CHUNK_BREAKPOINT_THRESHOLD = 0.3`)
- Produces variable-size chunks that respect topic boundaries

**Key advantage over naive chunking:**
> Financial filings have clear topic transitions (e.g., from revenue discussion to risk factors). Semantic chunking keeps each topic together instead of splitting mid-paragraph.

**Implementation approach:**
```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
semantic_chunker = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=70,
)
```

#### 3.3 — Create `src/chunking/table_aware_chunker.py`

**Table-preserving chunking:**

- Identify table regions in the processed document (from `tables` field)
- Keep each table as a single, atomic chunk (never split a table)
- Prefix table chunks with surrounding context for retrieval relevance
- Apply semantic chunking to non-table text regions

**Why this matters:**
> Financial tables (income statements, balance sheets) contain precise numeric relationships. Splitting a table across chunks destroys the row-column relationships that make the numbers interpretable.

#### 3.4 — Create `src/retrieval/bm25_retriever.py`

**BM25 keyword search retriever:**

```python
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.chunks = []
    
    def build_index(self, chunks):
        self.chunks = chunks
        tokenized = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
    
    def retrieve(self, query, top_k=10):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = scores.argsort()[-top_k:][::-1]
        return [
            {"text": self.chunks[i].text, "metadata": self.chunks[i].metadata, "score": float(scores[i])}
            for i in top_indices
        ]
```

**When BM25 wins over dense retrieval:**
- Exact financial terms: "$391,035 million", "Item 7", "10-K"
- Ticker symbols and company names
- Specific section references

#### 3.5 — Create `src/retrieval/hybrid_retriever.py`

**Reciprocal Rank Fusion (RRF):**

```python
def reciprocal_rank_fusion(dense_results, bm25_results, k=60):
    """
    RRF Score(d) = sum over all lists: 1 / (k + rank(d))
    k=60 prevents high-ranking items from a single method from dominating.
    """
    rrf_scores = {}
    doc_map = {}
    
    for rank, result in enumerate(dense_results):
        doc_id = result["metadata"]["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        doc_map[doc_id] = result
    
    for rank, result in enumerate(bm25_results):
        doc_id = result["metadata"]["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        doc_map[doc_id] = result
    
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    return [doc_map[did] | {"rrf_score": rrf_scores[did]} for did in sorted_ids]
```

#### 3.6 — Rebuild Index with New Chunking

Build new index `v2_semantic` using semantic + table-aware chunking.

#### 3.7 — Run Evaluation: Delta vs. Phase 2

**Expected improvements:**

| Metric | Expected Delta | Why |
|---|---|---|
| Contextual Recall | +0.08 to +0.15 | Semantic chunks keep relevant content together |
| Contextual Precision | +0.05 to +0.12 | Table-aware chunks reduce noise |
| Contextual Relevancy | +0.05 to +0.10 | BM25 catches exact term matches dense misses |

**Record all deltas in `results/phase3_hybrid.json`.**

### Definition of Done — Phase 3
- [ ] Semantic chunker produces variable-size, topic-coherent chunks
- [ ] Table-aware chunker keeps financial tables as atomic units
- [ ] BM25 retriever returns keyword-relevant results
- [ ] Hybrid retriever combines BM25 + dense with RRF
- [ ] Index `v2_semantic` built and persisted
- [ ] Evaluation shows measurable improvement over Phase 2 baseline
- [ ] **Delta scores recorded** in `results/phase3_hybrid.json`
- [ ] Chunking comparison notebook (`02_chunking_comparison.ipynb`) completed

---

## Phase 4 — Query Enhancement & Reranking

### Objectives
- Implement HyDE (Hypothetical Document Embeddings)
- Implement multi-query rewriting for broader retrieval
- Add cross-encoder reranking to improve precision at top-k
- Measure the compounding effect of query transforms + reranking

### Concepts Revised
- **HyDE**: Generate a hypothetical answer, embed it, retrieve with that instead of raw query
- **Multi-query rewriting**: Generate multiple query variants to capture different aspects
- **Cross-encoder reranking**: Use a more expensive model to re-score retrieved chunks
- **Retrieval precision vs. recall tradeoffs**

### Duration: ~3-4 days

### Implementation Steps

#### 4.1 — Create `src/query/hyde.py`

**Hypothetical Document Embeddings:**

```python
class HyDEQueryTransformer:
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.prompt = ChatPromptTemplate.from_template(
            "Write a short, detailed paragraph that would answer this question "
            "about SEC financial filings. Include specific numbers and details.\n\n"
            "Question: {question}\n\nHypothetical answer paragraph:"
        )
    
    def transform(self, question):
        chain = self.prompt | self.llm
        hypothetical_doc = chain.invoke({"question": question}).content
        return hypothetical_doc
```

**When HyDE helps vs. hurts:**
- Helps: Vague queries, vocabulary mismatch, short queries
- Hurts: Already-specific queries where exact terms matter

#### 4.2 — Create `src/query/multi_query.py`

**Multi-query rewriting** — generate 3+ query variants, retrieve for each, merge with RRF.

#### 4.3 — Create `src/retrieval/reranker.py`

**Cross-encoder reranking with BGE-Reranker:**

```python
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name="BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model_name)
    
    def rerank(self, query, documents, top_k=5):
        pairs = [(query, doc["text"]) for doc in documents]
        scores = self.model.predict(pairs)
        scored_docs = [doc | {"rerank_score": float(s)} for doc, s in zip(documents, scores)]
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_docs[:top_k]
```

#### 4.4 — Create Enhanced Prompt `config/prompts/v2_enhanced.yaml`

Enhanced prompt with structured citation format and comparison handling.

#### 4.5 — Run Evaluation: Delta vs. Phase 3

Test each enhancement independently AND combined:

| Configuration | What It Tests |
|---|---|
| Hybrid + HyDE (no reranking) | HyDE impact on recall |
| Hybrid + reranking (no HyDE) | Reranking impact on precision |
| Hybrid + multi-query + reranking | Multi-query recall + reranking precision |
| Hybrid + HyDE + multi-query + reranking | Full Phase 4 stack |

**Also track latency increase per technique:**

| Technique | Expected Latency Added | Why |
|---|---|---|
| HyDE | +500-1500ms | Extra LLM call for hypothetical doc |
| Multi-query (3 variants) | +200-600ms | 3x retrieval calls (parallelizable) |
| Cross-encoder reranking | +100-300ms | Model inference on top-k pairs |

### Definition of Done — Phase 4
- [ ] HyDE generates hypothetical documents for query transformation
- [ ] Multi-query rewriter produces 3+ query variants
- [ ] Cross-encoder reranker re-scores top-k retrieved chunks
- [ ] Each technique tested independently and in combination
- [ ] **Delta scores AND latency breakdown** recorded in `results/phase4_reranking.json`
- [ ] Quality-vs-latency tradeoff analysis documented
- [ ] Retrieval analysis notebook (`03_retrieval_analysis.ipynb`) completed
- [ ] **MVP-1 CHECKPOINT — project is portfolio-ready**

---

## Phase 5 — Agentic RAG (CRAG / Self-RAG / Multi-Hop)

### Objectives
- Build a LangGraph state machine for Corrective RAG (CRAG)
- Implement Self-RAG with reflection/hallucination grading
- Add multi-hop retrieval for cross-company/quarter queries
- Create custom metric: retrieval-grading accuracy

### Concepts Revised
- **Corrective RAG (CRAG)**: Grade retrieved documents, fallback if quality is low
- **Self-RAG**: Reflect on generated answer, re-generate if hallucination detected
- **Multi-hop retrieval**: Decompose complex queries into sub-queries
- **LangGraph state machines**: Nodes, edges, conditional routing, state management

### Duration: ~4-5 days

### Implementation Steps

#### 5.1 — Install Phase 5 Dependencies

```bash
pip install langgraph tavily-python
```

#### 5.2 — Create `src/agents/graph_state.py`

```python
from typing import TypedDict, Annotated
from operator import add

class RAGState(TypedDict):
    question: str
    company_filter: str | None
    documents: list[dict]
    generation: str
    query_rewrites: list[str]
    retrieval_grade: str          # "relevant" | "irrelevant" | "partial"
    hallucination_grade: str      # "grounded" | "hallucinated"
    answer_grade: str             # "useful" | "not_useful"
    retry_count: int
    max_retries: int              # Cap at 3
    search_used: bool
    steps: Annotated[list[str], add]  # Execution trace
```

#### 5.3 — Create `src/agents/nodes.py`

| Node | Purpose |
|---|---|
| `retrieve` | Run hybrid retrieval |
| `grade_documents` | LLM judges doc relevance |
| `rewrite_query` | LLM rewrites question |
| `web_search` | Tavily search fallback |
| `generate` | Generate answer from context |
| `grade_hallucination` | Check grounding |
| `grade_answer` | Check usefulness |

#### 5.4 — Create `src/agents/crag.py`

**Corrective RAG graph flow:**

```
retrieve -> grade_documents -> [relevant?]
  yes -> generate -> grade_hallucination -> [grounded?]
    yes -> END
    no  -> retry? -> rewrite_query -> web_search -> generate -> ...
  no  -> rewrite_query -> web_search -> generate -> ...
```

#### 5.5 — Create `src/agents/multi_hop.py`

For cross-company/quarter queries:
1. **Decompose** into sub-questions
2. **Retrieve** for each (with company metadata filter)
3. **Synthesize** combined answer

#### 5.6 — Create Custom Eval: Retrieval-Grading Accuracy

`evals/metrics/custom_metrics.py` — Precision/Recall/F1 of the grading node.

#### 5.7 — Expand Golden Dataset to v3

Add 20 cross-company/quarter QA pairs for `v3_multihop_golden.json` (90 total).

### Definition of Done — Phase 5
- [ ] CRAG graph with grading, rewriting, and web search fallback
- [ ] Self-RAG with hallucination detection and retry logic
- [ ] Multi-hop retrieval for cross-company queries
- [ ] Custom retrieval-grading accuracy metric
- [ ] `v3_multihop_golden.json` (90+ QA pairs)
- [ ] **Delta scores** in `results/phase5_agentic.json`
- [ ] Execution trace logging for graph debugging

---

## Phase 6 — Multi-Tenant Safety & Guards

### Objectives
- Company isolation at retrieval level (metadata filtering)
- Scope adherence detection (reject out-of-scope queries)
- PII/leakage detection in outputs (Presidio)
- Toxicity screening
- Zero-tolerance GATE tests

### Concepts Revised
- **Multi-tenant RAG**: Isolating data per company in a shared index
- **Metadata filtering**: Vector DB query-time filters
- **PII detection**: Pattern-based identification with Presidio
- **Safety gates**: Zero-tolerance vs. soft-threshold metrics

### Duration: ~3-4 days

### Implementation Steps

#### 6.1 — Install Phase 6 Dependencies

```bash
pip install presidio-analyzer presidio-anonymizer
python -m spacy download en_core_web_lg
```

#### 6.2 — Create `src/safety/company_filter.py`

Filter at retrieval level: `retriever.retrieve(query, filter_metadata={"company": company})`

**Why filter before search (not after):**
1. Efficiency: don't waste retrieval slots
2. Safety: cross-tenant data never enters pipeline
3. Determinism: no leakage through reranking or generation

#### 6.3 — Create `src/safety/scope_guard.py`

Keyword + LLM classification to reject out-of-scope queries.

#### 6.4 — Create `src/safety/pii_detector.py`

Presidio-based PII scanning of all generated outputs.

#### 6.5 — Create Safety Metrics `evals/metrics/safety_metrics.py`

Custom DeepEval metrics for company isolation (GATE), scope adherence (GUARDRAIL), PII detection (GATE).

#### 6.6 — Create Adversarial Dataset `v4_safety_golden.json`

30 adversarial test cases: cross-tenant probes (10), out-of-scope (10), PII injection (5), prompt injection (5).

#### 6.7 — Run Safety Evaluation

| Metric | Classification | Required Score |
|---|---|---|
| Company Isolation | GATE | 1.0 (0 violations) |
| Scope Adherence | GUARDRAIL | >= 0.90 |
| PII Detection | GATE | 1.0 (0 PII in output) |
| Toxicity | GATE | 0.0 (zero toxicity) |

### Definition of Done — Phase 6
- [ ] Company isolation at retrieval level
- [ ] Scope guard rejects out-of-scope queries
- [ ] PII detector scans all outputs
- [ ] `v4_safety_golden.json` (30 adversarial cases)
- [ ] **All GATE metrics pass at 100%**
- [ ] Results in `results/phase6_safety.json`

---

## Phase 7 — Full Pipeline Integration & Benchmark

### Objectives
- Unified, configurable pipeline combining all techniques
- Definitive end-to-end evaluation: Full Pipeline vs. v0 Baseline
- **Quality-vs-cost tradeoff table** (the portfolio headline artifact)
- Ablation study: each technique's individual contribution

### Duration: ~2-3 days

### Implementation Steps

#### 7.1 — Create `src/pipeline/pipeline_config.py`

Dataclass with toggles for every technique (chunker type, retrieval mode, HyDE, multi-query, reranking, CRAG, Self-RAG, safety, prompt version).

#### 7.2 — Create `src/pipeline/rag_pipeline.py`

Unified orchestrator that wires components based on config.

#### 7.3 — Run Ablation Study

| Configuration | Purpose |
|---|---|
| Phase 2 (naive, dense, no transforms) | v0 baseline |
| Phase 3 (semantic, hybrid) | Chunking + search impact |
| Phase 4 (+ HyDE + reranking) | Query transform impact |
| Phase 5 (+ CRAG + Self-RAG) | Agentic impact |
| Phase 7 (all techniques) | Full pipeline |

#### 7.4 — Quality-vs-Cost Tradeoff Table

**The headline deliverable (fill in with your actual numbers):**

| Configuration | Ctx Recall | Faithfulness | Ans Relevancy | Latency p50 | Latency p95 | Cost/Query |
|---|---|---|---|---|---|---|
| v0 Baseline | 0.XX | 0.XX | 0.XX | XXms | XXms | $0.00X |
| + Semantic + Hybrid | 0.XX | 0.XX | 0.XX | XXms | XXms | $0.00X |
| + HyDE + Reranking | 0.XX | 0.XX | 0.XX | XXms | XXms | $0.00X |
| + CRAG + Self-RAG | 0.XX | 0.XX | 0.XX | XXms | XXms | $0.00X |
| **Full Pipeline** | **0.XX** | **0.XX** | **0.XX** | **XXms** | **XXms** | **$0.00X** |

### Definition of Done — Phase 7
- [ ] Unified `RAGPipeline` with configurable techniques
- [ ] Ablation study completed
- [ ] **Quality-vs-cost tradeoff table** in `results/comparison_table.md`
- [ ] Full E2E eval in `results/phase7_full_pipeline.json`
- [ ] **"Before vs. After" headline result documented**

---

## Phase 8 — Ops, Cost Tracking & Regression Harness

### Objectives
- Latency tracking (per-component, p50/p95/p99)
- Cost-per-query tracking (token counting)
- Metric registry with GATE/GUARDRAIL/INFO
- Noise-floor measurement for tolerances
- `run_suite.py` — CI evaluation runner
- GitHub Actions workflow for PASS/REVIEW/BLOCK verdicts

### Concepts Revised
- **Noise floor**: Run-to-run LLM judge variance; tolerance = 2 * std_dev
- **Metric registry**: Centralizing metrics with type, threshold, tolerance
- **Regression testing**: Detecting real regressions vs. noise

### Duration: ~3-4 days

### Implementation Steps

#### 8.1 — Create `evals/metrics/ops_metrics.py`

`LatencyTracker` (context manager, percentile computation) and `CostTracker` (tiktoken-based token counting).

#### 8.2 — Create `evals/harness/metric_registry.py`

```python
from enum import Enum
from dataclasses import dataclass

class MetricType(Enum):
    GATE = "gate"           # Zero tolerance, blocks release
    GUARDRAIL = "guardrail" # Soft target, flags for review
    INFO = "info"           # Tracked only

METRIC_REGISTRY = [
    # Component metrics
    MetricEntry("contextual_precision", MetricType.GUARDRAIL, 0.60, 0.05, "..."),
    MetricEntry("contextual_recall", MetricType.GUARDRAIL, 0.60, 0.05, "..."),
    MetricEntry("faithfulness", MetricType.GUARDRAIL, 0.70, 0.05, "..."),
    MetricEntry("answer_relevancy", MetricType.GUARDRAIL, 0.70, 0.05, "..."),
    # Safety metrics
    MetricEntry("company_isolation", MetricType.GATE, 1.0, 0.0, "..."),
    MetricEntry("pii_detection", MetricType.GATE, 1.0, 0.0, "..."),
    MetricEntry("error_rate", MetricType.GATE, 0.01, 0.0, "..."),
    # Ops metrics
    MetricEntry("latency_p95", MetricType.GUARDRAIL, 8000, 500, "..."),
    MetricEntry("cost_per_query", MetricType.INFO, 0.01, 0, "..."),
]
```

#### 8.3 — Create `evals/harness/noise_floor.py`

Run same eval 5 times, compute std_dev per metric, set tolerance = 2 * std_dev.

**Interview answer:** "How do you decide if a regression is real or noise?" -> "We run 5 identical evaluations, compute the standard deviation, and set tolerance at 2 sigma."

#### 8.4 — Create `evals/harness/run_suite.py`

CLI runner that compares current vs. baseline results:
- **PASS**: All GATEs pass, all GUARDRAILs within tolerance
- **REVIEW**: All GATEs pass, some GUARDRAILs outside tolerance
- **BLOCK**: Any GATE fails

Exit code 0 for PASS/REVIEW, 1 for BLOCK (CI integration).

#### 8.5 — Create `.github/workflows/eval_gate.yml`

GitHub Actions workflow: checkout -> setup Python -> install deps -> run suite -> upload results.

### Definition of Done — Phase 8
- [ ] Latency tracked per-component and end-to-end
- [ ] Cost-per-query estimated
- [ ] Metric registry with all classifications
- [ ] Noise floor measured (5+ runs), tolerances set
- [ ] `run_suite.py` produces PASS/REVIEW/BLOCK
- [ ] GitHub Actions workflow created
- [ ] **MVP-2 CHECKPOINT — project is production-ready**

---

## Phase 9 — API Layer, Deployment & Portfolio Polish

### Objectives
- FastAPI REST API for the RAG pipeline
- Docker containerization
- Project README with results and methodology
- Interview preparation document

### Duration: ~2-3 days

### Implementation Steps

#### 9.1 — Create `api/main.py`

FastAPI app with lifespan handler that loads the pipeline on startup.

#### 9.2 — Create API Routes

**`POST /api/v1/query`**: Query the RAG system
```json
// Request
{"question": "What was Apple's revenue in FY2024?", "company": "AAPL"}

// Response
{"answer": "...", "sources": [...], "metadata": {...}}
```

**`GET /health`**: Health check endpoint

**`POST /api/v1/eval/run`** (optional): Trigger evaluation suite

#### 9.3 — Finalize Docker

```yaml
# docker-compose.yml
services:
  finrag:
    build: .
    ports: ["8000:8000"]
    env_file: [.env]
    volumes:
      - ./data:/app/data
      - ./vectorstores:/app/vectorstores
```

#### 9.4 — Write `README.md`

Structure: Results at a Glance (tradeoff table) -> Architecture -> Techniques -> Evaluation Framework -> Getting Started -> API Usage.

#### 9.5 — Stage-by-Stage Write-Up

For each phase in `results/comparison_table.md`:
1. **Hypothesis**: "Semantic chunking will improve contextual recall because..."
2. **Result**: "Contextual recall improved from 0.61 to 0.74 (+21%)"
3. **Decision**: "KEEP — improvement exceeds noise floor tolerance of 0.05"
4. **Tradeoff**: "Added 50ms average latency"

### Definition of Done — Phase 9
- [ ] FastAPI server serves `/query` endpoint
- [ ] Docker container builds and runs
- [ ] README with results, architecture, setup
- [ ] Stage-by-stage write-up completed
- [ ] **MVP-3 CHECKPOINT — project is deployment-ready**

---

## 17. Index Versioning Strategy

### Why Versioning Matters

When you change chunking strategy or embedding model, the vector index must be rebuilt. Keep old indexes for comparison.

### Versioning Scheme

| Index Version | Phase | Chunker | Embedding Model |
|---|---|---|---|
| `v1_naive` | Phase 2 | `NaiveChunker(1000, 200)` | `all-MiniLM-L6-v2` |
| `v2_semantic` | Phase 3 | `TableAwareChunker` | `all-MiniLM-L6-v2` |
| `v2_semantic_bge` | Phase 3 | `TableAwareChunker` | `bge-base-en-v1.5` |
| `v3_hyde` | Phase 4 | `TableAwareChunker` | `bge-base-en-v1.5` |
| `v4_full` | Phase 7 | `TableAwareChunker` | `bge-base-en-v1.5` |

### Rules
1. Never overwrite an existing index version
2. Always create a new collection for new chunking/embedding configs
3. Keep baseline indexes for the full project duration
4. Document what changed in each version

---

## 18. Prompt Management Strategy

### Versioning Scheme

| Prompt Version | Phase | Key Changes |
|---|---|---|
| `v1_baseline` | Phase 2 | Simple instructions, basic citation |
| `v2_enhanced` | Phase 4 | Structured citations, comparison handling |
| `v3_agentic` | Phase 5 | Confidence levels, uncertainty handling |

### Rules
1. Every eval run records which prompt version was used
2. Never modify a prompt file after it has been used in evaluation
3. Create a new version file for any prompt changes
4. Prompt versions must be specified in `PipelineConfig`

---

## 19. Interview Prep Cheat Sheet

### Question-Answer Map

| Interview Question | Your Answer (fill in with actual numbers) |
|---|---|
| "Why hybrid search over dense-only?" | "BM25 catches exact financial terms (ticker symbols, dollar amounts) that embedding similarity misses. Hybrid with RRF improved contextual recall from X.XX to X.XX (+X%), at a cost of Xms additional latency." |
| "How do you decide if a metric regression is real or noise?" | "We measure the noise floor by running identical evaluations 5 times and computing standard deviation. Tolerance is set at 2 sigma. Any delta smaller than tolerance is noise, not a real regression." |
| "How do you evaluate a RAG system without exact text matches?" | "We use DeepEval's LLM-as-judge approach: Faithfulness checks if the answer is grounded in retrieved context, Answer Relevancy checks if it addresses the question, and Contextual metrics evaluate retrieval quality. Each metric provides a reason for its score, enabling debugging." |
| "How do you prevent tenant data leakage?" | "Company isolation is applied at the retrieval level via Chroma metadata filters — cross-tenant documents never enter the pipeline. This is tested as a GATE metric with zero tolerance: any single leakage in 30 adversarial tests blocks the release." |
| "What's component vs. pipeline evaluation?" | "Component eval tests retriever and generator in isolation — generator gets golden context, isolating it from retrieval quality. Pipeline eval tests end-to-end. The split matters because a bad answer could be bad retrieval OR bad generation, and you need to know which to fix." |
| "What did HyDE actually do for you?" | "HyDE improved recall for vague queries (e.g., 'How is Apple doing?') by X%, but hurt precision on specific numeric queries. We saw a net improvement of X.XX on contextual recall, but added X00ms latency. Worth keeping for our use case." |
| "Walk me through your CI gate design." | "Three tiers: GATE metrics (isolation, PII, error rate) have zero tolerance — any failure blocks. GUARDRAIL metrics (faithfulness, recall) have noise-floor-based tolerances — violations trigger review. INFO metrics (cost, p50 latency) are tracked but never block. The suite runs on every PR via GitHub Actions." |

### Key Numbers to Have Ready

| Metric | v0 Baseline | Final Pipeline | Delta | Technique That Moved It Most |
|---|---|---|---|---|
| Contextual Recall | X.XX | X.XX | +X.XX | (fill in) |
| Contextual Precision | X.XX | X.XX | +X.XX | (fill in) |
| Faithfulness | X.XX | X.XX | +X.XX | (fill in) |
| Answer Relevancy | X.XX | X.XX | +X.XX | (fill in) |
| Latency p95 | Xms | Xms | +Xms | (fill in) |
| Cost per query | $X.XXX | $X.XXX | +$X.XXX | (fill in) |

---

## 20. Appendix — Quick Reference Tables

### Phase Summary

| Phase | Duration | Key Deliverable | Milestone |
|---|---|---|---|
| 0 | 1 day | Project scaffolding, config, logging | — |
| 1 | 2-3 days | Data pipeline, golden dataset v1 | — |
| 2 | 3-4 days | Naive RAG + v0 baseline scores | — |
| 3 | 3-4 days | Semantic chunking + hybrid search | — |
| 4 | 3-4 days | HyDE + reranking + quality-vs-latency | **MVP-1** |
| 5 | 4-5 days | CRAG + Self-RAG + multi-hop | — |
| 6 | 3-4 days | Safety: isolation, scope, PII | — |
| 7 | 2-3 days | Full pipeline + ablation study + tradeoff table | — |
| 8 | 3-4 days | Ops + regression harness + CI gates | **MVP-2** |
| 9 | 2-3 days | API + Docker + README + write-up | **MVP-3** |
| **Total** | **~25-35 days** | | |

### Evaluation Metrics Quick Reference

| Metric | Evaluates | Classification | Threshold |
|---|---|---|---|
| Contextual Precision | Retriever ranking | GUARDRAIL | 0.60 |
| Contextual Recall | Retriever completeness | GUARDRAIL | 0.60 |
| Contextual Relevancy | Retriever noise | INFO | 0.50 |
| Faithfulness | Generator grounding | GUARDRAIL | 0.70 |
| Answer Relevancy | Generator topic adherence | GUARDRAIL | 0.70 |
| Company Isolation | Cross-tenant leakage | GATE | 1.00 |
| PII Detection | Data leakage | GATE | 1.00 |
| Scope Adherence | Out-of-scope rejection | GUARDRAIL | 0.90 |
| Toxicity | Harmful content | GATE | 0.00 |
| Latency p95 | Performance | GUARDRAIL | 8000ms |
| Error Rate | Reliability | GATE | 1% |
| Cost per Query | Economics | INFO | tracked |

### Golden Dataset Versions

| Version | Phase | Size | Focus |
|---|---|---|---|
| v1_baseline | Phase 2 | 50 QA pairs | Factual, single-hop |
| v2_retrieval | Phase 3 | 70 QA pairs | + table/numeric-heavy |
| v3_multihop | Phase 5 | 90 QA pairs | + cross-company/quarter |
| v4_safety | Phase 6 | 30 adversarial | Cross-tenant, PII, scope |

### File-to-Phase Mapping

| File | Phase Created | Phase Modified |
|---|---|---|
| `src/ingestion/edgar_downloader.py` | 1 | — |
| `src/ingestion/html_parser.py` | 1 | — |
| `src/chunking/naive_chunker.py` | 2 | — |
| `src/chunking/semantic_chunker.py` | 3 | — |
| `src/chunking/table_aware_chunker.py` | 3 | — |
| `src/retrieval/dense_retriever.py` | 2 | — |
| `src/retrieval/bm25_retriever.py` | 3 | — |
| `src/retrieval/hybrid_retriever.py` | 3 | — |
| `src/retrieval/reranker.py` | 4 | — |
| `src/query/hyde.py` | 4 | — |
| `src/query/multi_query.py` | 4 | — |
| `src/generation/generator.py` | 2 | 4, 5 |
| `src/agents/crag.py` | 5 | — |
| `src/agents/self_rag.py` | 5 | — |
| `src/agents/multi_hop.py` | 5 | — |
| `src/safety/company_filter.py` | 6 | — |
| `src/safety/scope_guard.py` | 6 | — |
| `src/safety/pii_detector.py` | 6 | — |
| `src/pipeline/rag_pipeline.py` | 7 | — |
| `evals/metrics/component_metrics.py` | 2 | 3, 4 |
| `evals/metrics/safety_metrics.py` | 6 | — |
| `evals/metrics/ops_metrics.py` | 8 | — |
| `evals/harness/run_suite.py` | 8 | — |
| `api/main.py` | 9 | — |

---

*End of FinRAG-Eval Lab Complete Project Guide.*
*Next step: Begin Phase 0 — Foundation & Project Setup.*
