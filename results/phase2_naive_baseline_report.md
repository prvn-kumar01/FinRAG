# Phase 2 -- Naive RAG Baseline + v0 Evaluation: Report

> **Project**: FinRAG-Eval Lab  
> **Phase**: 2 -- Naive RAG Baseline + v0 Evaluation  
> **Status**: ✅ Completed  
> **Date**: September 2026  

---

## 1. Phase Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Implement fixed-size recursive chunking with metadata preservation | ✅ Done |
| 2 | Build dense vector retrieval with ChromaDB + SentenceTransformer | ✅ Done |
| 3 | Create LLM generation layer using Groq with YAML prompt templates | ✅ Done |
| 4 | Wire end-to-end Naive RAG pipeline (chunk → embed → retrieve → generate) | ✅ Done |
| 5 | Build evaluation framework with deterministic retrieval + DeepEval metrics | ✅ Done |
| 6 | Run baseline evaluation and establish v0 reference scores | ✅ Done |

---

## 2. Architecture Overview

```
User Question
     │
     ▼
NaiveChunker ──► Splits processed filings (1000 chars, 200 overlap)
     │
     ▼
DenseRetriever ──► Embeds chunks with all-MiniLM-L6-v2 → ChromaDB index
     │                      │
     │                      ▼
     │               Cosine similarity search (top-k=10)
     │                      │
     ▼                      ▼
RAGGenerator ──► Formats context + calls Groq LLM
     │
     ▼
Structured Response (answer, sources, metadata)
```

---

## 3. Files Created / Modified

### 3.1 -- Chunking Layer (`src/chunking/`)

| File | Lines | Purpose |
|------|-------|---------|
| [`base_chunker.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/chunking/base_chunker.py) | ~50 | Abstract `BaseChunker` + `Chunk` dataclass (`chunk_id`, `text`, `metadata`, `char_start/end`, `chunk_index`) |
| [`naive_chunker.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/chunking/naive_chunker.py) | ~177 | Fixed-size recursive character splitter with priority separators (`\n\n` → `\n` → `. ` → ` ` → `""`) |

**NaiveChunker Configuration**:
- **Chunk size**: 1000 characters (configurable)
- **Overlap**: 200 characters (prevents context loss at boundaries)
- **Section-aware**: Chunks each 10-K section independently, preserving `company`, `filing_type`, `section_title`, `item_id` metadata

### 3.2 -- Retrieval Layer (`src/retrieval/`)

| File | Lines | Purpose |
|------|-------|---------|
| [`base_retriever.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/retrieval/base_retriever.py) | ~50 | Abstract `BaseRetriever` + `SearchResult` dataclass (`chunk_id`, `text`, `score`, `metadata`, `rank`) |
| [`dense_retriever.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/retrieval/dense_retriever.py) | ~180 | ChromaDB-backed dense retriever with `all-MiniLM-L6-v2` (384-dim embeddings) |

**DenseRetriever Design**:
- **Vector store**: ChromaDB `PersistentClient` with `hnsw:space: cosine`
- **Lazy loading**: Model and client initialized on first use via `@property`
- **Batching**: Chunks embedded in batches of 64, upserted in batches of 256
- **Metadata filtering**: Single-key and multi-key (`$and`) where clauses for company isolation
- **Score normalization**: `score = 1 - cosine_distance` → [0, 1]
- **Persisted at**: `vectorstores/v1_naive/`

### 3.3 -- Generation Layer (`src/generation/`)

| File | Lines | Purpose |
|------|-------|---------|
| [`generator.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/generation/generator.py) | ~137 | Groq LLM generator with YAML prompt templates + offline mock fallback |
| [`v1_baseline.yaml`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/config/prompts/v1_baseline.yaml) | ~30 | Prompt template: "Senior financial analyst" -- answer from context only, cite company/period, exact numbers |

**RAGGenerator Design**:
- **Model**: `qwen/qwen3.8-27b` on Groq (fast, structured output capable)
- **Temperature**: 0.1 (low for financial precision)
- **Context formatting**: Labeled excerpts with Company, Period, Section headers
- **Offline fallback**: If API fails, uses deterministic keyword-matching mock

### 3.4 -- Pipeline Layer (`src/pipeline/`)

| File | Lines | Purpose |
|------|-------|---------|
| [`naive_pipeline.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/pipeline/naive_pipeline.py) | ~174 | End-to-end pipeline: `NaiveChunker` → `DenseRetriever` → `RAGGenerator` with CLI |

**CLI Usage**:
```bash
# Build index
python -m src.pipeline.naive_pipeline --build-index

# Query
python -m src.pipeline.naive_pipeline --query "What was Apple's revenue in FY2024?" --company AAPL
```

### 3.5 -- Evaluation Framework (`evals/`)

| File | Lines | Purpose |
|------|-------|---------|
| [`component_metrics.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/evals/metrics/component_metrics.py) | ~150 | Deterministic retrieval metrics + DeepEval LLM-as-judge metric configuration |
| [`run_baseline_eval.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/evals/harness/run_baseline_eval.py) | ~205 | Full Phase 2 evaluation harness -- runs all 25 golden QA pairs, aggregates by company/category |

**Local Deterministic Metrics** (fast, no LLM needed):

| Metric | What It Measures |
|--------|-----------------|
| **Hit Rate@k** | Binary: did any top-k chunk contain the source passage? (>=65% token overlap) |
| **MRR@k** | Reciprocal rank of first matching chunk |
| **Token Overlap Recall** | Fraction of source passage tokens appearing in retrieved context |

**DeepEval LLM-as-Judge Metrics** (via Groq):

| Metric | Threshold | Type |
|--------|-----------|------|
| Faithfulness | 0.70 | Is the answer grounded in context? |
| Answer Relevancy | 0.70 | Does the answer address the question? |
| Contextual Precision | 0.60 | Are relevant chunks ranked higher? |
| Contextual Recall | 0.60 | Does the context cover the expected answer? |
| Contextual Relevancy | 0.50 | Is the retrieved context relevant? |

### 3.6 -- Tests

| File | Lines | Purpose |
|------|-------|---------|
| [`test_chunkers.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/tests/unit/test_chunkers.py) | ~68 | Unit tests: chunker initialization validation, metadata preservation, empty doc handling |
| [`test_retrievers.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/tests/unit/test_retrievers.py) | ~56 | Unit tests: dense indexing, retrieval, company isolation filter |

---

## 4. v0 Baseline Evaluation Results

> [!IMPORTANT]
> These are the **v0 reference scores** -- every future improvement is measured as a delta from these numbers.

### 4.1 -- Overall Aggregate Metrics

| Metric | v0 Score |
|--------|----------|
| **Hit Rate @ 10** | **72.0%** |
| **Hit Rate @ 5** | **52.0%** |
| **MRR** | **0.4165** |
| **Mean Token Recall** | **83.4%** |

### 4.2 -- By Company

| Company | Hit@10 | Hit@5 | MRR | Token Recall |
|---------|--------|-------|-----|--------------|
| **AAPL** | 55.6% | **11.1%** | 0.0782 | 81.1% |
| **MSFT** | 87.5% | 87.5% | 0.7500 | 86.7% |
| **TSLA** | 75.0% | 62.5% | 0.4635 | 82.8% |

### 4.3 -- By Category

| Category | Count | Hit@10 | MRR | Token Recall |
|----------|-------|--------|-----|--------------|
| **Risk** | 4 | **100.0%** | **0.7857** | **95.5%** |
| **Factual** | 11 | 72.7% | 0.3245 | 84.0% |
| **Numeric** | 7 | 71.4% | 0.5143 | 79.7% |
| **Comparative** | 2 | 50.0% | 0.0500 | 80.8% |
| **Multi-hop** | 1 | 0.0% | 0.0000 | 60.0% |

### 4.4 -- Notable Case-Level Findings

| Case | Company | Category | Hit@10 | Match Rank | Issue |
|------|---------|----------|--------|------------|-------|
| golden_001 | AAPL | factual | 1.0 | **9** | Revenue table found, but at rank 9 -- dense retrieval buries it |
| golden_002 | AAPL | numeric | **0.0** | -- | Cash balance in a table that was split across chunk boundaries |
| golden_004 | AAPL | factual | **0.0** | -- | Customer groups in early sections missed by dense embeddings |
| golden_006 | AAPL | comparative | 1.0 | **10** | Net sales growth comparison found at dead-last rank 10 |
| golden_007 | AAPL | factual | **0.0** | -- | Cybersecurity section (Item 1C) not retrieved at all |
| golden_025 | AAPL | multi-hop | **0.0** | -- | Cross-company comparison completely fails with single dense retrieval |

---

## 5. Weakness Analysis & Implications for Stage 3

> [!WARNING]
> **Critical weaknesses identified that Stage 3 must address:**

### 5.1 -- AAPL Retrieval Failure (Hit@5 = 11.1%)
- **Root cause**: Apple's financial tables (`$391,035` revenue, `$29,943` cash) are split across fixed-size chunk boundaries. Dense retrieval can't match exact dollar amounts.
- **Fix**: Table-aware chunking + BM25 keyword retrieval

### 5.2 -- Comparative/Multi-hop Questions Fail (Hit@10 = 50% / 0%)
- **Root cause**: Dense retrieval returns chunks from one filing section; can't reason across sections or companies.
- **Fix**: Hybrid search (BM25 catches exact terms like "FY2023 vs FY2024"), eventually multi-hop agents in Stage 5.

### 5.3 -- Numeric Tables Split at Boundaries
- **Root cause**: Fixed 1000-char chunks naively split `[TABLE]...[/TABLE]` blocks mid-row.
- **Fix**: Semantic chunker + table-aware chunker to keep tables atomic.

### 5.4 -- High Match Ranks (Rank 9-10)
- **Root cause**: Dense similarity for financial/numeric queries isn't precise enough to rank revenue tables above general prose.
- **Fix**: Reciprocal Rank Fusion (RRF) to boost chunks that both dense and BM25 agree are relevant.

---

## 6. Parameters & Configuration

| Parameter | Value |
|-----------|-------|
| Chunk Size | 1000 chars |
| Chunk Overlap | 200 chars |
| Embedding Model | `all-MiniLM-L6-v2` (384-dim) |
| Vector Store | ChromaDB (cosine similarity) |
| Collection Name | `v1_naive` |
| Top-k Retrieval | 10 |
| Generation Model | `qwen/qwen3.8-27b` on Groq |
| Temperature | 0.1 |
| Total Chunks Indexed | ~800+ across 3 companies |
| Golden QA Pairs | 25 (AAPL: 9, MSFT: 8, TSLA: 8) |

---

## 7. Artifacts Produced

| Artifact | Path |
|----------|------|
| Chroma Vector Store | `vectorstores/v1_naive/` |
| Baseline Results JSON | [`results/phase2_baseline.json`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/results/phase2_baseline.json) |
| Golden QA Dataset | [`data/golden/v1_baseline_golden.json`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/data/golden/v1_baseline_golden.json) |

---

## 8. How to Reproduce

```bash
# 1. Build the naive index (if not already built)
.venv\Scripts\python.exe -m src.pipeline.naive_pipeline --build-index

# 2. Test a single query
.venv\Scripts\python.exe -m src.pipeline.naive_pipeline --query "What was Apple's revenue in FY2024?" --company AAPL

# 3. Run full baseline evaluation
.venv\Scripts\python.exe -m evals.harness.run_baseline_eval

# 4. Run unit tests
.venv\Scripts\python.exe -m pytest tests/unit/test_chunkers.py tests/unit/test_retrievers.py -v
```
