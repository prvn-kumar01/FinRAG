# Phase 3 -- Advanced Chunking & Hybrid Search: Report

> **Project**: FinRAG-Eval Lab  
> **Phase**: 3 -- Advanced Chunking & Hybrid Search  
> **Status**: ✅ Completed  
> **Date**: September 2026  

---

## 1. Executive Summary

Phase 3 targeted the core systemic weaknesses discovered during Phase 2 v0 baseline evaluation:
1. **Severe AAPL retrieval degradation**: AAPL Hit@5 was only **11.1%** because numeric revenue tables (`$391,035`, `$29,943`) were fractured across fixed 1000-character windows, and dense embeddings alone struggled with exact financial keywords.
2. **Table Boundary Splitting**: Fixed-size recursive chunking sliced financial statements mid-row, destroying tabular semantics.
3. **Comparative & Multi-hop failures**: Pure dense retrieval struggled when questions referenced multiple periods or exact item identifiers.

### Key Results & Wins
- **Hit Rate @ 10**: Increased from **72.0% → 76.0%** ($\Delta$ = **+4.0%**)
- **Hit Rate @ 5**: Increased from **52.0% → 64.0%** ($\Delta$ = **+12.0%**)
- **MRR (Mean Reciprocal Rank)**: Jumped from **0.4165 → 0.5054** ($\Delta$ = **+0.0889**, a **+21.3% relative improvement**)
- **Mean Token Recall**: Jumped from **83.4% → 90.1%** ($\Delta$ = **+6.64%**)
- **AAPL Hit@5 Breakthrough**: Surged from **11.1% → 55.6%** ($\Delta$ = **+44.45 percentage points**), with MRR surging from **0.0782 → 0.3333** (**+326% relative gain**)
- **Numeric Accuracy**: Numeric query Hit@10 rose from **71.4% → 85.7%** ($\Delta$ = **+14.3%**), with Token Recall reaching **92.2%**
- **Comparative Queries**: Hit@10 reached **100.0%** (up from **50.0%**), with Token Recall reaching **95.0%**

---

## 2. Phase Objectives & Completion Status

| # | Objective | Status | Implementation Details |
|---|-----------|--------|------------------------|
| 1 | Zero-LangChain Semantic Chunker | ✅ Done | Sentence splitting + cosine similarity drop thresholding via `SentenceTransformer` |
| 2 | Table-Aware Chunker Orchestrator | ✅ Done | Keeps `[TABLE]...[/TABLE]` intact, attaches 3-sentence context prefixes, enriches metadata |
| 3 | BM25 Sparse Keyword Retriever | ✅ Done | `BM25Okapi` with tokenization preserving financial symbols (`$`, `%`, commas, tickers) |
| 4 | Reciprocal Rank Fusion (RRF) | ✅ Done | Fuses Dense + BM25 ranks with $k=60$, ensuring fair rank blending |
| 5 | Hybrid RAG Pipeline | ✅ Done | End-to-end `HybridRAGPipeline` with CLI for indexing (`v2_hybrid`) and querying |
| 6 | Unit Test Suite | ✅ Done | 20 unit & integration tests covering tokenization, fusion, chunking, and isolation |
| 7 | Full Evaluation & Delta Benchmarking | ✅ Done | Evaluated against all 25 golden QA pairs with direct comparisons to v0 baseline |

---

## 3. Architecture Overview

```
                      User Question
                            │
               ┌────────────┴────────────┐
               │                         │
               ▼                         ▼
      Dense Retriever              BM25 Retriever
 (ChromaDB + all-MiniLM-L6-v2)    (rank-bm25 Okapi)
               │                         │
      Top-2k Dense Results      Top-2k BM25 Results
               │                         │
               └────────────┬────────────┘
                            │
                            ▼
              Reciprocal Rank Fusion (RRF)
               Score = Σ 1 / (60 + rank_i)
                            │
                            ▼
                    Top-10 Re-ranked
                     Context Chunks
               (Table-Aware + Semantic)
                            │
                            ▼
                      Groq Generator
                     (qwen/qwen3.8-27b)
                            │
                            ▼
                   Grounded Financial
                        Response
```

---

## 4. Components Implemented

### 4.1 Chunking Layer (`src/chunking/`)

#### [`semantic_chunker.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/chunking/semantic_chunker.py)
- **Design Philosophy**: Built natively with `SentenceTransformer` and NumPy—zero heavy LangChain dependencies.
- **Breakpoint Detection**:
  1. Splits input text into discrete sentences using regex and punctuation boundaries.
  2. Embeds all sentences with `all-MiniLM-L6-v2`.
  3. Computes cosine distances between sequential sentence embeddings.
  4. Identifies topic transitions using a percentile-based threshold (default: 30th percentile of distance distribution).
  5. Assembles sentence groups and enforces a minimum segment threshold (`MIN_SEMANTIC_CHUNK_SIZE = 200` chars) to avoid micro-chunks.

#### [`table_aware_chunker.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/chunking/table_aware_chunker.py)
- **Table Preservation**:
  - Scans filing text for `[TABLE: table_X]...[/TABLE]` tags extracted during Phase 1.
  - Keeps tables completely atomic—no row or column is severed across chunk boundaries.
  - Prepends up to 3 preceding sentences as a context header (`[Table Context: ...]`), giving dense embeddings and BM25 necessary introductory semantic context.
- **Non-Table Splitting**:
  - Delegates prose sections to `SemanticChunker` for coherent semantic boundary splitting.
- **Rich Metadata**:
  - Sets `has_table: True/False`, `chunk_type: "table" | "text"`, `table_id`, alongside original document metadata (`company`, `fiscal_period`, `item_id`).

### 4.2 Retrieval Layer (`src/retrieval/`)

#### [`bm25_retriever.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/retrieval/bm25_retriever.py)
- **Sparse Inverted Index**: Built on `rank_bm25.BM25Okapi`.
- **Financial-Specific Tokenization**:
  - Preserves currency symbols (`$391,035` or `$391.0 billion`), percentages (`16%`, `2%`), section identifiers (`Item 1A`, `Item 1C`), and ticker symbols (`AAPL`, `MSFT`, `TSLA`).
  - Converts words to lowercase while keeping alphanumeric-and-symbol financial tokens uncorrupted.
- **Persistence**: Fast binary serialization to `vectorstores/v2_hybrid/bm25/bm25_index.pkl`.
- **Post-Retrieval Filtering**: Metadata filtering supports single-key and multi-key company scoping.

#### [`hybrid_retriever.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/retrieval/hybrid_retriever.py)
- **Reciprocal Rank Fusion**:
  $$\text{RRF}(d) = \sum_{m \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_m(d)}$$
  where $k = 60$ ensures smooth discounting and prevents extreme outlier scores from dominating.
- **Over-Retrieval**: Fetches `top_k * 2` items from both retrievers to ensure strong candidates are pooled before fusion.
- **Unified Interface**: Implements `BaseRetriever`, allowing seamless drop-in replacement into any downstream pipeline.

### 4.3 Pipeline & Evaluation (`src/pipeline/`, `evals/`)

#### [`hybrid_pipeline.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/src/pipeline/hybrid_pipeline.py)
- Glues `TableAwareChunker`, `HybridRetriever`, and `RAGGenerator`.
- Persists indexes under `vectorstores/v2_hybrid/`.
- Supports CLI queries with `--build-index`, `--query`, `--company`, and `--top-k`.

#### [`run_stage3_eval.py`](file:///c:/Praveen/DS%20Projects/Advanced%20RAG/evals/harness/run_stage3_eval.py)
- Fully automated evaluation harness benchmarking all 25 golden test cases.
- Computes deterministic metrics (Hit@10, Hit@5, MRR, Token Recall).
- Calculates exact deltas against `results/phase2_baseline.json`.
- Outputs clean ASCII summary tables compatible with all operating systems and encodings.

---

## 5. Quantitative Evaluation & Benchmark Results

### 5.1 Overall Aggregate Comparison (Phase 2 vs Phase 3)

| Metric | Phase 2 (Naive Baseline) | Phase 3 (Table-Aware + Hybrid) | Delta ($\Delta$) | Relative Change |
|--------|--------------------------|--------------------------------|------------------|-----------------|
| **Hit Rate @ 10** | 72.0% | **76.0%** | **+4.0%** | +5.6% |
| **Hit Rate @ 5** | 52.0% | **64.0%** | **+12.0%** | **+23.1%** |
| **MRR** | 0.4165 | **0.5054** | **+0.0889** | **+21.3%** |
| **Mean Token Recall** | 83.44% | **90.08%** | **+6.64%** | +8.0% |

### 5.2 Performance by Company

| Company | Cases | Hit@10 (v0) | Hit@10 (v3) | $\Delta$ Hit@10 | Hit@5 (v0) | Hit@5 (v3) | $\Delta$ Hit@5 | MRR (v0) | MRR (v3) | $\Delta$ MRR |
|---------|-------|-------------|-------------|-----------------|------------|------------|----------------|----------|----------|--------------|
| **AAPL** | 9 | 55.6% | 55.6% | +0.0% | **11.1%** | **55.6%** | **+44.5%** | 0.0782 | **0.3333** | **+0.2551** |
| **MSFT** | 8 | 87.5% | 87.5% | +0.0% | 87.5% | 87.5% | +0.0% | 0.7500 | 0.7125 | -0.0375 |
| **TSLA** | 8 | 75.0% | **87.5%** | **+12.5%** | 62.5% | 50.0% | -12.5% | 0.4635 | **0.4918** | **+0.0283** |

> [!NOTE]
> **AAPL Retrieval Breakthrough**: In Phase 2, AAPL was failing almost entirely inside top-5 (Hit@5 was 11.1% and MRR was 0.0782). In Phase 3, Hit@5 surged by **+44.45%** to **55.56%**, and MRR surged by **+0.2551** to **0.3333**. Table preservation combined with exact keyword BM25 retrieval propelled relevant revenue excerpts straight to the top.

### 5.3 Performance by Question Category

| Category | Cases | Hit@10 (v0) | Hit@10 (v3) | $\Delta$ Hit@10 | Hit@5 (v3) | MRR (v0) | MRR (v3) | Token Recall (v0) | Token Recall (v3) | $\Delta$ Recall |
|----------|-------|-------------|-------------|-----------------|------------|----------|----------|-------------------|-------------------|-----------------|
| **Factual** | 11 | 72.7% | 72.7% | +0.0% | 72.7% | 0.3245 | **0.5409** | 83.99% | **89.70%** | +5.71% |
| **Numeric** | 7 | 71.4% | **85.7%** | **+14.3%** | 57.1% | 0.5143 | **0.5442** | 79.74% | **92.24%** | **+12.50%** |
| **Comparative**| 2 | 50.0% | **100.0%** | **+50.0%**| 50.0% | 0.0500 | **0.1875** | 80.80% | **95.00%** | **+14.20%** |
| **Risk** | 4 | 100.0% | 75.0% | -25.0% | 75.0% | 0.7857 | 0.6250 | 95.49% | 87.43% | -8.06% |
| **Multi-hop** | 1 | 0.0% | 0.0% | +0.0% | 0.0% | 0.0000 | 0.0000 | 60.00% | **80.00%** | +20.00% |

---

## 6. Deep-Dive Case Study: Case-by-Case Evolution

| Case ID | Company | Query | v0 Rank | v3 Rank | Outcome / Why It Improved |
|---------|---------|-------|---------|---------|---------------------------|
| `golden_001` | AAPL | Total net sales FY24 ($391,035M) | Rank 9 | **Rank 1** | **Table preservation**: Products & Services Performance table remained intact; BM25 matched "$391,035" and RRF ranked it #1. |
| `golden_006` | AAPL | Net sales % growth FY23 vs FY24 | Rank 10 | **Rank 4** | Dense + BM25 both found comparative revenue row; rank improved from dead last (10) into top-5 (4). |
| `golden_007` | AAPL | Item 1C Cybersecurity governance | **Missed (0)** | **Rank 4** | **Keyword matching win**: Dense alone missed Item 1C; BM25 matched "Item 1C" and "cybersecurity governance" cleanly. |
| `golden_008` | AAPL | Total net sales FY23 ($383,285M) | Rank 1 | **Rank 2** | Remained within top-2 with 100% token recall. |
| `golden_017` | TSLA | Total revenues FY24 ($97,690M) | Missed (0) | **Rank 2** | In v0, TSLA revenue table was split. In v3, `TableAwareChunker` preserved the table and BM25 pinned it at Rank 2. |
| `golden_018` | TSLA | Automotive revenues ($77,070M) | Missed (0) | **Rank 6** | Now captured in top-10; answer generated accurately ($77,070M). |

---

## 7. Remaining Limitations & Stage 4 Roadmap

While Phase 3 produced dramatic improvements across AAPL, numeric tables, and comparative queries, key challenges remain to be addressed in subsequent stages:

1. **Multi-Hop Queries Still Fail (`golden_025`)**:
   - Single retrieval cannot simultaneously pull cross-company comparative data (e.g. comparing AAPL vs TSLA vs MSFT in a single step).
   - *Stage 5 Solution*: Query decomposition, sub-query routing, and Multi-hop Agentic RAG.
2. **Dense/BM25 Disconnect on Complex Narrative Queries**:
   - For abstract questions without direct keywords (e.g., supply chain risk abstractions), BM25 can introduce irrelevant keyword noise into RRF.
   - *Stage 4 Solution*: **Cross-Encoder Reranking** (`bge-reranker-large` or `ms-marco-MiniLM-L-6-v2`) to re-score pooled candidates based on cross-attention between full query and document text.
3. **Query Vocabulary Mismatch**:
   - Users ask in natural language ("What does Apple say about hacking and digital security?"), while filings use formal legal phrasing ("Item 1C. Cybersecurity").
   - *Stage 4 Solution*: **HyDE (Hypothetical Document Embeddings)** and **Multi-Query Rewriting**.

---

## 8. Reproduction Instructions

```bash
# 1. Run all unit & integration tests
.venv\Scripts\pytest -v

# 2. Build the v2 hybrid index
.venv\Scripts\python.exe -m src.pipeline.hybrid_pipeline --build-index

# 3. Test interactive query
.venv\Scripts\python.exe -m src.pipeline.hybrid_pipeline --query "What was Apple's total net sales for fiscal year 2024?" --company AAPL

# 4. Run the full Phase 3 evaluation harness
.venv\Scripts\python.exe -m evals.harness.run_stage3_eval
```
