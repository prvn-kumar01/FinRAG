# FinRAG-Eval Lab
### Production-Grade Advanced RAG + Evaluation Harness for Financial Filings

---

## 1. One-line description

A multi-company financial filings assistant (built over SEC 10-K/10-Q filings) that answers questions about revenue, growth, risk factors, and financial metrics — built incrementally through Advanced RAG techniques, with every addition validated by a DeepEval-based production evaluation harness with CI-style gating.

## 2. Objectives

This project is deliberately designed to serve three goals at once:

1. **Revise RAG & Advanced RAG concepts** — by implementing each technique from scratch (not just reading about it) and comparing it against a baseline.
2. **Build production-grade evaluation practice** — component-level, pipeline-level, application-level, and ops-level evals, wired into a CI-style regression harness with gate/guardrail/info distinctions.
3. **AI Engineer interview readiness** — end with concrete, defensible numbers ("hybrid search improved contextual recall from 0.61 to 0.78, but added 180ms latency") instead of vague claims.

## 3. Domain & dataset

- **Source**: SEC EDGAR (free public API, no key required) — `https://www.sec.gov/cgi-bin/browse-edgar`
- **Scope**: 2–3 companies' 10-K / 10-Q filings to start (e.g. Apple, Microsoft, Tesla — clean, well-formatted filings)
- **Formats used**: Both raw filing text/HTML and XBRL-tagged structured data (XBRL as a fallback/cross-check for numeric accuracy)
- **Why this domain**: numeric- and table-heavy content makes chunking strategy genuinely matter; comparisons across quarters/companies create natural multi-hop queries; wrong numbers are an unambiguous, gradeable hallucination — unlike subjective text quality.

## 4. High-level architecture

```
SEC EDGAR filings (HTML/XBRL)
        │
        ▼
  Ingestion & Chunking layer  ──► (naive → semantic/table-aware, revised in Stage 2)
        │
        ▼
  Retrieval layer  ──► (dense → hybrid BM25+dense w/ RRF, revised in Stage 2)
        │
        ▼
  Query transformation  ──► (HyDE, multi-query rewriting, added in Stage 3)
        │
        ▼
  Reranking  ──► (cross-encoder, added in Stage 3)
        │
        ▼
  Retrieval grading + fallback / multi-hop  ──► (Corrective/Self-RAG, added in Stage 4)
        │
        ▼
  Company-level isolation filter  ──► (metadata filtering, added in Stage 5)
        │
        ▼
  Generation (LLM answer + citations)
        │
        ▼
  DeepEval evaluation harness (component → pipeline → safety → ops → regression gate)
```

Each layer is built once as a naive/baseline version, evaluated, then upgraded — the eval harness is what proves each upgrade is actually worth keeping.

## 5. Tech stack

| Layer | Tool |
|---|---|
| Orchestration | LangGraph / LangChain |
| Vector store | Chroma or FAISS (local, zero-cost) |
| Keyword search | BM25 (rank_bm25 or Elasticsearch-lite) |
| Reranker | Cross-encoder (e.g. `bge-reranker` via HuggingFace) |
| LLM | Groq-hosted Llama-3 (consistent with existing projects, zero/low-cost) |
| Eval framework | DeepEval |
| API layer | FastAPI |
| Containerization | Docker |
| CI | GitHub Actions |
| Observability (optional, later) | Langfuse |

## 6. Build roadmap (8 stages)

| Stage | What gets built | What gets revised (RAG concept) | What gets evaluated |
|---|---|---|---|
| 1 | Naive RAG baseline: fixed-size chunking, dense retrieval, basic generation | Chunking basics, embeddings, vanilla RAG | Component baseline: Contextual Precision/Recall, Faithfulness, Answer Relevancy (this is the **v0 reference score**) |
| 2 | Semantic/table-aware chunking; hybrid search (BM25 + dense via Reciprocal Rank Fusion) | Chunking strategies, hybrid retrieval, RRF | Retriever component eval, delta vs v0 |
| 3 | HyDE, multi-query rewriting, cross-encoder reranking | Query transformation, reranking | Retriever + generator eval, delta vs Stage 2 |
| 4 | Retrieval grading + fallback (Corrective/Self-RAG); multi-hop retrieval for cross-quarter/cross-company queries | CRAG, Self-RAG, multi-hop reasoning | Faithfulness/hallucination delta; new custom metric: retrieval-grading accuracy |
| 5 | Metadata-based company-level isolation filter (treat each company's filings as a tenant); scope adherence; PII/leakage; toxicity | Multi-tenant RAG safety patterns | Company-isolation = zero-tolerance gate; scope/toxicity = safety gates |
| 6 | Full pipeline with all techniques combined | — | End-to-end Faithfulness/Relevancy/Correctness vs v0 baseline (the headline "before vs after" result) |
| 7 | Latency & cost-per-query tracked at every stage | — | Ops guardrails (latency p95, cost per query), quality-vs-cost tradeoff table |
| 8 | Metric registry (gate/guardrail/info), noise-floor-based tolerances, `run_suite.py`, GitHub Actions wiring | Regression testing methodology | Full CI-gated suite: PASS / REVIEW / BLOCK verdicts |

## 7. Evaluation framework details

- **Component-level**: retriever and generator tested independently (generator tested against fixed golden context, isolating it from retrieval quality)
- **Pipeline-level**: full RAG triad (retrieval + generation together) on end-to-end golden QA pairs
- **Application-level (safety)**: company-isolation (gate), scope adherence, PII/leakage, toxicity
- **Ops-level**: latency percentiles, cost per query, reliability/error rate — plain measurements, no LLM judge
- **Regression harness**: every metric classified as
  - `GATE` — must never regress (safety, isolation) → blocks release
  - `GUARDRAIL` — soft target, tolerance set from measured run-to-run noise → flagged for review if exceeded
  - `INFO` — tracked, never blocks

## 8. Deliverables (portfolio artifacts)

- Working multi-technique RAG system with before/after benchmark numbers for every Advanced RAG technique
- A reusable DeepEval-based eval harness (metric registry, golden datasets, CI suite)
- A quality-vs-cost tradeoff table across technique stacks
- A short write-up/README documenting each stage's hypothesis, result, and decision (keep/discard) — this doubles as interview prep material

## 9. Interview talking points this project produces

- "Why hybrid search over dense-only, and what did it cost in latency?"
- "How do you decide if a metric regression is real or noise?" → noise-floor tolerance methodology
- "How do you evaluate a RAG system without ground-truth text matches?" → G-Eval / LLM-judge with reference-based metrics
- "How do you prevent one tenant's data leaking into another's answer?" → metadata filtering + isolation gate design
- "What's the difference between component-level and pipeline-level RAG evaluation, and why does that split matter?"

---
*Next: Stage 1 implementation — SEC EDGAR ingestion, naive RAG baseline, first DeepEval script.*
