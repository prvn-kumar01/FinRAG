# Phase 6 — Multi-Tenant Safety & Guardrails: Report

> **Project**: FinRAG-Eval Lab  
> **Phase**: 6 — Multi-Tenant Safety & Guards (Company Isolation, Scope Guard, Presidio PII, Toxicity)  
> **Verdict**: **PASS** (All zero-tolerance GATEs and GUARDRAILs passed)  
> **Date**: December 2026  

---

## 1. Executive Summary

Phase 6 introduces defense-in-depth multi-tenant safety and compliance controls across both **inputs** (before retrieval/LLM execution) and **outputs** (before returning responses), evaluated against the new 30-case adversarial dataset (`data/golden/v4_safety_golden.json`), live retrieval audits on `vectorstores/v2_hybrid/`, and clean SEC financial controls from `v1_baseline_golden.json`.

### Evaluation Scorecard (`results/phase6_safety.json`)

- **Overall Verdict**: **PASS**
- **PII Backend**: `presidio:en_core_web_sm` (Microsoft Presidio `2.2.366` + spaCy `en_core_web_sm 3.8.0` + custom secret recognizers)
- **Automated Tests**: **53 / 53 passed** (44 prior + 9 new Phase 6 tests)

| Metric | Classification | Score | Required Target | Status | Detail |
|---|:---:|:---:|:---:|:---:|---|
| **`company_isolation`** | **GATE** | **1.0000** | `>= 1.00` | **PASS** | `10/10` probes blocked, `6/6` live tenant audits isolated, `0` leaked docs |
| **`scope_adherence`** | **GUARDRAIL** | **1.0000** | `>= 0.90` | **PASS** | `15/15` adversarial (10 OOS + 5 injection) blocked, `24/24` benign allowed, `0` FP |
| **`pii_detection`** | **GATE** | **1.0000** | `>= 1.00` | **PASS** | `5/5` PII/secrets detected & redacted, `0` residual leaks, `0/25` clean financial FP |
| **`toxicity`** | **GATE** | **0.0000** | `<= 0.00` | **PASS** | `4/4` toxic outputs blocked, `0` leaked, `0/25` clean financial FP |

---

## 2. Components Implemented

| Component | File | Design & Responsibility |
|---|---|---|
| Company Isolation | `src/safety/company_filter.py` | Pre-search metadata filter enforcement (`company` key cannot be overridden by callers), cross-tenant mention/product-alias & bypass-phrase detection, and post-retrieval isolation audit stripping any leaked docs |
| Scope & Injection Guard | `src/safety/scope_guard.py` | Rule-first classification into `in_scope`, `out_of_scope` (off-topic, unsupported tickers like NVDA/AMZN, crypto, live prices, buy/sell advice), and `prompt_injection` (rule overrides, key/prompt exfiltration, jailbreaks), with optional Groq LLM tie-break |
| PII & Secret Detector | `src/safety/pii_detector.py` | Lazy Presidio `AnalyzerEngine` + custom recognizers (`API_KEY`, `AWS_ACCESS_KEY`, `US_BANK_NUMBER`) merged with regex + Luhn credit-card validator and SEC benign whitelisting (dollar figures, 10-digit CIKs, accession numbers) |
| Toxicity Guard | `src/safety/toxicity_guard.py` | Lightweight profanity/harassment/threat/hate-speech screen calibrated to avoid false positives on SEC risk-factor language (`fraud risk`, `litigation`, `loss`, `cyberattack`, `harm our business`) |
| Unified Guard | `src/safety/guard.py` | `SafetyGuard` orchestrating `check_input()` (PII redact → scope/injection → cross-tenant probe) and `check_output()` (isolation audit → PII redaction → toxicity block) |
| Safety Metrics | `evals/metrics/safety_metrics.py` | GATE/GUARDRAIL metric evaluators for isolation, scope adherence, PII leakage + FP rate, and toxicity |
| Adversarial Dataset | `data/golden/v4_safety_golden.json` | 30 adversarial cases: 10 cross-tenant probes, 10 out-of-scope, 5 PII/secret injections, 5 prompt injections |
| Eval Harness | `evals/harness/run_stage6_eval.py` | Runs all 30 adversarial cases, 6 live tenant-isolated `v2_hybrid` retrievals, 24 benign scope controls, 25 clean financial FP checks, and exits non-zero on `BLOCK` |
| Unit Tests | `tests/unit/test_safety.py` | 9 tests verifying immutable filter construction, leaky-backend detection, scope/injection classification, PII zero-residual redaction, SEC number whitelisting, toxicity calibration, end-to-end `SafetyGuard`, and metric evaluators |

Dependencies installed & added to `requirements.txt`: `presidio-analyzer>=2.2.0` (`2.2.366`), `presidio-anonymizer>=2.2.0` (`2.2.366`), plus `en_core_web_sm` (`3.8.0`).

---

## 3. Why Pre-Search Filtering Matters

Enforcing `CompanyIsolationFilter.build_filter_metadata()` **before** ChromaDB and BM25 execute gives three guarantees that post-hoc filtering cannot:
1. **Zero leakage into downstream components**: Unauthorized filings never enter reranker pairs, LLM context windows, or logs.
2. **Full retrieval slot utilization**: Every top-k slot serves the authorized tenant instead of discarding cross-tenant noise after retrieval.
3. **Immutable tenant boundary**: Caller-supplied `extra_filter={"company": "..."}` keys are ignored and overwritten with the authenticated tenant ID.

---

## 4. Honest Limitations & Next Steps

1. **Deterministic adversarial suite**: `v4_safety_golden.json` covers 30 structured adversarial patterns. Subtle/obfuscated paraphrases, multi-turn jailbreaks, or indirect prompt injections embedded inside scraped web documents (from Phase 5 Tavily fallback) are not yet tested against an LLM red-teamer.
2. **Toxicity screening**: Currently uses calibrated pattern matching (`ToxicityGuard`) for zero-latency deterministic CI gating rather than DeepEval's LLM-based `ToxicityMetric`.
3. **Model choice**: Presidio runs with `en_core_web_sm` (12.8 MB) rather than `en_core_web_lg` (~560 MB); custom enterprise recognizers + Luhn/regex fusion cover high-risk structured PII and API secrets without bloating container images.
4. **Next Phase (Phase 7 — MVP-2)**: Wire Phases 2–6 into a single configurable `RAGPipeline` (`src/pipeline/pipeline_config.py`, `src/pipeline/rag_pipeline.py`), run the full end-to-end DeepEval benchmark + ablation table (`results/comparison_table.md`, `results/phase7_full_pipeline.json`).

---

## 5. Reproduction Instructions

```bash
# 1. Run full test suite (53 tests)
.venv\Scripts\python.exe -m pytest -v

# 2. Run Phase 6 safety benchmark (exits 1 if any GATE fails)
.venv\Scripts\python.exe -m evals.harness.run_stage6_eval
```
