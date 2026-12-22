"""End-to-end pipeline metrics, token/cost estimation, and DeepEval wrapper (Phase 7).

Provides:
1. Token estimation using tiktoken (cl100k_base) with safe offline char/4 fallback
2. Reference cost-per-query estimation (explicitly labeled indicative API rates)
3. Deterministic Answer Numeric Fidelity & Grounding metrics (exact dollar/percent
   recall vs expected_answer, citation check, refusal detection)
4. Optional DeepEval LLM-as-judge runner for end-to-end Faithfulness / Answer Relevancy
"""
import re
from typing import Any, Dict, List, Optional

from config.settings import GENERATION_MODEL
from src import logger

# Indicative reference pricing (USD per 1M tokens).
# NOTE: Groq free-tier usage has $0 out-of-pocket cost; these rates reflect
# typical 70B/30B hosted inference pricing for apples-to-apples cost comparisons.
DEFAULT_INPUT_USD_PER_1M = 0.59
DEFAULT_OUTPUT_USD_PER_1M = 0.79

_TIKTOKEN_ENC = None
_TIKTOKEN_TRIED = False


def _get_encoder():
    global _TIKTOKEN_ENC, _TIKTOKEN_TRIED
    if not _TIKTOKEN_TRIED:
        _TIKTOKEN_TRIED = True
        try:
            import tiktoken

            _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken when cached, falling back to len(text)/4."""
    if not text:
        return 0
    enc = _get_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_usd_per_1m: float = DEFAULT_INPUT_USD_PER_1M,
    output_usd_per_1m: float = DEFAULT_OUTPUT_USD_PER_1M,
) -> float:
    """Estimate indicative LLM API cost in USD from token counts."""
    cost = (input_tokens / 1_000_000.0) * input_usd_per_1m + (
        output_tokens / 1_000_000.0
    ) * output_usd_per_1m
    return round(cost, 6)


def _extract_key_numbers(text: str) -> set[str]:
    """Extract normalized financial figures, ignoring citation tags, form IDs, and years."""
    cleaned = re.sub(r"\[[^\]]*\]", " ", text or "")
    cleaned = re.sub(r"\b10-[KQ]\b|\bItem\s+\d+[A-Z]?\b|\bFY\s*\d{2,4}\b", " ", cleaned, flags=re.IGNORECASE)
    found: set[str] = set()
    for match in re.findall(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", cleaned):
        norm = match.replace("$", "").replace(",", "").replace("%", "").strip()
        if not norm:
            continue
        if re.fullmatch(r"20\d{2}|19\d{2}", norm):
            continue
        if len(norm) >= 2 or "$" in match or "%" in match or "." in norm:
            found.add(norm)
    return found


def evaluate_answer_numeric_fidelity(
    actual_answer: str,
    expected_answer: str,
    context_text: str = "",
) -> Dict[str, Any]:
    """Compute deterministic answer fidelity metrics for financial QA.

    Returns:
        - numeric_recall: fraction of key numbers in expected_answer appearing in actual_answer
        - context_grounded_ratio: fraction of key numbers in actual_answer backed by context
        - has_citation: True if inline bracketed citation [AAPL ...] / [Excerpt ...] present
        - is_refusal: True if answer refuses due to insufficient context
    """
    lower = (actual_answer or "").lower()
    is_refusal = any(
        p in lower
        for p in ("i cannot find this information", "cannot find this information in the provided")
    )
    has_citation = bool(re.search(r"\[(?:AAPL|MSFT|TSLA|Excerpt|Web Source)[^\]]*\]", actual_answer or ""))

    exp_nums = _extract_key_numbers(expected_answer)
    act_nums = _extract_key_numbers(actual_answer)
    ctx_nums = _extract_key_numbers(context_text)

    numeric_recall = (len(exp_nums.intersection(act_nums)) / len(exp_nums)) if exp_nums else 1.0
    if context_text:
        grounded_ratio = (len(act_nums.intersection(ctx_nums)) / len(act_nums)) if act_nums else 1.0
    else:
        grounded_ratio = 1.0

    return {
        "numeric_recall": round(numeric_recall, 4),
        "context_grounded_ratio": round(grounded_ratio, 4),
        "has_citation": has_citation,
        "is_refusal": is_refusal,
    }


def run_deepeval_pipeline_sample(
    sample_cases: List[Dict[str, Any]],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Optional DeepEval LLM-as-judge evaluation on a small sample of pipeline outputs.

    Each item in sample_cases requires:
        - question, actual_output, retrieval_context (list[str]), expected_output
    """
    try:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
    except ImportError:
        logger.warning("deepeval is not installed; skipping LLM-as-judge sample.")
        return {"available": False, "cases": []}

    judge = model_name or f"groq/{GENERATION_MODEL}"
    faith_m = FaithfulnessMetric(threshold=0.70, model=judge)
    rel_m = AnswerRelevancyMetric(threshold=0.70, model=judge)

    results: List[Dict[str, Any]] = []
    for item in sample_cases:
        tc = LLMTestCase(
            input=item["question"],
            actual_output=item["actual_output"],
            retrieval_context=item["retrieval_context"],
            expected_output=item["expected_output"],
        )
        entry: Dict[str, Any] = {"id": item.get("id", ""), "question": item["question"]}
        try:
            faith_m.measure(tc)
            entry["faithfulness"] = round(float(faith_m.score), 4)
        except Exception as e:
            entry["faithfulness_error"] = str(e)
        try:
            rel_m.measure(tc)
            entry["answer_relevancy"] = round(float(rel_m.score), 4)
        except Exception as e:
            entry["answer_relevancy_error"] = str(e)
        results.append(entry)

    faith_vals = [r["faithfulness"] for r in results if "faithfulness" in r]
    rel_vals = [r["answer_relevancy"] for r in results if "answer_relevancy" in r]
    return {
        "available": True,
        "judge_model": judge,
        "mean_faithfulness": round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        "mean_answer_relevancy": round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None,
        "cases": results,
    }
