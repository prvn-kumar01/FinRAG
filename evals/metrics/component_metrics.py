"""Evaluation metrics for FinRAG-Eval Lab components.

Implements:
1. Fast, deterministic local retrieval metrics (HitRate@k, MRR@k, Token Overlap Recall)
2. Production LLM-as-a-judge metrics via DeepEval (Faithfulness, Answer Relevancy, Contextual Precision/Recall)
"""
import re
from typing import Any, Dict, List, Optional

from config.settings import (
    ANSWER_RELEVANCY_THRESHOLD,
    CONTEXTUAL_PRECISION_THRESHOLD,
    CONTEXTUAL_RECALL_THRESHOLD,
    CONTEXTUAL_RELEVANCY_THRESHOLD,
    FAITHFULNESS_THRESHOLD,
    GENERATION_MODEL,
)
from src import logger


def normalize_text_for_eval(text: str) -> str:
    """Lowercase and normalize whitespace and punctuation for exact passage matching."""
    cleaned = re.sub(r"[^\w\s\$\%]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_string_overlap_recall(retrieved_text: str, source_passage: str) -> float:
    """Compute token recall of source_passage against concatenated retrieved context."""
    source_tokens = set(normalize_text_for_eval(source_passage).split())
    if not source_tokens:
        return 1.0

    retrieved_tokens = set(normalize_text_for_eval(retrieved_text).split())
    overlap = source_tokens.intersection(retrieved_tokens)
    return len(overlap) / len(source_tokens)


def evaluate_retrieval_case(
    retrieved_chunks: List[Dict[str, Any]],
    source_passage: str,
    top_k: int = 10,
) -> Dict[str, float]:
    """Compute deterministic retrieval metrics for a single question.
    
    Returns:
    - hit: 1.0 if any retrieved chunk has significant overlap (>60%) with source passage, else 0.0
    - mrr: reciprocal rank of the first matching chunk
    - recall: overall token overlap recall of source passage across all top-k chunks
    - first_match_rank: rank (1-indexed) or 0
    """
    chunks_to_check = retrieved_chunks[:top_k]
    norm_source = normalize_text_for_eval(source_passage)
    source_tokens = set(norm_source.split())

    hit = 0.0
    mrr = 0.0
    first_match_rank = 0

    for rank, chunk in enumerate(chunks_to_check, 1):
        chunk_text = chunk.text if hasattr(chunk, "text") else chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        norm_chunk = normalize_text_for_eval(chunk_text)

        # Check for substring match or high token overlap (> 65%)
        token_overlap = len(source_tokens.intersection(norm_chunk.split())) / max(1, len(source_tokens))
        if norm_source in norm_chunk or token_overlap >= 0.65:
            hit = 1.0
            mrr = 1.0 / rank
            first_match_rank = rank
            break

    # Full context recall across all retrieved chunks
    full_retrieved = " ".join(
        (c.text if hasattr(c, "text") else c.get("text", "") if isinstance(c, dict) else str(c))
        for c in chunks_to_check
    )
    full_recall = compute_string_overlap_recall(full_retrieved, source_passage)

    return {
        "hit": hit,
        "mrr": mrr,
        "token_recall": round(full_recall, 4),
        "match_rank": first_match_rank,
    }


def get_deepeval_metrics(
    model_name: Optional[str] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Instantiate DeepEval metrics with configured thresholds."""
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            ContextualRelevancyMetric,
            FaithfulnessMetric,
        )

        judge_model = model_name or f"groq/{GENERATION_MODEL}"
        th = thresholds or {}

        metrics = {
            "faithfulness": FaithfulnessMetric(
                threshold=th.get("faithfulness", FAITHFULNESS_THRESHOLD),
                model=judge_model,
            ),
            "answer_relevancy": AnswerRelevancyMetric(
                threshold=th.get("answer_relevancy", ANSWER_RELEVANCY_THRESHOLD),
                model=judge_model,
            ),
            "contextual_precision": ContextualPrecisionMetric(
                threshold=th.get("contextual_precision", CONTEXTUAL_PRECISION_THRESHOLD),
                model=judge_model,
            ),
            "contextual_recall": ContextualRecallMetric(
                threshold=th.get("contextual_recall", CONTEXTUAL_RECALL_THRESHOLD),
                model=judge_model,
            ),
            "contextual_relevancy": ContextualRelevancyMetric(
                threshold=th.get("contextual_relevancy", CONTEXTUAL_RELEVANCY_THRESHOLD),
                model=judge_model,
            ),
        }
        return metrics
    except ImportError:
        logger.warning("deepeval not installed or importable.")
        return {}
