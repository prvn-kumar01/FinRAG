"""Custom Phase 5 evaluation metrics for Agentic RAG.

Implements:
1. Retrieval-Grading Accuracy (Precision, Recall, F1, Accuracy, Confusion Matrix)
2. Multi-Hop Coverage & Multi-Document Hit Rate (supports semicolon-delimited
   multi-company source_passage strings like "AAPL: ...; TSLA: ...")
"""
from typing import Any, Callable, Dict, List

from evals.metrics.component_metrics import evaluate_retrieval_case


def compute_binary_classification_metrics(
    y_true: List[bool],
    y_pred: List[bool],
) -> Dict[str, Any]:
    """Compute TP, FP, TN, FN, precision, recall, F1, and accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        return {
            "count": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        }

    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "count": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def evaluate_retrieval_grading_accuracy(
    labeled_pairs: List[Dict[str, Any]],
    grade_fn: Callable[[str, str, Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a retrieval grader callable across labeled (question, doc_text, is_relevant) pairs.

    Args:
        labeled_pairs: List of dicts with keys:
            - question: str
            - doc_text: str
            - is_relevant: bool
            - metadata: optional dict
            - id: optional str
        grade_fn: Callable(question, doc_text, metadata) -> {"relevant": bool, ...}

    Returns:
        Aggregate precision/recall/F1/accuracy plus per-item diagnostic records.
    """
    y_true: List[bool] = []
    y_pred: List[bool] = []
    records: List[Dict[str, Any]] = []

    for idx, pair in enumerate(labeled_pairs):
        question = pair["question"]
        doc_text = pair["doc_text"]
        expected = bool(pair["is_relevant"])
        metadata = pair.get("metadata", {})

        out = grade_fn(question, doc_text, metadata)
        predicted = bool(out.get("relevant", False))

        y_true.append(expected)
        y_pred.append(predicted)
        records.append(
            {
                "id": pair.get("id", f"grade_{idx:03d}"),
                "question": question,
                "expected": expected,
                "predicted": predicted,
                "correct": expected == predicted,
                "score": out.get("score", 1.0 if predicted else 0.0),
                "reason": out.get("reason", ""),
                "is_mock": bool(out.get("is_mock", False)),
            }
        )

    summary = compute_binary_classification_metrics(y_true, y_pred)
    summary["cases"] = records
    return summary


def split_multi_hop_source_passages(source_passage: str) -> List[Dict[str, str]]:
    """Split a multi-company source_passage like 'AAPL: ...; TSLA: ...' into segments.

    Falls back to a single segment with company='' for standard single-doc passages.
    """
    import re

    parts = [p.strip() for p in re.split(r";\s*(?=[A-Z]{2,5}:)", source_passage.strip()) if p.strip()]
    segments: List[Dict[str, str]] = []
    for part in parts:
        m = re.match(r"^([A-Z]{2,5}):\s*(.+)$", part, re.DOTALL)
        if m:
            segments.append({"company": m.group(1), "passage": m.group(2).strip()})
        else:
            segments.append({"company": "", "passage": part})
    return segments or [{"company": "", "passage": source_passage}]


def evaluate_multi_hop_retrieval_case(
    retrieved_chunks: List[Any],
    source_passage: str,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Evaluate retrieval coverage across all required hops/segments of a QA pair.

    For single-hop passages, behaves identically to evaluate_retrieval_case with
    segment_coverage == hit. For multi-company passages (e.g. 'AAPL: ...; TSLA: ...'),
    checks each company's segment independently (optionally filtered to matching
    company metadata when present) and returns:
    - all_hops_hit: 1.0 if every segment is covered in top_k, else 0.0
    - segment_coverage: fraction of segments covered (e.g. 0.5 or 1.0)
    - hit: 1.0 if all_hops_hit (for multi-doc) else standard hit
    - mrr: average reciprocal rank across covered segments (or standard mrr)
    - token_recall: mean token recall across segments
    - segments: per-segment detail records
    """
    chunks_to_check = retrieved_chunks[:top_k]
    segments = split_multi_hop_source_passages(source_passage)

    if len(segments) == 1 and not segments[0]["company"]:
        base = evaluate_retrieval_case(chunks_to_check, source_passage, top_k=top_k)
        return {
            **base,
            "all_hops_hit": base["hit"],
            "segment_coverage": base["hit"],
            "segments": [
                {
                    "company": "",
                    "hit": base["hit"],
                    "match_rank": base["match_rank"],
                    "token_recall": base["token_recall"],
                }
            ],
        }

    seg_details: List[Dict[str, Any]] = []
    for seg in segments:
        target_company = seg["company"]
        if target_company:
            scoped = [
                c
                for c in chunks_to_check
                if (
                    (c.metadata if hasattr(c, "metadata") else c.get("metadata", {})).get("company", "").upper()
                    == target_company
                )
            ]
            # Fallback to all chunks if metadata missing
            eval_pool = scoped if scoped else chunks_to_check
        else:
            eval_pool = chunks_to_check

        res = evaluate_retrieval_case(eval_pool, seg["passage"], top_k=len(eval_pool) or top_k)
        seg_details.append(
            {
                "company": target_company,
                "hit": res["hit"],
                "match_rank": res["match_rank"],
                "token_recall": res["token_recall"],
                "mrr": res["mrr"],
            }
        )

    num_segs = len(seg_details)
    hits = sum(s["hit"] for s in seg_details)
    coverage = hits / num_segs if num_segs else 0.0
    all_hit = 1.0 if hits == num_segs else 0.0
    avg_mrr = sum(s["mrr"] for s in seg_details) / num_segs if num_segs else 0.0
    avg_recall = sum(s["token_recall"] for s in seg_details) / num_segs if num_segs else 0.0

    return {
        "hit": all_hit,
        "all_hops_hit": all_hit,
        "segment_coverage": round(coverage, 4),
        "mrr": round(avg_mrr, 4),
        "token_recall": round(avg_recall, 4),
        "match_rank": max((s["match_rank"] for s in seg_details), default=0) if all_hit else 0,
        "segments": seg_details,
    }
