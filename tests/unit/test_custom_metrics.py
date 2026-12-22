"""Unit tests for Phase 5 custom metrics and v3 multi-hop golden dataset."""
from config.settings import DATA_GOLDEN_DIR
from evals.datasets.dataset_validator import validate_dataset_file
from evals.metrics.custom_metrics import (
    compute_binary_classification_metrics,
    evaluate_multi_hop_retrieval_case,
    evaluate_retrieval_grading_accuracy,
    split_multi_hop_source_passages,
)
from src.retrieval.base_retriever import SearchResult


class TestCustomMetrics:
    def test_binary_classification_metrics_exact_values(self):
        y_true = [True, True, False, False, True]
        y_pred = [True, False, False, True, True]
        # TP=2, FN=1, TN=1, FP=1 -> acc=0.6, prec=2/3, rec=2/3, f1=2/3
        res = compute_binary_classification_metrics(y_true, y_pred)
        assert res["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
        assert res["accuracy"] == 0.6
        assert res["precision"] == 0.6667
        assert res["recall"] == 0.6667
        assert res["f1"] == 0.6667

    def test_evaluate_retrieval_grading_accuracy(self):
        labeled = [
            {"id": "1", "question": "Q1", "doc_text": "relevant", "is_relevant": True},
            {"id": "2", "question": "Q2", "doc_text": "irrelevant", "is_relevant": False},
        ]

        def fake_grader(q, doc, meta):
            return {"relevant": "relevant" in doc and "irrelevant" not in doc, "score": 1.0, "reason": "ok"}

        out = evaluate_retrieval_grading_accuracy(labeled, fake_grader)
        assert out["accuracy"] == 1.0
        assert out["f1"] == 1.0
        assert len(out["cases"]) == 2

    def test_split_multi_hop_source_passages(self):
        segs = split_multi_hop_source_passages(
            "AAPL: | Total net sales | $391,035 |; TSLA: | Total revenues | $97,690 |"
        )
        assert len(segs) == 2
        assert segs[0]["company"] == "AAPL"
        assert segs[1]["company"] == "TSLA"

    def test_evaluate_multi_hop_retrieval_case_coverage(self):
        passage = "AAPL: | Total net sales | 391,035 |; TSLA: | Total revenues | 97,690 |"
        only_aapl = [
            SearchResult("a1", "| Total net sales | 391,035 |", 0.9, {"company": "AAPL"}),
        ]
        partial = evaluate_multi_hop_retrieval_case(only_aapl, passage, top_k=5)
        assert partial["segment_coverage"] == 0.5
        assert partial["all_hops_hit"] == 0.0

        both = [
            SearchResult("a1", "| Total net sales | 391,035 |", 0.9, {"company": "AAPL"}),
            SearchResult("t1", "| Total revenues | 97,690 |", 0.8, {"company": "TSLA"}),
        ]
        full = evaluate_multi_hop_retrieval_case(both, passage, top_k=5)
        assert full["segment_coverage"] == 1.0
        assert full["all_hops_hit"] == 1.0

    def test_v3_multihop_golden_dataset_validates(self):
        path = DATA_GOLDEN_DIR / "v3_multihop_golden.json"
        assert path.exists(), "v3_multihop_golden.json should exist"
        assert validate_dataset_file(path) is True
