import pytest
from abl.harness.scorer import (
    score_per_item_accuracy, score_jaccard, score_precision_recall,
    score_spearman_rank, score_rubric, compute_task_score,
)


class TestPerItemAccuracy:
    def test_perfect(self):
        assert score_per_item_accuracy({"CVE-1": "critical", "CVE-2": "high"},
                                        {"CVE-1": "critical", "CVE-2": "high"}) == 1.0
    def test_partial(self):
        assert score_per_item_accuracy({"CVE-1": "critical", "CVE-2": "medium"},
                                        {"CVE-1": "critical", "CVE-2": "high"}) == 0.5
    def test_missing_keys(self):
        assert score_per_item_accuracy({"CVE-1": "critical"},
                                        {"CVE-1": "critical", "CVE-2": "high"}) == 0.5
    def test_empty(self):
        assert score_per_item_accuracy({}, {"CVE-1": "critical"}) == 0.0


class TestJaccard:
    def test_perfect(self):
        assert score_jaccard(["A", "B", "C"], ["A", "B", "C"]) == 1.0
    def test_partial(self):
        assert score_jaccard(["A", "B"], ["A", "C"]) == pytest.approx(1/3)
    def test_no_overlap(self):
        assert score_jaccard(["A"], ["B"]) == 0.0
    def test_empty_extracted(self):
        assert score_jaccard([], ["A", "B"]) == 0.0


class TestPrecisionRecall:
    def test_perfect(self):
        p, r = score_precision_recall(["A", "B", "C"], ["A", "B", "C"])
        assert p == 1.0 and r == 1.0
    def test_partial_precision(self):
        p, r = score_precision_recall(["A", "B", "X"], ["A", "B"])
        assert p == pytest.approx(2/3) and r == 1.0
    def test_partial_recall(self):
        p, r = score_precision_recall(["A"], ["A", "B"])
        assert p == 1.0 and r == 0.5
    def test_empty(self):
        p, r = score_precision_recall([], ["A"])
        assert p == 0.0 and r == 0.0


class TestSpearmanRank:
    def test_perfect(self):
        assert score_spearman_rank(["A", "B", "C"], ["A", "B", "C"]) == 1.0
    def test_reversed(self):
        assert score_spearman_rank(["C", "B", "A"], ["A", "B", "C"]) == pytest.approx(-1.0)
    def test_partial_overlap(self):
        assert score_spearman_rank(["A", "B"], ["A", "B", "C"]) == pytest.approx(1.0)


class TestRubric:
    def test_perfect(self):
        assert score_rubric({"chain_1": 2, "chain_2": 2}, {"chain_1": 2, "chain_2": 2}) == 1.0
    def test_partial(self):
        assert score_rubric({"chain_1": 1, "chain_2": 0}, {"chain_1": 2, "chain_2": 2}) == pytest.approx(0.25)
    def test_missing(self):
        assert score_rubric({"chain_1": 2}, {"chain_1": 2, "chain_2": 2}) == 0.5


class TestComputeTaskScore:
    def test_mean(self):
        assert compute_task_score("mean(accuracy, jaccard)", {"accuracy": 0.8, "jaccard": 0.6}) == pytest.approx(0.7)
    def test_single(self):
        assert compute_task_score("mean(f1)", {"f1": 0.9}) == pytest.approx(0.9)
