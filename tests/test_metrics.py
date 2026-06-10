"""Unit tests for evaluation metrics."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    coverage,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestPrecisionAtK:
    def test_perfect(self) -> None:
        assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_zero(self) -> None:
        assert precision_at_k([1, 2, 3], {4, 5}, k=3) == pytest.approx(0.0)

    def test_partial(self) -> None:
        assert precision_at_k([1, 2, 3, 4], {1, 3}, k=4) == pytest.approx(0.5)

    def test_empty_recommended(self) -> None:
        assert precision_at_k([], {1, 2}, k=5) == 0.0

    def test_empty_relevant(self) -> None:
        assert precision_at_k([1, 2, 3], set(), k=3) == 0.0

    def test_k_larger_than_list(self) -> None:
        # top-3 but only 2 recs; precision penalised for empty slots
        assert precision_at_k([1, 2], {1, 2}, k=3) == pytest.approx(2 / 3)


class TestRecallAtK:
    def test_perfect(self) -> None:
        assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_zero(self) -> None:
        assert recall_at_k([1, 2, 3], {4, 5}, k=3) == pytest.approx(0.0)

    def test_partial(self) -> None:
        assert recall_at_k([1, 2, 3, 4], {1, 3, 5}, k=4) == pytest.approx(2 / 3)

    def test_empty_recommended(self) -> None:
        assert recall_at_k([], {1, 2}, k=5) == 0.0


class TestNDCGAtK:
    def test_perfect(self) -> None:
        assert ndcg_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_zero(self) -> None:
        assert ndcg_at_k([1, 2, 3], {4, 5}, k=3) == pytest.approx(0.0)

    def test_order_matters(self) -> None:
        # Hit at rank 1 should give higher NDCG than hit at rank 3
        ndcg_top = ndcg_at_k([1, 2, 3], {1}, k=3)
        ndcg_bottom = ndcg_at_k([2, 3, 1], {1}, k=3)
        assert ndcg_top > ndcg_bottom

    def test_empty(self) -> None:
        assert ndcg_at_k([], {1, 2}, k=5) == 0.0


class TestMRRAtK:
    def test_first_hit_rank_1(self) -> None:
        assert mrr_at_k([1, 2, 3], {1}, k=3) == pytest.approx(1.0)

    def test_first_hit_rank_2(self) -> None:
        assert mrr_at_k([2, 1, 3], {1}, k=3) == pytest.approx(0.5)

    def test_no_hit(self) -> None:
        assert mrr_at_k([1, 2, 3], {4}, k=3) == pytest.approx(0.0)

    def test_empty(self) -> None:
        assert mrr_at_k([], {1}, k=5) == 0.0


class TestCoverage:
    def test_full_coverage(self) -> None:
        recs = {1: [10, 20], 2: [30, 40]}
        assert coverage(recs, total_items=4) == pytest.approx(1.0)

    def test_partial_coverage(self) -> None:
        recs = {1: [10, 20]}
        assert coverage(recs, total_items=10) == pytest.approx(0.2)

    def test_zero_items(self) -> None:
        assert coverage({}, total_items=0) == 0.0
