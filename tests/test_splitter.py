"""Unit tests for the temporal splitter and leakage check."""

import pandas as pd
import pytest

from src.data.splitter import (
    check_no_leakage,
    get_relevant_items,
    get_user_seen_items,
    temporal_split,
)


def _make_ratings(n: int = 1000, n_users: int = 50, n_items: int = 100) -> pd.DataFrame:
    """Generate synthetic ratings with monotonically increasing timestamps."""
    import numpy as np

    rng = np.random.default_rng(42)
    user_ids = rng.integers(1, n_users + 1, size=n)
    item_ids = rng.integers(1, n_items + 1, size=n)
    ratings = rng.uniform(1, 5, size=n)
    timestamps = sorted(rng.integers(1_000_000, 2_000_000, size=n))
    return pd.DataFrame(
        {"user_id": user_ids, "item_id": item_ids, "rating": ratings, "timestamp": timestamps}
    )


class TestTemporalSplit:
    def test_sizes_sum_to_total(self) -> None:
        ratings = _make_ratings(1000)
        train, val, test = temporal_split(ratings, train_ratio=0.8, val_ratio=0.1)
        assert len(train) + len(val) + len(test) == len(ratings)

    def test_train_ratio_approximate(self) -> None:
        ratings = _make_ratings(1000)
        train, val, test = temporal_split(ratings, train_ratio=0.8, val_ratio=0.1)
        assert abs(len(train) / len(ratings) - 0.8) < 0.02

    def test_temporal_order_train_before_val(self) -> None:
        ratings = _make_ratings(1000)
        train, val, _ = temporal_split(ratings)
        assert train["timestamp"].max() <= val["timestamp"].max()

    def test_temporal_order_val_before_test(self) -> None:
        ratings = _make_ratings(1000)
        _, val, test = temporal_split(ratings)
        assert val["timestamp"].max() <= test["timestamp"].max()

    def test_no_overlap_between_splits(self) -> None:
        ratings = _make_ratings(1000)
        train, val, test = temporal_split(ratings)
        assert set(train.index).isdisjoint(set(val.index))
        assert set(train.index).isdisjoint(set(test.index))
        assert set(val.index).isdisjoint(set(test.index))


class TestLeakageCheck:
    def test_no_leakage_passes(self) -> None:
        train = pd.DataFrame({"timestamp": [1, 2, 3]})
        eval_set = pd.DataFrame({"timestamp": [4, 5, 6]})
        assert check_no_leakage(train, eval_set) is True

    def test_leakage_raises(self) -> None:
        train = pd.DataFrame({"timestamp": [1, 2, 5]})
        eval_set = pd.DataFrame({"timestamp": [3, 6, 7]})
        with pytest.raises(AssertionError, match="Data leakage detected"):
            check_no_leakage(train, eval_set)

    def test_equal_timestamp_raises(self) -> None:
        train = pd.DataFrame({"timestamp": [1, 2, 3]})
        eval_set = pd.DataFrame({"timestamp": [3, 4, 5]})
        with pytest.raises(AssertionError):
            check_no_leakage(train, eval_set)


class TestHelpers:
    def test_get_user_seen_items(self) -> None:
        train = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [10, 20, 10]})
        seen = get_user_seen_items(train)
        assert seen[1] == {10, 20}
        assert seen[2] == {10}

    def test_get_relevant_items_threshold(self) -> None:
        val = pd.DataFrame(
            {"user_id": [1, 1, 1], "item_id": [10, 20, 30], "rating": [5.0, 3.0, 4.0]}
        )
        rel = get_relevant_items(val, relevance_threshold=4.0)
        assert rel[1] == {10, 30}
        assert 20 not in rel[1]
