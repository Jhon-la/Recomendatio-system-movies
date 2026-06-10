"""Unit tests for recommender model interfaces."""

import numpy as np
import pandas as pd
import pytest

from src.models.popularity import PopularityRecommender, SegmentedPopularityRecommender
from src.models.collaborative import UserBasedCF, ItemBasedCF


def _make_train(
    n_users: int = 20, n_items: int = 30, n_ratings: int = 200, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "user_id": rng.integers(1, n_users + 1, size=n_ratings),
            "item_id": rng.integers(1, n_items + 1, size=n_ratings),
            "rating": rng.uniform(1, 5, size=n_ratings),
            "timestamp": sorted(rng.integers(1_000_000, 2_000_000, size=n_ratings)),
        }
    )


def _make_users(n_users: int = 20) -> pd.DataFrame:
    genders = ["M", "F"]
    return pd.DataFrame(
        {
            "user_id": list(range(1, n_users + 1)),
            "gender": [genders[i % 2] for i in range(n_users)],
            "age": [25] * n_users,
            "occupation": [0] * n_users,
            "zip_code": ["00000"] * n_users,
        }
    )


class TestBaseInterface:
    """Verify that all models implement fit/predict/recommend correctly."""

    @pytest.fixture
    def train(self) -> pd.DataFrame:
        return _make_train()

    @pytest.fixture
    def popularity(self, train: pd.DataFrame) -> PopularityRecommender:
        model = PopularityRecommender()
        model.fit(train)
        return model

    @pytest.fixture
    def user_cf(self, train: pd.DataFrame) -> UserBasedCF:
        model = UserBasedCF(n_neighbors=5)
        model.fit(train)
        return model

    @pytest.fixture
    def item_cf(self, train: pd.DataFrame) -> ItemBasedCF:
        model = ItemBasedCF(n_neighbors=5)
        model.fit(train)
        return model

    def test_popularity_recommend_returns_n(self, popularity: PopularityRecommender) -> None:
        recs = popularity.recommend(user_id=1, n=5)
        assert len(recs) <= 5

    def test_popularity_predict_returns_float(self, popularity: PopularityRecommender) -> None:
        score = popularity.predict(user_id=1, item_id=1)
        assert isinstance(score, float)

    def test_recommend_sorted_descending(self, popularity: PopularityRecommender) -> None:
        recs = popularity.recommend(user_id=1, n=10)
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)

    def test_exclude_seen_removes_seen_items(self, train: pd.DataFrame, popularity: PopularityRecommender) -> None:
        user_id = int(train["user_id"].iloc[0])
        seen = set(train[train["user_id"] == user_id]["item_id"].tolist())
        recs = popularity.recommend(user_id=user_id, n=20, exclude_seen=True)
        rec_ids = {item for item, _ in recs}
        assert rec_ids.isdisjoint(seen)

    def test_user_cf_recommend_returns_list(self, user_cf: UserBasedCF, train: pd.DataFrame) -> None:
        user_id = int(train["user_id"].iloc[0])
        recs = user_cf.recommend(user_id=user_id, n=5)
        assert isinstance(recs, list)

    def test_item_cf_recommend_returns_list(self, item_cf: ItemBasedCF, train: pd.DataFrame) -> None:
        user_id = int(train["user_id"].iloc[0])
        recs = item_cf.recommend(user_id=user_id, n=5)
        assert isinstance(recs, list)

    def test_unknown_user_returns_empty(self, user_cf: UserBasedCF) -> None:
        recs = user_cf.recommend(user_id=9999, n=5)
        assert recs == []

    def test_unknown_user_item_cf_returns_empty(self, item_cf: ItemBasedCF) -> None:
        recs = item_cf.recommend(user_id=9999, n=5)
        assert recs == []


class TestSegmentedPopularity:
    def test_fit_and_recommend(self) -> None:
        train = _make_train()
        users = _make_users()
        model = SegmentedPopularityRecommender(users=users)
        model.fit(train)
        recs = model.recommend(user_id=1, n=5)
        assert len(recs) > 0

    def test_unknown_gender_falls_back_to_global(self) -> None:
        train = _make_train()
        users = _make_users()
        # Use user_id not in users df
        model = SegmentedPopularityRecommender(users=users)
        model.fit(train)
        recs = model.recommend(user_id=9999, n=5)
        assert isinstance(recs, list)
