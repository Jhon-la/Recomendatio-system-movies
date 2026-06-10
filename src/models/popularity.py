"""Popularity-based recommenders.

PopularityRecommender  — global top-N using Bayesian (Wilson-style) average.
SegmentedPopularityRecommender — per-gender demographic variant.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.base import BaseRecommender


def _bayesian_average(
    item_ratings: pd.DataFrame, m: float, C: float
) -> pd.Series:
    """Compute Bayesian (weighted) average per item.

    Formula: (v * R + m * C) / (v + m)
    where v = count of ratings, R = mean rating, m = prior weight, C = global mean.

    Args:
        item_ratings: DataFrame with columns [item_id, rating].
        m: Minimum-vote prior (e.g. quantile of rating counts).
        C: Global mean rating.

    Returns:
        Series indexed by item_id with Bayesian average values.
    """
    stats = item_ratings.groupby("item_id")["rating"].agg(["count", "mean"])
    stats.columns = ["v", "R"]
    stats["score"] = (stats["v"] * stats["R"] + m * C) / (stats["v"] + m)
    return stats["score"]


class PopularityRecommender(BaseRecommender):
    """Global popularity recommender using Bayesian average.

    Attributes:
        min_ratings_quantile: Quantile of rating counts used as the Bayesian prior.
        scores: Series indexed by item_id with Bayesian average scores.
        seen: Dictionary mapping user_id to set of seen item_ids.
    """

    def __init__(self, min_ratings_quantile: float = 0.25) -> None:
        """Initialise PopularityRecommender.

        Args:
            min_ratings_quantile: Quantile of item rating counts used as m.
        """
        self.min_ratings_quantile = min_ratings_quantile
        self.scores: Optional[pd.Series] = None
        self.seen: Dict[int, Set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        """Compute Bayesian average scores from training interactions.

        Args:
            train: DataFrame with columns [user_id, item_id, rating, timestamp].
        """
        counts = train.groupby("item_id")["rating"].count()
        m = float(counts.quantile(self.min_ratings_quantile))
        C = float(train["rating"].mean())
        self.scores = _bayesian_average(train, m, C).sort_values(ascending=False)
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
        self._all_items: List[int] = self.scores.index.tolist()

    def predict(self, user_id: int, item_id: int) -> float:
        """Return the Bayesian average score for item_id (user-independent).

        Args:
            user_id: Target user (ignored for popularity).
            item_id: Target item.

        Returns:
            Bayesian average score, or 0.0 if item unknown.
        """
        if self.scores is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return float(self.scores.get(item_id, 0.0))

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N globally popular items.

        Args:
            user_id: Target user identifier.
            n: Number of recommendations.
            exclude_seen: Whether to exclude items the user has already rated.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
        if self.scores is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()
        recs = [
            (item_id, float(score))
            for item_id, score in self.scores.items()
            if item_id not in seen_items
        ]
        return recs[:n]


class SegmentedPopularityRecommender(BaseRecommender):
    """Popularity recommender segmented by user gender.

    Fits one PopularityRecommender per gender group and falls back to the
    global model when the user's gender is unknown.

    Attributes:
        min_ratings_quantile: Bayesian prior quantile.
        segment_scores: Dict of gender -> Bayesian average scores.
        global_model: Fallback global PopularityRecommender.
        user_gender: Mapping of user_id -> gender label.
    """

    def __init__(
        self,
        users: pd.DataFrame,
        min_ratings_quantile: float = 0.25,
    ) -> None:
        """Initialise SegmentedPopularityRecommender.

        Args:
            users: Users DataFrame with columns [user_id, gender, ...].
            min_ratings_quantile: Quantile of rating counts used as m.
        """
        self.min_ratings_quantile = min_ratings_quantile
        self.user_gender: Dict[int, str] = users.set_index("user_id")["gender"].to_dict()
        self.segment_models: Dict[str, PopularityRecommender] = {}
        self.global_model: Optional[PopularityRecommender] = None
        self.seen: Dict[int, Set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        """Fit one popularity model per gender segment plus a global fallback.

        Args:
            train: DataFrame with columns [user_id, item_id, rating, timestamp].
        """
        train = train.copy()
        train["gender"] = train["user_id"].map(self.user_gender)

        self.global_model = PopularityRecommender(self.min_ratings_quantile)
        self.global_model.fit(train)

        for gender, group in train.groupby("gender"):
            model = PopularityRecommender(self.min_ratings_quantile)
            model.fit(group)
            self.segment_models[str(gender)] = model

        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()

    def predict(self, user_id: int, item_id: int) -> float:
        """Return the segment-specific score for item_id.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Segment-specific Bayesian average score.
        """
        gender = self.user_gender.get(user_id, None)
        model = self.segment_models.get(str(gender), self.global_model)
        return model.predict(user_id, item_id)  # type: ignore[union-attr]

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N items for the user's demographic segment.

        Args:
            user_id: Target user identifier.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-seen items.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
        gender = self.user_gender.get(user_id, None)
        model = self.segment_models.get(str(gender), self.global_model)
        seen = self.seen.get(user_id, set()) if exclude_seen else set()

        recs = [
            (item_id, float(score))
            for item_id, score in model.scores.items()  # type: ignore[union-attr]
            if item_id not in seen
        ]
        return recs[:n]
