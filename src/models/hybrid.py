"""Hybrid recommender combining a CF model and a Content-Based model.

Scores from each model are independently Min-Max normalized per user to [0, 1]
before being linearly blended with weight alpha.

    hybrid_score = alpha * cf_score + (1 - alpha) * cb_score
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.base import BaseRecommender


def _minmax_per_user(scores: Dict[int, float]) -> Dict[int, float]:
    """Min-Max normalize a per-user score dict to [0, 1].

    Args:
        scores: Mapping of item_id -> raw score.

    Returns:
        Mapping of item_id -> normalized score.
    """
    if not scores:
        return {}
    values = np.array(list(scores.values()))
    mn, mx = values.min(), values.max()
    if mx == mn:
        return {k: 0.0 for k in scores}
    return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}


class HybridRecommender(BaseRecommender):
    """Weighted linear blend of a CF model and a Content-Based model.

    Attributes:
        cf_model: Fitted collaborative filtering recommender.
        cb_model: Fitted content-based recommender.
        alpha: Weight given to the CF model (1 - alpha goes to CB).
        candidate_pool: Multiplier on N to gather enough CF+CB candidates.
    """

    def __init__(
        self,
        cf_model: BaseRecommender,
        cb_model: BaseRecommender,
        alpha: float = 0.5,
        candidate_pool: int = 100,
    ) -> None:
        """Initialise HybridRecommender.

        Args:
            cf_model: A fitted BaseRecommender (collaborative).
            cb_model: A fitted BaseRecommender (content-based).
            alpha: CF weight; must be in [0, 1].
            candidate_pool: Number of candidates drawn from each sub-model.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.alpha = alpha
        self.candidate_pool = candidate_pool
        self.seen: Dict[int, Set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        """Store seen items; sub-models must already be fitted.

        Args:
            train: Training interactions DataFrame.
        """
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()

    def predict(self, user_id: int, item_id: int) -> float:
        """Blend CF and CB predictions for a single (user, item) pair.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Blended score.
        """
        cf_score = self.cf_model.predict(user_id, item_id)
        cb_score = self.cb_model.predict(user_id, item_id)
        return self.alpha * cf_score + (1 - self.alpha) * cb_score

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N hybrid recommendations.

        Draws `candidate_pool` candidates from each sub-model, normalizes their
        scores per-user to [0, 1], blends them, and returns the top N.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples sorted by blended score descending.
        """
        pool = max(n * 5, self.candidate_pool)
        cf_recs = self.cf_model.recommend(user_id, n=pool, exclude_seen=exclude_seen)
        cb_recs = self.cb_model.recommend(user_id, n=pool, exclude_seen=exclude_seen)

        cf_scores: Dict[int, float] = {item: score for item, score in cf_recs}
        cb_scores: Dict[int, float] = {item: score for item, score in cb_recs}

        cf_norm = _minmax_per_user(cf_scores)
        cb_norm = _minmax_per_user(cb_scores)

        candidates = set(cf_norm) | set(cb_norm)
        blended: List[Tuple[int, float]] = []
        for item_id in candidates:
            score = (
                self.alpha * cf_norm.get(item_id, 0.0)
                + (1 - self.alpha) * cb_norm.get(item_id, 0.0)
            )
            blended.append((item_id, score))

        blended.sort(key=lambda x: x[1], reverse=True)
        return blended[:n]


def find_best_alpha(
    cf_model: BaseRecommender,
    cb_model: BaseRecommender,
    train: pd.DataFrame,
    val: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    alpha_step: float = 0.05,
) -> Tuple[float, Dict[float, Dict[str, float]]]:
    """Grid-search the optimal alpha on the validation set.

    Args:
        cf_model: A fitted collaborative filtering model.
        cb_model: A fitted content-based model.
        train: Training interactions (to identify seen items).
        val: Validation interactions.
        k: Evaluation cut-off.
        relevance_threshold: Minimum rating to consider relevant.
        alpha_step: Step size for the alpha grid.

    Returns:
        Tuple of:
            - best_alpha: Alpha value with highest NDCG@K on val set.
            - alpha_metrics: Mapping of alpha -> metrics dict.
    """
    from src.data.splitter import get_relevant_items
    from src.evaluation.metrics import compute_user_metrics, coverage

    relevant_map = get_relevant_items(val, relevance_threshold)
    eval_users = [u for u in relevant_map if relevant_map[u]]
    all_items = val["item_id"].nunique()

    alpha_values = np.arange(0.0, 1.0 + alpha_step / 2, alpha_step)
    alpha_metrics: Dict[float, Dict[str, float]] = {}
    best_alpha = 0.5
    best_ndcg = -1.0

    for alpha in alpha_values:
        alpha = round(float(alpha), 4)
        hybrid = HybridRecommender(cf_model, cb_model, alpha=alpha)
        hybrid.fit(train)

        user_metrics_list = []
        all_recs: Dict[int, List[int]] = {}
        for user_id in eval_users:
            recs = hybrid.recommend(user_id, n=k, exclude_seen=True)
            rec_items = [item for item, _ in recs]
            all_recs[user_id] = rec_items
            um = compute_user_metrics(rec_items, relevant_map[user_id], k)
            user_metrics_list.append(um)

        agg: Dict[str, float] = {}
        for key in user_metrics_list[0]:
            agg[key] = float(np.mean([m[key] for m in user_metrics_list]))
        agg["coverage"] = coverage(all_recs, all_items)
        alpha_metrics[alpha] = agg

        if agg["ndcg"] > best_ndcg:
            best_ndcg = agg["ndcg"]
            best_alpha = alpha

    return best_alpha, alpha_metrics
