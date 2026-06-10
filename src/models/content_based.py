"""Content-Based recommender.

Builds a TF-IDF genre+title profile for every item, constructs a
rating-weighted user profile, and ranks candidates by cosine similarity.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.base import BaseRecommender
from src.features.content_features import build_user_profiles


class ContentBasedRecommender(BaseRecommender):
    """Content-based recommender using item feature vectors.

    The user profile is the L2-normalized, rating-weighted mean of the
    feature vectors of items the user has interacted with. Candidate items
    are ranked by cosine similarity to this profile.

    Attributes:
        feature_matrix: (n_items, n_features) L2-normalized content matrix.
        item_index: Mapping of item_id -> row index in feature_matrix.
        item_ids: Ordered list of item IDs.
        user_profiles: Mapping of user_id -> dense profile vector.
        seen: Mapping of user_id -> set of seen item_ids.
    """

    def __init__(
        self,
        feature_matrix: sp.csr_matrix,
        item_ids: np.ndarray,
    ) -> None:
        """Initialise ContentBasedRecommender.

        Args:
            feature_matrix: Pre-built L2-normalized content feature matrix.
            item_ids: Array of item IDs matching the matrix rows.
        """
        self.feature_matrix = feature_matrix
        self.item_ids: List[int] = [int(i) for i in item_ids]
        self.item_index: Dict[int, int] = {int(iid): idx for idx, iid in enumerate(item_ids)}
        self.user_profiles: Dict[int, np.ndarray] = {}
        self.seen: Dict[int, Set[int]] = {}
        # Dense item matrix for fast dot products
        self._item_dense: Optional[np.ndarray] = None

    def fit(self, train: pd.DataFrame) -> None:
        """Compute user profiles from training interactions.

        Args:
            train: DataFrame with columns [user_id, item_id, rating].
        """
        self.user_profiles = build_user_profiles(train, self.feature_matrix, np.array(self.item_ids))
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
        self._item_dense = self.feature_matrix.toarray()

    def predict(self, user_id: int, item_id: int) -> float:
        """Return cosine similarity between user profile and item vector.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Cosine similarity score in [-1, 1].
        """
        if user_id not in self.user_profiles or item_id not in self.item_index:
            return 0.0
        profile = self.user_profiles[user_id]
        i_idx = self.item_index[item_id]
        item_vec = self._item_dense[i_idx]  # type: ignore[index]
        return float(np.dot(profile, item_vec))

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N items by cosine similarity to the user profile.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
        if user_id not in self.user_profiles:
            return []
        profile = self.user_profiles[user_id]
        scores: np.ndarray = self._item_dense @ profile  # type: ignore[operator]

        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()
        result: List[Tuple[int, float]] = []
        for i_idx in np.argsort(scores)[::-1]:
            item_id = int(self.item_ids[i_idx])
            if item_id not in seen_items:
                result.append((item_id, float(scores[i_idx])))
            if len(result) == n:
                break
        return result
