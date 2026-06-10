"""Collaborative filtering models.

Implements:
- UserBasedCF  — cosine user-user similarity with k-NN weighted prediction.
- ItemBasedCF  — cosine item-item similarity with k-NN weighted prediction.
- SVDRecommender — matrix factorization via scikit-surprise SVD.
- ALSRecommender — implicit ALS via the `implicit` library.
"""

import warnings
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

from src.base import BaseRecommender

# Silence implicit library INFO logs
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_user_item_matrix(
    ratings: pd.DataFrame,
) -> Tuple[sp.csr_matrix, Dict[int, int], Dict[int, int], List[int], List[int]]:
    """Build a sparse user-item rating matrix.

    Args:
        ratings: DataFrame with columns [user_id, item_id, rating].

    Returns:
        Tuple of:
            - matrix: (n_users, n_items) CSR sparse matrix.
            - user_index: Mapping of user_id -> row index.
            - item_index: Mapping of item_id -> col index.
            - user_ids: List of user IDs (ordered by row).
            - item_ids: List of item IDs (ordered by col).
    """
    user_ids = sorted(ratings["user_id"].unique())
    item_ids = sorted(ratings["item_id"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    item_index = {it: i for i, it in enumerate(item_ids)}

    rows = ratings["user_id"].map(user_index).values
    cols = ratings["item_id"].map(item_index).values
    data = ratings["rating"].values.astype(np.float32)

    matrix = sp.csr_matrix(
        (data, (rows, cols)), shape=(len(user_ids), len(item_ids))
    )
    return matrix, user_index, item_index, user_ids, item_ids


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize an array to [0, 1] using Min-Max scaling."""
    mn, mx = scores.min(), scores.max()
    if mx == mn:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


# ---------------------------------------------------------------------------
# User-Based CF
# ---------------------------------------------------------------------------

class UserBasedCF(BaseRecommender):
    """User-based collaborative filtering using cosine similarity.

    Attributes:
        n_neighbors: Number of similar users to consider.
        matrix: Sparse user-item rating matrix.
        user_sim: Dense user-user cosine similarity matrix.
    """

    def __init__(self, n_neighbors: int = 20) -> None:
        """Initialise UserBasedCF.

        Args:
            n_neighbors: Number of nearest neighbours to use for prediction.
        """
        self.n_neighbors = n_neighbors
        self.matrix: Optional[sp.csr_matrix] = None
        self.user_index: Dict[int, int] = {}
        self.item_index: Dict[int, int] = {}
        self.item_ids: List[int] = []
        self.user_ids: List[int] = []
        self.user_sim: Optional[np.ndarray] = None
        self.seen: Dict[int, Set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        """Build user-user similarity matrix from training interactions.

        Args:
            train: DataFrame with [user_id, item_id, rating].
        """
        self.matrix, self.user_index, self.item_index, self.user_ids, self.item_ids = (
            _build_user_item_matrix(train)
        )
        dense = self.matrix.toarray()
        self.user_sim = cosine_similarity(dense)
        np.fill_diagonal(self.user_sim, 0.0)
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
        self._item_id_arr = np.array(self.item_ids)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating using k nearest neighbours.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Predicted rating or 0.0 if not computable.
        """
        if user_id not in self.user_index or item_id not in self.item_index:
            return 0.0
        u_idx = self.user_index[user_id]
        i_idx = self.item_index[item_id]
        sim_scores = self.user_sim[u_idx]  # type: ignore[index]
        top_k_idx = np.argsort(sim_scores)[::-1][: self.n_neighbors]
        weights = sim_scores[top_k_idx]
        ratings = self.matrix[top_k_idx, i_idx].toarray().flatten()  # type: ignore[index]
        mask = ratings > 0
        if not mask.any() or weights[mask].sum() == 0:
            return 0.0
        return float(np.dot(ratings[mask], weights[mask]) / weights[mask].sum())

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N recommendations using user similarity scores.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples.
        """
        if user_id not in self.user_index:
            return []
        u_idx = self.user_index[user_id]
        sim_scores = self.user_sim[u_idx]  # type: ignore[index]
        top_k_idx = np.argsort(sim_scores)[::-1][: self.n_neighbors]
        weights = sim_scores[top_k_idx]

        neighbour_matrix = self.matrix[top_k_idx].toarray()  # type: ignore[index]
        weighted_scores = weights @ neighbour_matrix
        weight_sum = np.where(neighbour_matrix > 0, weights[:, np.newaxis], 0.0).sum(axis=0)
        scores = np.divide(weighted_scores, weight_sum, where=weight_sum > 0, out=np.zeros_like(weighted_scores))

        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()
        result = []
        for i_idx in np.argsort(scores)[::-1]:
            item_id = int(self.item_ids[i_idx])
            if item_id not in seen_items and scores[i_idx] > 0:
                result.append((item_id, float(scores[i_idx])))
            if len(result) == n:
                break
        return result


# ---------------------------------------------------------------------------
# Item-Based CF
# ---------------------------------------------------------------------------

class ItemBasedCF(BaseRecommender):
    """Item-based collaborative filtering using cosine similarity.

    More stable than user-based CF because item profiles change slowly.

    Attributes:
        n_neighbors: Number of most-similar items used for each prediction.
    """

    def __init__(self, n_neighbors: int = 20) -> None:
        """Initialise ItemBasedCF.

        Args:
            n_neighbors: Number of nearest items used for prediction.
        """
        self.n_neighbors = n_neighbors
        self.matrix: Optional[sp.csr_matrix] = None
        self.user_index: Dict[int, int] = {}
        self.item_index: Dict[int, int] = {}
        self.item_ids: List[int] = []
        self.user_ids: List[int] = []
        self.item_sim: Optional[np.ndarray] = None
        self.seen: Dict[int, Set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        """Build item-item similarity matrix from training interactions.

        Precomputes the top-n_neighbors similar items per item so that
        recommend() only needs to look up neighbors rather than sorting the
        full similarity matrix on every call.

        Args:
            train: DataFrame with [user_id, item_id, rating].
        """
        self.matrix, self.user_index, self.item_index, self.user_ids, self.item_ids = (
            _build_user_item_matrix(train)
        )
        item_matrix = self.matrix.T.toarray()
        self.item_sim = cosine_similarity(item_matrix)
        np.fill_diagonal(self.item_sim, 0.0)
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()

        # Precompute top-n_neighbors neighbor indices and similarities per item
        n = self.n_neighbors
        top_idx = np.argpartition(self.item_sim, -n, axis=1)[:, -n:]
        row_idx = np.arange(len(self.item_ids))[:, np.newaxis]
        top_sim = self.item_sim[row_idx, top_idx]  # (n_items, n_neighbors)
        # Sort descending within each row
        order = np.argsort(top_sim, axis=1)[:, ::-1]
        self._top_neighbor_idx = np.take_along_axis(top_idx, order, axis=1)   # (n_items, k)
        self._top_neighbor_sim = np.take_along_axis(top_sim, order, axis=1)   # (n_items, k)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating as weighted average of similar-item ratings.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Predicted rating or 0.0 if not computable.
        """
        if user_id not in self.user_index or item_id not in self.item_index:
            return 0.0
        u_idx = self.user_index[user_id]
        i_idx = self.item_index[item_id]
        sim_scores = self.item_sim[i_idx]  # type: ignore[index]
        user_ratings = self.matrix[u_idx].toarray().flatten()  # type: ignore[index]
        rated_mask = user_ratings > 0
        if not rated_mask.any():
            return 0.0
        top_k = np.argsort(sim_scores * rated_mask)[::-1][: self.n_neighbors]
        weights = sim_scores[top_k]
        ratings_k = user_ratings[top_k]
        mask = ratings_k > 0
        if not mask.any() or weights[mask].sum() == 0:
            return 0.0
        return float(np.dot(ratings_k[mask], weights[mask]) / weights[mask].sum())

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N recommendations for a user.

        Score for each candidate item is the weighted average of similar-item
        ratings already given by the user.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples.
        """
        if user_id not in self.user_index:
            return []
        u_idx = self.user_index[user_id]
        user_ratings = self.matrix[u_idx].toarray().flatten()  # type: ignore[index]

        # Use precomputed top-n_neighbors per item; weight by user's actual ratings.
        # _top_neighbor_idx[i] = indices of top-k similar items to item i (from fit)
        # _top_neighbor_sim[i] = their corresponding similarity scores
        neighbor_ratings = user_ratings[self._top_neighbor_idx]   # (n_items, k)
        weighted = self._top_neighbor_sim * neighbor_ratings       # (n_items, k)
        # Only count neighbors the user has actually rated
        rated_mask = (neighbor_ratings > 0).astype(np.float32)
        w_sums = (self._top_neighbor_sim * rated_mask).sum(axis=1)
        weighted_sum = weighted.sum(axis=1)
        scores = np.where(w_sums > 0, weighted_sum / w_sums, 0.0)

        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()
        result = []
        for i_idx in np.argsort(scores)[::-1]:
            item_id = int(self.item_ids[i_idx])
            if item_id not in seen_items and scores[i_idx] > 0:
                result.append((item_id, float(scores[i_idx])))
            if len(result) == n:
                break
        return result


# ---------------------------------------------------------------------------
# SVD (via scikit-surprise)
# ---------------------------------------------------------------------------

class SVDRecommender(BaseRecommender):
    """SVD matrix factorization via scikit-surprise.

    Attributes:
        n_factors: Number of latent factors.
        n_epochs: Number of training epochs.
        lr_all: Learning rate for all parameters.
        reg_all: Regularization for all parameters.
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        seed: int = 42,
    ) -> None:
        """Initialise SVDRecommender.

        Args:
            n_factors: Number of latent factors.
            n_epochs: Training epochs.
            lr_all: SGD learning rate.
            reg_all: L2 regularization factor.
            seed: Random seed for reproducibility.
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.seed = seed
        self._algo: Any = None
        self._trainset: Any = None
        self.seen: Dict[int, Set[int]] = {}
        self._all_item_ids: List[int] = []

    def fit(self, train: pd.DataFrame) -> None:
        """Fit SVD model using scikit-surprise.

        Args:
            train: DataFrame with [user_id, item_id, rating].
        """
        from surprise import Dataset, Reader, SVD as SurpriseSVD

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(train[["user_id", "item_id", "rating"]], reader)
        self._trainset = data.build_full_trainset()

        self._algo = SurpriseSVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.seed,
            verbose=False,
        )
        self._algo.fit(self._trainset)
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
        self._all_item_ids = train["item_id"].unique().tolist()

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating using the SVD model.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Predicted rating.
        """
        if self._algo is None:
            raise RuntimeError("Model not fitted.")
        pred = self._algo.predict(str(user_id), str(item_id))
        return float(pred.est)

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N recommendations via SVD predicted ratings.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples.
        """
        if self._algo is None:
            raise RuntimeError("Model not fitted.")
        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()
        candidates = [it for it in self._all_item_ids if it not in seen_items]
        scores = [
            (item_id, float(self._algo.predict(str(user_id), str(item_id)).est))
            for item_id in candidates
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:n]


# ---------------------------------------------------------------------------
# ALS (via implicit)
# ---------------------------------------------------------------------------

class ALSRecommender(BaseRecommender):
    """ALS collaborative filtering via the `implicit` library.

    Ratings are treated as implicit confidence signals:
        confidence c_ui = 1 + alpha * r_ui

    Attributes:
        factors: Number of latent factors.
        iterations: Number of ALS iterations.
        regularization: L2 regularization.
        alpha_confidence: Confidence scaling factor.
    """

    def __init__(
        self,
        factors: int = 64,
        iterations: int = 20,
        regularization: float = 0.1,
        alpha_confidence: float = 40,
        seed: int = 42,
    ) -> None:
        """Initialise ALSRecommender.

        Args:
            factors: Number of latent factors.
            iterations: Number of ALS iterations.
            regularization: L2 regularization.
            alpha_confidence: Scales ratings into confidence values.
            seed: Random seed.
        """
        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.alpha_confidence = alpha_confidence
        self.seed = seed
        self._model: Any = None
        self.user_index: Dict[int, int] = {}
        self.item_index: Dict[int, int] = {}
        self.item_ids: List[int] = []
        self.user_ids: List[int] = []
        self.seen: Dict[int, Set[int]] = {}
        self._user_factors: Optional[np.ndarray] = None
        self._item_factors: Optional[np.ndarray] = None

    def fit(self, train: pd.DataFrame) -> None:
        """Fit ALS model from implicit feedback.

        Args:
            train: DataFrame with [user_id, item_id, rating].
        """
        import implicit

        matrix, self.user_index, self.item_index, self.user_ids, self.item_ids = (
            _build_user_item_matrix(train)
        )
        # Build confidence matrix operating only on stored non-zero values to
        # avoid the dense-broadcast error in scipy >= 1.11:
        #   c_ui = 1 + alpha * r_ui  for observed (u, i)
        #   zero elements stay zero (implicit library treats them as unobserved)
        confidence = matrix.astype(np.float32).copy()
        confidence.data = 1.0 + self.alpha_confidence * confidence.data

        self._model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            iterations=self.iterations,
            regularization=self.regularization,
            random_state=self.seed,
        )
        # implicit >= 0.7 expects a user-item matrix (rows=users, cols=items);
        # user_factors → (n_users, factors), item_factors → (n_items, factors)
        self._model.fit(confidence)
        self._user_factors = self._model.user_factors  # (n_users, factors)
        self._item_factors = self._model.item_factors  # (n_items, factors)
        self.seen = train.groupby("user_id")["item_id"].apply(set).to_dict()

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict confidence score using ALS factors.

        Args:
            user_id: Target user.
            item_id: Target item.

        Returns:
            Dot product of user and item latent vectors.
        """
        if self._user_factors is None:
            raise RuntimeError("Model not fitted.")
        if user_id not in self.user_index or item_id not in self.item_index:
            return 0.0
        u = self._user_factors[self.user_index[user_id]]
        v = self._item_factors[self.item_index[item_id]]
        return float(np.dot(u, v))

    def recommend(
        self, user_id: int, n: int, exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Return top-N recommendations using ALS.

        Args:
            user_id: Target user.
            n: Number of recommendations.
            exclude_seen: Whether to exclude already-rated items.

        Returns:
            List of (item_id, score) tuples.
        """
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        if user_id not in self.user_index:
            return []
        u_idx = self.user_index[user_id]
        seen_items = self.seen.get(user_id, set()) if exclude_seen else set()

        scores = self._item_factors @ self._user_factors[u_idx]
        result = []
        for i_idx in np.argsort(scores)[::-1]:
            item_id = int(self.item_ids[i_idx])
            if item_id not in seen_items:
                result.append((item_id, float(scores[i_idx])))
            if len(result) == n:
                break
        return result
