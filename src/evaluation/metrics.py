"""Ranking metrics for recommender system evaluation.

All metric functions accept a list of recommended item IDs and a set of
relevant item IDs, both referring to the same user. Metrics are defined
at cut-off K.
"""

import math
from typing import Dict, List, Optional, Set

import numpy as np
import scipy.sparse as sp


def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of top-K recommendations that are relevant.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of item IDs the user found relevant (rating >= threshold).
        k: Cut-off rank.

    Returns:
        Precision@K in [0, 1].
    """
    if not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of relevant items that appear in the top-K recommendations.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of item IDs the user found relevant.
        k: Cut-off rank.

    Returns:
        Recall@K in [0, 1].
    """
    if not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cut-off K.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of item IDs the user found relevant.
        k: Cut-off rank.

    Returns:
        NDCG@K in [0, 1].
    """
    if not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(top_k)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Mean Reciprocal Rank at cut-off K.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of item IDs the user found relevant.
        k: Cut-off rank.

    Returns:
        Reciprocal rank of the first relevant item, or 0 if none found.
    """
    if not recommended or not relevant:
        return 0.0
    for rank, item in enumerate(recommended[:k]):
        if item in relevant:
            return 1.0 / (rank + 1)
    return 0.0


def coverage(
    all_recommendations: Dict[int, List[int]], total_items: int
) -> float:
    """Fraction of the item catalogue covered by the recommendation lists.

    Args:
        all_recommendations: Mapping of user_id -> list of recommended item IDs.
        total_items: Total number of unique items in the catalogue.

    Returns:
        Coverage in [0, 1].
    """
    if total_items == 0:
        return 0.0
    recommended_items: Set[int] = set()
    for items in all_recommendations.values():
        recommended_items.update(items)
    return len(recommended_items) / total_items


def diversity_at_k(
    recommended: List[int],
    feature_matrix: sp.csr_matrix,
    item_index: Dict[int, int],
    k: int,
) -> float:
    """Average intra-list distance (1 - cosine similarity) among top-K items.

    Args:
        recommended: Ordered list of recommended item IDs.
        feature_matrix: (n_items, n_features) L2-normalized content matrix.
        item_index: Mapping of item_id to row index in feature_matrix.
        k: Cut-off rank.

    Returns:
        Diversity@K in [0, 1].
    """
    top_k = [item for item in recommended[:k] if item in item_index]
    if len(top_k) < 2:
        return 0.0

    indices = [item_index[item] for item in top_k]
    vectors = np.vstack([feature_matrix[idx].toarray().flatten() for idx in indices])

    n = len(vectors)
    total_dist = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(np.dot(vectors[i], vectors[j]))
            total_dist += 1.0 - sim
            pairs += 1
    return total_dist / pairs if pairs > 0 else 0.0


def compute_user_metrics(
    recommended: List[int],
    relevant: Set[int],
    k: int,
    feature_matrix: Optional[sp.csr_matrix] = None,
    item_index: Optional[Dict[int, int]] = None,
) -> Dict[str, float]:
    """Compute all metrics for a single user.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of relevant item IDs for this user.
        k: Cut-off rank.
        feature_matrix: Optional content matrix for diversity computation.
        item_index: Optional item_id -> row index mapping.

    Returns:
        Dictionary with keys: precision, recall, ndcg, mrr, diversity.
    """
    result = {
        "precision": precision_at_k(recommended, relevant, k),
        "recall": recall_at_k(recommended, relevant, k),
        "ndcg": ndcg_at_k(recommended, relevant, k),
        "mrr": mrr_at_k(recommended, relevant, k),
    }
    if feature_matrix is not None and item_index is not None:
        result["diversity"] = diversity_at_k(recommended, feature_matrix, item_index, k)
    return result
