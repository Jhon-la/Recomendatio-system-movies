"""Evaluation pipeline for recommender models.

Runs a model against a held-out set and returns a metrics dictionary.
Also provides the ablation study runner and threshold assertion.
"""

from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.base import BaseRecommender
from src.data.splitter import get_relevant_items, get_user_seen_items
from src.evaluation.metrics import compute_user_metrics, coverage


def evaluate(
    model: BaseRecommender,
    train: pd.DataFrame,
    eval_set: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    feature_matrix: Optional[sp.csr_matrix] = None,
    item_index: Optional[Dict[int, int]] = None,
    total_items: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate a recommender model on an evaluation set.

    Args:
        model: A fitted BaseRecommender instance.
        train: Training interactions used to identify seen items.
        eval_set: Validation or test interactions.
        k: Cut-off rank for all metrics.
        relevance_threshold: Minimum rating to consider an item relevant.
        feature_matrix: Optional content matrix for diversity.
        item_index: Optional item_id -> row index mapping.
        total_items: Total number of unique items in the catalogue.

    Returns:
        Dictionary with averaged metrics: precision, recall, ndcg, mrr,
        coverage, and optionally diversity.
    """
    relevant_map = get_relevant_items(eval_set, relevance_threshold)
    seen_map = get_user_seen_items(train)

    # Only evaluate users present in train — CF models have no factors for cold users
    train_users = set(seen_map.keys())
    eval_users = [u for u in relevant_map if relevant_map[u] and u in train_users]

    all_metrics: List[Dict[str, float]] = []
    all_recommendations: Dict[int, List[int]] = {}

    for user_id in eval_users:
        recs = model.recommend(user_id, n=k, exclude_seen=True)
        rec_items = [item for item, _ in recs]
        all_recommendations[user_id] = rec_items

        user_metrics = compute_user_metrics(
            recommended=rec_items,
            relevant=relevant_map[user_id],
            k=k,
            feature_matrix=feature_matrix,
            item_index=item_index,
        )
        all_metrics.append(user_metrics)

    if not all_metrics:
        return {}

    aggregated: Dict[str, float] = {}
    keys = list(all_metrics[0].keys())
    for key in keys:
        aggregated[key] = float(np.mean([m[key] for m in all_metrics]))

    if total_items is None:
        total_items = eval_set["item_id"].nunique()
    aggregated["coverage"] = coverage(all_recommendations, total_items)

    return aggregated


def assert_thresholds(metrics: Dict[str, float], thresholds: Dict[str, float]) -> None:
    """Assert that all metric values meet or exceed their defined thresholds.

    Args:
        metrics: Dictionary of metric name -> value.
        thresholds: Dictionary of metric name -> minimum acceptable value.

    Raises:
        AssertionError: If any metric falls below its threshold.
    """
    for metric, threshold in thresholds.items():
        value = metrics.get(metric, 0.0)
        assert value >= threshold, (
            f"VALIDATION FAILED: {metric}={value:.4f} < threshold={threshold}"
        )
    print("All thresholds passed.")


def run_ablation(
    models: Dict[str, BaseRecommender],
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    feature_matrix: Optional[sp.csr_matrix] = None,
    item_index: Optional[Dict[int, int]] = None,
    total_items: Optional[int] = None,
) -> pd.DataFrame:
    """Run evaluation for all models and return a comparison table.

    Args:
        models: Dictionary of model_name -> fitted BaseRecommender.
        train: Training interactions.
        test: Test interactions.
        k: Cut-off rank.
        relevance_threshold: Minimum rating to consider relevant.
        feature_matrix: Optional content matrix for diversity.
        item_index: Optional item_id -> row index mapping.
        total_items: Total items in the catalogue.

    Returns:
        DataFrame with one row per model and columns for each metric.
    """
    rows = []
    for name, model in models.items():
        print(f"  Evaluating {name}...")
        metrics = evaluate(
            model=model,
            train=train,
            eval_set=test,
            k=k,
            relevance_threshold=relevance_threshold,
            feature_matrix=feature_matrix,
            item_index=item_index,
            total_items=total_items,
        )
        metrics["model"] = name
        rows.append(metrics)

    df = pd.DataFrame(rows).set_index("model")
    return df
