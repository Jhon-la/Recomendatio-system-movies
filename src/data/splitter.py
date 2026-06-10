"""Temporal train/val/test split for interaction data.

Interactions are sorted by timestamp; the oldest 80% form the training set,
the next 10% the validation set, and the most recent 10% the test set.
Data leakage is verified: no user in test/val can have future interactions
visible in train.
"""

from typing import Tuple

import pandas as pd


def temporal_split(
    ratings: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ratings chronologically into train / val / test sets.

    Args:
        ratings: Full ratings DataFrame with a 'timestamp' column.
        train_ratio: Fraction of interactions (by time) assigned to train.
        val_ratio: Fraction of interactions (by time) assigned to validation.

    Returns:
        Tuple of (train, val, test) DataFrames.
    """
    sorted_df = ratings.sort_values("timestamp").reset_index(drop=True)
    n = len(sorted_df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    # Advance each boundary so that rows sharing the same timestamp are never
    # split across two sets — avoids equal-timestamp leakage at the seam.
    boundary_ts = sorted_df.iloc[train_end - 1]["timestamp"]
    while train_end < val_end and sorted_df.iloc[train_end]["timestamp"] == boundary_ts:
        train_end += 1

    val_boundary_ts = sorted_df.iloc[val_end - 1]["timestamp"]
    while val_end < n and sorted_df.iloc[val_end]["timestamp"] == val_boundary_ts:
        val_end += 1

    train = sorted_df.iloc[:train_end].copy()
    val = sorted_df.iloc[train_end:val_end].copy()
    test = sorted_df.iloc[val_end:].copy()

    return train, val, test


def check_no_leakage(train: pd.DataFrame, eval_set: pd.DataFrame) -> bool:
    """Verify that no interaction in eval_set has a timestamp <= max train timestamp.

    This ensures that the evaluation set is strictly in the future relative to
    every training interaction, preventing data leakage.

    Args:
        train: Training interactions DataFrame.
        eval_set: Validation or test interactions DataFrame.

    Returns:
        True if no leakage is detected.

    Raises:
        AssertionError: If any eval interaction precedes or matches a train timestamp.
    """
    max_train_ts = train["timestamp"].max()
    min_eval_ts = eval_set["timestamp"].min()
    assert min_eval_ts > max_train_ts, (
        f"Data leakage detected: eval min timestamp ({min_eval_ts}) "
        f"<= train max timestamp ({max_train_ts})"
    )
    return True


def get_user_seen_items(train: pd.DataFrame) -> dict:
    """Return a mapping of user_id -> set of item_ids seen in train.

    Args:
        train: Training interactions DataFrame.

    Returns:
        Dictionary mapping user_id to a set of item_ids.
    """
    return train.groupby("user_id")["item_id"].apply(set).to_dict()


def get_relevant_items(
    eval_set: pd.DataFrame, relevance_threshold: float = 4.0
) -> dict:
    """Return a mapping of user_id -> set of relevant item_ids in eval_set.

    Args:
        eval_set: Validation or test interactions DataFrame.
        relevance_threshold: Minimum rating to consider an item relevant.

    Returns:
        Dictionary mapping user_id to a set of relevant item_ids.
    """
    relevant = eval_set[eval_set["rating"] >= relevance_threshold]
    return relevant.groupby("user_id")["item_id"].apply(set).to_dict()
