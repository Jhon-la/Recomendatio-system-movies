"""Abstract base class for all recommender models."""

from abc import ABC, abstractmethod
from typing import List, Tuple

import pandas as pd


class BaseRecommender(ABC):
    """Abstract base class that every recommender must inherit from.

    All subclasses must implement fit(), predict(), and recommend().
    """

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Train the model on the training interactions.

        Args:
            train: DataFrame with columns [user_id, item_id, rating, timestamp].
        """

    @abstractmethod
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the rating a user would give to an item.

        Args:
            user_id: Target user identifier.
            item_id: Target item identifier.

        Returns:
            Predicted rating as a float.
        """

    @abstractmethod
    def recommend(self, user_id: int, n: int, exclude_seen: bool = True) -> List[Tuple[int, float]]:
        """Return the top-N item recommendations for a user.

        Args:
            user_id: Target user identifier.
            n: Number of recommendations to return.
            exclude_seen: Whether to exclude items the user has already rated.

        Returns:
            List of (item_id, score) tuples sorted by score descending.
        """
