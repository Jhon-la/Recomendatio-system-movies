"""Content-based feature engineering for MovieLens items.

Builds a TF-IDF + one-hot feature matrix over genre, decade, and title tokens,
normalizes it with L2, and serializes/deserializes it to disk so it is only
computed once.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelBinarizer, normalize


def _genres_to_string(genres: List[str]) -> str:
    """Convert a list of genre strings to a single space-separated string."""
    return " ".join(g.replace("-", "_").replace("'", "").lower() for g in genres)


def _extract_title_tokens(title: str) -> str:
    """Strip the year from a movie title and return lower-case tokens."""
    clean = re.sub(r"\(\d{4}\)$", "", title).strip()
    tokens = re.sub(r"[^a-z0-9 ]", " ", clean.lower())
    return " ".join(tokens.split())


def build_content_matrix(
    movies: pd.DataFrame,
    min_df: int = 1,
    max_features: int = 5000,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Build an L2-normalized content feature matrix for all movies.

    Features:
    - TF-IDF over genres (pipe-separated) concatenated with title tokens.
    - One-hot encoding of release decade.

    Args:
        movies: Movies DataFrame with columns [item_id, title, genres, decade].
        min_df: Minimum document frequency for TF-IDF.
        max_features: Maximum TF-IDF vocabulary size.

    Returns:
        Tuple of:
            - feature_matrix: (n_items, n_features) L2-normalized sparse CSR matrix.
            - item_ids: 1-D numpy array of item_ids matching the row order.
    """
    movies = movies.copy().sort_values("item_id").reset_index(drop=True)
    item_ids: np.ndarray = movies["item_id"].values

    # Text corpus: genre tokens + title tokens
    corpus: List[str] = []
    for _, row in movies.iterrows():
        genres_str = _genres_to_string(row["genres"] if isinstance(row["genres"], list) else [])
        title_str = _extract_title_tokens(str(row["title"]))
        corpus.append(f"{genres_str} {title_str}")

    tfidf = TfidfVectorizer(min_df=min_df, max_features=max_features, sublinear_tf=True)
    tfidf_matrix: sp.csr_matrix = tfidf.fit_transform(corpus)

    # One-hot decade
    decade_values = movies["decade"].fillna(0).astype(int).values
    lb = LabelBinarizer(sparse_output=True)
    decade_matrix: sp.csr_matrix = lb.fit_transform(decade_values)

    feature_matrix: sp.csr_matrix = sp.hstack([tfidf_matrix, decade_matrix], format="csr")
    feature_matrix = normalize(feature_matrix, norm="l2")

    return feature_matrix, item_ids


def save_content_features(
    feature_matrix: sp.csr_matrix,
    item_ids: np.ndarray,
    features_path: str,
    ids_path: str,
) -> None:
    """Serialize the content feature matrix and item ID array to disk.

    Args:
        feature_matrix: Sparse content feature matrix.
        item_ids: Array of item IDs corresponding to matrix rows.
        features_path: File path for the .npz sparse matrix.
        ids_path: File path for the .npy item IDs array.
    """
    Path(features_path).parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(features_path, feature_matrix)
    np.save(ids_path, item_ids)


def load_content_features(
    features_path: str,
    ids_path: str,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Load the content feature matrix and item ID array from disk.

    Args:
        features_path: File path for the .npz sparse matrix.
        ids_path: File path for the .npy item IDs array.

    Returns:
        Tuple of (feature_matrix, item_ids).
    """
    feature_matrix: sp.csr_matrix = sp.load_npz(features_path)
    item_ids: np.ndarray = np.load(ids_path)
    return feature_matrix, item_ids


def build_user_profiles(
    train: pd.DataFrame,
    feature_matrix: sp.csr_matrix,
    item_ids: np.ndarray,
) -> Dict[int, np.ndarray]:
    """Build a dense user profile vector as a rating-weighted mean of item vectors.

    Args:
        train: Training interactions with columns [user_id, item_id, rating].
        feature_matrix: (n_items, n_features) L2-normalized content matrix.
        item_ids: Array of item IDs matching the rows of feature_matrix.

    Returns:
        Dictionary mapping user_id to a dense (n_features,) profile vector.
    """
    item_index: Dict[int, int] = {int(iid): idx for idx, iid in enumerate(item_ids)}
    profiles: Dict[int, np.ndarray] = {}

    for user_id, group in train.groupby("user_id"):
        vectors: List[np.ndarray] = []
        weights: List[float] = []
        for _, row in group.iterrows():
            idx = item_index.get(int(row["item_id"]))
            if idx is not None:
                vec = feature_matrix[idx].toarray().flatten()
                vectors.append(vec)
                weights.append(float(row["rating"]))
        if vectors:
            w = np.array(weights)
            v = np.vstack(vectors)
            profile = np.average(v, axis=0, weights=w)
            norm = np.linalg.norm(profile)
            profiles[int(user_id)] = profile / norm if norm > 0 else profile
    return profiles
