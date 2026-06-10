"""Data loading utilities for the MovieLens 1M dataset."""

import os
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import yaml


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary with configuration values.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_ratings(raw_dir: str) -> pd.DataFrame:
    """Load ratings.dat into a DataFrame.

    Args:
        raw_dir: Directory containing the MovieLens 1M files.

    Returns:
        DataFrame with columns [user_id, item_id, rating, timestamp].
    """
    path = Path(raw_dir) / "ratings.dat"
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": int, "item_id": int, "rating": float, "timestamp": int},
    )
    return df


def load_movies(raw_dir: str) -> pd.DataFrame:
    """Load movies.dat into a DataFrame.

    Args:
        raw_dir: Directory containing the MovieLens 1M files.

    Returns:
        DataFrame with columns [item_id, title, genres].
    """
    path = Path(raw_dir) / "movies.dat"
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["item_id", "title", "genres"],
        dtype={"item_id": int, "title": str, "genres": str},
        encoding="latin-1",
    )
    df["genres"] = df["genres"].str.split("|")
    df["year"] = df["title"].str.extract(r"\((\d{4})\)$").astype(float)
    df["decade"] = (df["year"] // 10 * 10).astype("Int64")
    return df


def load_users(raw_dir: str) -> pd.DataFrame:
    """Load users.dat into a DataFrame.

    Args:
        raw_dir: Directory containing the MovieLens 1M files.

    Returns:
        DataFrame with columns [user_id, gender, age, occupation, zip_code].
    """
    path = Path(raw_dir) / "users.dat"
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        dtype={"user_id": int, "gender": str, "age": int, "occupation": int, "zip_code": str},
    )
    return df


def load_all(raw_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all three MovieLens 1M files.

    Args:
        raw_dir: Directory containing the MovieLens 1M files.

    Returns:
        Tuple of (ratings, movies, users) DataFrames.
    """
    ratings = load_ratings(raw_dir)
    movies = load_movies(raw_dir)
    users = load_users(raw_dir)
    return ratings, movies, users
