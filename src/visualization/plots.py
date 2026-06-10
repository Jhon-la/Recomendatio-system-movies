"""Reusable plotting functions for EDA, model analysis, and the dashboard."""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns


# ── EDA ──────────────────────────────────────────────────────────────────────

def plot_rating_distribution(ratings: pd.DataFrame) -> plt.Figure:
    """Histogram of rating values across the full dataset.

    Args:
        ratings: DataFrame with a 'rating' column.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ratings["rating"], bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], edgecolor="white", color="#4C72B0")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.set_title("Rating Distribution")
    plt.tight_layout()
    return fig


def plot_ratings_per_user(ratings: pd.DataFrame) -> plt.Figure:
    """Log-scale histogram of ratings per user (long-tail visualization).

    Args:
        ratings: DataFrame with 'user_id' column.

    Returns:
        Matplotlib Figure.
    """
    counts = ratings.groupby("user_id").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=50, color="#DD8452", edgecolor="white", log=True)
    ax.set_xlabel("Number of Ratings per User")
    ax.set_ylabel("Number of Users (log scale)")
    ax.set_title("Ratings per User Distribution")
    plt.tight_layout()
    return fig


def plot_ratings_per_item(ratings: pd.DataFrame) -> plt.Figure:
    """Log-scale histogram of ratings per item.

    Args:
        ratings: DataFrame with 'item_id' column.

    Returns:
        Matplotlib Figure.
    """
    counts = ratings.groupby("item_id").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=50, color="#55A868", edgecolor="white", log=True)
    ax.set_xlabel("Number of Ratings per Item")
    ax.set_ylabel("Number of Items (log scale)")
    ax.set_title("Ratings per Item Distribution")
    plt.tight_layout()
    return fig


def plot_long_tail(ratings: pd.DataFrame) -> plt.Figure:
    """Lorenz-style curve showing the fraction of interactions vs items.

    Args:
        ratings: DataFrame with 'item_id' column.

    Returns:
        Matplotlib Figure.
    """
    item_counts = ratings.groupby("item_id").size().sort_values(ascending=False)
    cumulative = item_counts.cumsum() / item_counts.sum()
    item_fraction = np.arange(1, len(cumulative) + 1) / len(cumulative)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(item_fraction * 100, cumulative * 100, color="#C44E52")
    ax.axhline(80, color="gray", linestyle="--", linewidth=0.8, label="80% interactions")
    ax.set_xlabel("% Items (sorted by popularity)")
    ax.set_ylabel("% Cumulative Interactions")
    ax.set_title("Long-Tail Distribution")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_temporal_volume(ratings: pd.DataFrame) -> plt.Figure:
    """Monthly volume of ratings over time.

    Args:
        ratings: DataFrame with 'timestamp' column (Unix seconds).

    Returns:
        Matplotlib Figure.
    """
    df = ratings.copy()
    df["date"] = pd.to_datetime(df["timestamp"], unit="s")
    monthly = df.groupby(df["date"].dt.to_period("M")).size()
    monthly.index = monthly.index.astype(str)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(monthly.index, monthly.values, color="#8172B2", width=0.8)
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Ratings")
    ax.set_title("Monthly Rating Volume Over Time")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    return fig


# ── Model analysis ────────────────────────────────────────────────────────────

def plot_ablation_table(ablation_df: pd.DataFrame) -> go.Figure:
    """Render the ablation study results as a Plotly table.

    Args:
        ablation_df: DataFrame with model names as index and metrics as columns.

    Returns:
        Plotly Figure (table).
    """
    cols = list(ablation_df.columns)
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=["Model"] + cols,
                    fill_color="#4C72B0",
                    font=dict(color="white", size=12),
                    align="left",
                ),
                cells=dict(
                    values=[ablation_df.index.tolist()]
                    + [ablation_df[c].round(4).tolist() for c in cols],
                    fill_color=[["#f0f0f0", "white"] * (len(ablation_df) // 2 + 1)],
                    align="left",
                ),
            )
        ]
    )
    fig.update_layout(title="Ablation Study — All Models")
    return fig


def plot_alpha_sweep(
    alpha_metrics: Dict[float, Dict[str, float]],
    metrics_to_show: Optional[List[str]] = None,
) -> go.Figure:
    """Line chart of each metric as alpha varies from 0 to 1.

    Args:
        alpha_metrics: Mapping of alpha -> metrics dict.
        metrics_to_show: Subset of metrics to plot; defaults to all.

    Returns:
        Plotly Figure.
    """
    alphas = sorted(alpha_metrics.keys())
    if metrics_to_show is None:
        metrics_to_show = list(next(iter(alpha_metrics.values())).keys())

    fig = go.Figure()
    for metric in metrics_to_show:
        values = [alpha_metrics[a].get(metric, 0.0) for a in alphas]
        fig.add_trace(go.Scatter(x=alphas, y=values, mode="lines+markers", name=metric))

    fig.update_layout(
        title="Hybrid Model — Metric vs Alpha",
        xaxis_title="Alpha (CF weight)",
        yaxis_title="Metric Value",
        legend_title="Metric",
    )
    return fig


def plot_similarity_distribution(sim_scores: np.ndarray, title: str = "Similarity Distribution") -> plt.Figure:
    """Histogram of similarity scores.

    Args:
        sim_scores: 1-D array of cosine similarity values.
        title: Plot title.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(sim_scores, bins=50, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_precision_recall_vs_neighbors(
    results: Dict[int, Dict[str, float]]
) -> plt.Figure:
    """Precision and Recall vs number of neighbours for CF models.

    Args:
        results: Mapping of n_neighbors -> {precision, recall, ...}.

    Returns:
        Matplotlib Figure.
    """
    ns = sorted(results.keys())
    precisions = [results[n]["precision"] for n in ns]
    recalls = [results[n]["recall"] for n in ns]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ns, precisions, marker="o", label="Precision@10")
    ax.plot(ns, recalls, marker="s", label="Recall@10")
    ax.set_xlabel("Number of Neighbours")
    ax.set_ylabel("Score")
    ax.set_title("Precision & Recall vs Number of Neighbours")
    ax.legend()
    plt.tight_layout()
    return fig


# ── UMAP embeddings ───────────────────────────────────────────────────────────

def plot_umap_embeddings(
    embedding: np.ndarray,
    labels: np.ndarray,
    title: str = "UMAP Embedding",
    hover_text: Optional[List[str]] = None,
) -> go.Figure:
    """Interactive 2-D UMAP scatter plot coloured by cluster.

    Args:
        embedding: (n, 2) array of 2-D UMAP coordinates.
        labels: 1-D array of cluster labels.
        title: Plot title.
        hover_text: Optional list of hover label strings.

    Returns:
        Plotly Figure.
    """
    df_plot = pd.DataFrame({"x": embedding[:, 0], "y": embedding[:, 1], "cluster": labels.astype(str)})
    if hover_text is not None:
        df_plot["text"] = hover_text

    fig = px.scatter(
        df_plot,
        x="x",
        y="y",
        color="cluster",
        hover_data=["text"] if hover_text is not None else None,
        title=title,
        opacity=0.7,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(legend_title="Cluster")
    return fig
