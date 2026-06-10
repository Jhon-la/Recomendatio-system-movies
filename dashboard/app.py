"""Streamlit interactive dashboard for the MovieLens recommendation system.

Launch with:
    streamlit run dashboard/app.py
"""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so src/ can be imported
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

from src.data.loader import load_all, load_config
from src.features.content_features import load_content_features
from src.visualization.plots import plot_ablation_table, plot_umap_embeddings

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MovieLens Recommender",
    page_icon="🎬",
    layout="wide",
)

# ── Config ──────────────────────────────────────────────────────────────────────
@st.cache_data
def _load_config():
    return load_config(str(ROOT / "config.yaml"))


cfg = _load_config()


# ── Data loaders (cached) ────────────────────────────────────────────────────────
@st.cache_data
def _load_data():
    raw_dir = str(ROOT / cfg["data"]["raw_dir"])
    ratings, movies, users = load_all(raw_dir)
    return ratings, movies, users


@st.cache_resource
def _load_models():
    model_path = ROOT / cfg["artifacts"]["best_model"]
    if not model_path.exists():
        return None
    return joblib.load(str(model_path))


@st.cache_data
def _load_metrics():
    path = ROOT / cfg["artifacts"]["metrics_table"]
    if not path.exists():
        return None
    return pd.read_csv(str(path), index_col=0)


@st.cache_resource
def _load_content():
    feat_path = str(ROOT / cfg["artifacts"]["content_features"])
    ids_path = str(ROOT / cfg["artifacts"]["item_ids"])
    if not Path(feat_path).exists():
        return None, None
    return load_content_features(feat_path, ids_path)


@st.cache_data
def _load_splits():
    train_path = ROOT / cfg["artifacts"]["train_set"]
    if not train_path.exists():
        return None
    return pd.read_parquet(str(train_path))


# ── Load everything ──────────────────────────────────────────────────────────────
ratings, movies, users = _load_data()
best_model = _load_models()
metrics_df = _load_metrics()
feature_matrix, item_ids = _load_content()
train_df = _load_splits()

movie_lookup: dict = movies.set_index("item_id")[["title", "genres", "year"]].to_dict("index")

# ── Sidebar ───────────────────────────────────────────────────────────────────────
st.sidebar.title("🎬 MovieLens RS")
st.sidebar.markdown("---")

all_user_ids = sorted(users["user_id"].tolist())
selected_user = st.sidebar.selectbox("Select User ID", all_user_ids, index=0)

n_recs = st.sidebar.slider(
    "Number of Recommendations (N)",
    min_value=cfg["dashboard"]["n_min"],
    max_value=cfg["dashboard"]["n_max"],
    value=cfg["dashboard"]["n_default"],
    step=1,
)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["User Profile & Recommendations", "Model Comparison", "Metrics Table", "Embeddings"],
)

# ── Helper functions ─────────────────────────────────────────────────────────────

def _user_profile(user_id: int) -> dict:
    user_row = users[users["user_id"] == user_id].iloc[0].to_dict()
    user_ratings = ratings[ratings["user_id"] == user_id]
    n_rated = len(user_ratings)
    avg_rating = round(user_ratings["rating"].mean(), 2) if n_rated > 0 else 0.0

    genre_counts: dict = {}
    for _, row in user_ratings.merge(movies[["item_id", "genres"]], on="item_id").iterrows():
        for g in (row["genres"] if isinstance(row["genres"], list) else []):
            genre_counts[g] = genre_counts.get(g, 0) + 1
    fav_genres = sorted(genre_counts, key=lambda x: -genre_counts[x])[:5]

    if n_rated < 20:
        activity = "Cold"
    elif n_rated < 100:
        activity = "Medium"
    else:
        activity = "Heavy"

    return {
        "gender": user_row.get("gender", "?"),
        "age": user_row.get("age", "?"),
        "occupation": user_row.get("occupation", "?"),
        "n_rated": n_rated,
        "avg_rating": avg_rating,
        "fav_genres": fav_genres,
        "activity": activity,
    }


def _format_recs(recs: list) -> pd.DataFrame:
    rows = []
    for item_id, score in recs:
        info = movie_lookup.get(item_id, {})
        rows.append(
            {
                "item_id": item_id,
                "title": info.get("title", "Unknown"),
                "genres": ", ".join(info.get("genres", [])),
                "year": info.get("year", "?"),
                "score": round(score, 4),
            }
        )
    return pd.DataFrame(rows)


# ── Page: User Profile & Recommendations ─────────────────────────────────────────
if page == "User Profile & Recommendations":
    st.title(f"User {selected_user} — Profile & Recommendations")

    profile = _user_profile(selected_user)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ratings Given", profile["n_rated"])
    col2.metric("Avg Rating", profile["avg_rating"])
    col3.metric("Gender", profile["gender"])
    col4.metric("Activity Level", profile["activity"])

    st.markdown(f"**Favourite Genres:** {', '.join(profile['fav_genres']) if profile['fav_genres'] else 'N/A'}")
    st.markdown("---")

    if best_model is None:
        st.warning(
            "No trained model found at `data/processed/best_model.pkl`. "
            "Run the notebook end-to-end first."
        )
    else:
        st.subheader(f"Top-{n_recs} Recommendations (Best Model)")
        recs = best_model.recommend(selected_user, n=n_recs, exclude_seen=True)
        if recs:
            st.dataframe(_format_recs(recs), use_container_width=True)
        else:
            st.info("No recommendations generated for this user.")


# ── Page: Model Comparison ────────────────────────────────────────────────────────
elif page == "Model Comparison":
    st.title(f"Model Comparison for User {selected_user}")

    named_models_path = ROOT / "data" / "processed" / "named_models.pkl"
    if not named_models_path.exists():
        st.warning(
            "Named models not found at `data/processed/named_models.pkl`. "
            "Run the notebook to generate this artifact."
        )
    else:
        named_models: dict = joblib.load(str(named_models_path))
        model_names = list(named_models.keys())

        selected_models = st.multiselect(
            "Select models to compare (min 2)",
            options=model_names,
            default=model_names[:3] if len(model_names) >= 3 else model_names,
        )

        if len(selected_models) < 1:
            st.info("Select at least one model.")
        else:
            cols = st.columns(len(selected_models))
            for col, model_name in zip(cols, selected_models):
                with col:
                    st.subheader(model_name)
                    model = named_models[model_name]
                    try:
                        recs = model.recommend(selected_user, n=n_recs, exclude_seen=True)
                        st.dataframe(_format_recs(recs)[["title", "genres", "score"]], use_container_width=True)
                    except Exception as e:
                        st.error(f"Error: {e}")


# ── Page: Metrics Table ───────────────────────────────────────────────────────────
elif page == "Metrics Table":
    st.title("Ablation Study — Offline Metrics")

    if metrics_df is None:
        st.warning(
            "Metrics table not found at `data/processed/ablation_metrics.csv`. "
            "Run Phase 4 of the notebook first."
        )
    else:
        st.markdown("All metrics evaluated on the **test set** at cut-off K=10.")
        fig = plot_ablation_table(metrics_df)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Threshold Compliance")
        thresholds = cfg["evaluation"]["thresholds"]
        metric_map = {
            "precision": "precision",
            "recall": "recall",
            "ndcg": "ndcg",
            "coverage": "coverage",
            "mrr": "mrr",
        }
        if best_model is not None:
            model_name = getattr(best_model, "__class__", type(best_model)).__name__
            for col_name, thr_key in metric_map.items():
                col_matches = [c for c in metrics_df.columns if thr_key in c.lower()]
                if col_matches and model_name in metrics_df.index:
                    val = metrics_df.loc[model_name, col_matches[0]]
                    threshold = thresholds.get(thr_key, 0)
                    status = "✅" if val >= threshold else "❌"
                    st.write(f"{status} **{col_matches[0]}**: {val:.4f} (threshold: {threshold})")


# ── Page: Embeddings ──────────────────────────────────────────────────────────────
elif page == "Embeddings":
    st.title("Item Embedding Space (UMAP)")

    if feature_matrix is None:
        st.warning(
            "Content feature matrix not found. Run the notebook to generate features."
        )
    else:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import normalize

        n_clusters = cfg["dashboard"]["umap_n_neighbors"]
        st.markdown(
            f"Projecting **{feature_matrix.shape[0]}** items into 2-D with UMAP "
            f"and clustering into **{cfg['dashboard']['n_clusters']}** groups."
        )

        @st.cache_data
        def _compute_umap(n_items: int):
            try:
                import umap
            except ImportError:
                return None, None

            dense = feature_matrix[:n_items].toarray()
            reducer = umap.UMAP(
                n_neighbors=cfg["dashboard"]["umap_n_neighbors"],
                min_dist=cfg["dashboard"]["umap_min_dist"],
                n_components=2,
                random_state=cfg["seed"],
            )
            embedding = reducer.fit_transform(dense)
            km = KMeans(n_clusters=cfg["dashboard"]["n_clusters"], random_state=cfg["seed"], n_init=10)
            labels = km.fit_predict(embedding)
            return embedding, labels

        max_items = st.slider("Items to visualize", min_value=100, max_value=min(2000, feature_matrix.shape[0]), value=500, step=100)
        with st.spinner("Computing UMAP projection..."):
            embedding, labels = _compute_umap(max_items)

        if embedding is None:
            st.error("UMAP not available. Install umap-learn.")
        else:
            hover = [
                movie_lookup.get(int(item_ids[i]), {}).get("title", str(item_ids[i]))
                for i in range(max_items)
            ]
            fig = plot_umap_embeddings(embedding, labels, title=f"UMAP of Top-{max_items} Items", hover_text=hover)
            st.plotly_chart(fig, use_container_width=True)
