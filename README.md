# MovieLens 1M — Recommendation System

End-to-end recommender system built on the [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dataset.
Covers EDA, collaborative filtering, content-based filtering, a hybrid model, and an interactive Streamlit dashboard.

---

## Project Structure

```
.
├── config.yaml                    # All hyperparameters and paths (no magic numbers in code)
├── requirements.txt               # Pinned dependencies
├── Makefile                       # make install | data | train | test | dashboard
├── ml-1m/                         # Raw MovieLens 1M files (ratings.dat, movies.dat, users.dat)
├── data/
│   └── processed/                 # Serialized artifacts (splits, features, models, metrics)
├── src/
│   ├── base.py                    # BaseRecommender abstract class
│   ├── data/
│   │   ├── loader.py              # Load ratings / movies / users
│   │   └── splitter.py            # Temporal train/val/test split + leakage check
│   ├── features/
│   │   └── content_features.py    # TF-IDF + one-hot content matrix; user profile builder
│   ├── models/
│   │   ├── popularity.py          # PopularityRecommender (Bayesian avg) + segmented variant
│   │   ├── collaborative.py       # UserCF, ItemCF, SVDRecommender, ALSRecommender
│   │   ├── content_based.py       # ContentBasedRecommender (cosine similarity on TF-IDF)
│   │   └── hybrid.py              # HybridRecommender (weighted blend) + alpha grid-search
│   ├── evaluation/
│   │   ├── metrics.py             # Precision@K, Recall@K, NDCG@K, MRR@K, Coverage, Diversity@K
│   │   └── evaluator.py           # evaluate(), run_ablation(), assert_thresholds()
│   └── visualization/
│       └── plots.py               # Matplotlib + Plotly plotting helpers
├── tests/
│   ├── test_splitter.py           # Temporal split and leakage tests
│   ├── test_metrics.py            # Unit tests for all ranking metrics
│   └── test_models.py             # Interface tests for recommender models
├── dashboard/
│   └── app.py                     # Streamlit dashboard
└── notebooks/
    └── recommendation_system.ipynb  # End-to-end notebook (imports only from src/)
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Reproducing Each Phase

### 0. Verify raw data
```bash
make data
```

### 1–4. Train all models (runs the full notebook)
```bash
make train
```
Or run the notebook interactively: **Restart & Run All** in Jupyter.

### 5. Launch the dashboard
```bash
make dashboard
# or
streamlit run dashboard/app.py
```

### Run all tests
```bash
make test
# or
pytest tests/ -v
```

---

## Phases Summary

| Phase | Description |
|-------|-------------|
| **1 — EDA & Baseline** | Sparsity, long-tail, cold-start, temporal volume. Bayesian-average popularity baseline (global + by gender). |
| **2 — Collaborative Filtering** | Temporal split. UserCF, ItemCF, SVD, ALS with hyperparameter search on val set. |
| **3 — Content-Based** | TF-IDF + one-hot features. User profiles via rating-weighted item vectors. Coverage & diversity analysis. |
| **4 — Hybrid** | Weighted blend of best CF + CB. Alpha grid-search. Ablation study across 7+ models. |
| **5 — Dashboard** | Streamlit app with user selector, model comparison, metrics table, UMAP embeddings. |

---

## Ablation Study Results

> Generated after running `make train`. Table below is populated automatically from `data/processed/ablation_metrics.csv`.

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage | MRR@10 | Diversity@10 |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| Popularity | — | — | — | — | — | — |
| SegmentedPopularity | — | — | — | — | — | — |
| UserCF | — | — | — | — | — | — |
| ItemCF | — | — | — | — | — | — |
| SVD | — | — | — | — | — | — |
| ALS | — | — | — | — | — | — |
| ContentBased | — | — | — | — | — | — |
| **Hybrid** | — | — | — | — | — | — |

*Run the notebook to populate this table.*

---

## Minimum Thresholds (test set, K=10)

| Metric | Threshold |
|--------|-----------|
| Precision@10 | ≥ 0.05 |
| Recall@10 | ≥ 0.05 |
| NDCG@10 | ≥ 0.08 |
| Coverage | ≥ 0.15 |
| MRR@10 | ≥ 0.06 |

---

## Engineering Constraints

- **No data leakage** — split is strictly temporal; verified by `test_splitter.py`.
- **SEED = 42** everywhere (numpy, sklearn, surprise, implicit).
- **Zero magic numbers** — all constants live in `config.yaml`.
- **No logic in notebook cells** — all code lives in `src/`.
- **Type hints + docstrings** on every function in `src/`.
- **BaseRecommender** — all models inherit from the abstract base class.

---

## Dataset Citation

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19. DOI: 10.1145/2827872
