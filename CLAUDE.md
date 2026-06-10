# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
make install       # pip install -r requirements.txt
make data          # Verify raw data (expects ml-1m/ folder)
make train         # Execute full pipeline notebook (~5-10 min)
make test          # pytest tests/ -v --tb=short
make dashboard     # streamlit run dashboard/app.py (requires trained artifacts)
```

Single test file:
```bash
pytest tests/test_metrics.py -v --tb=short
```

## Architecture

End-to-end MovieLens 1M recommender system. All logic lives in `src/`; the notebook (`notebooks/recommendation_system.ipynb`) only imports and orchestrates — no inline logic.

### Data flow

```
ml-1m/*.dat  →  src/data/loader.py  →  src/data/splitter.py  →  train/val/test.parquet
                                                               ↓
                                      src/features/content_features.py
                                         (TF-IDF + one-hot → CSR matrix)
                                                               ↓
                                      src/models/*.py  →  fit(train), recommend()
                                                               ↓
                                      src/evaluation/evaluator.py
                                         (6 metrics, ablation table)
                                                               ↓
                                      dashboard/app.py  (Streamlit)
```

### Model hierarchy

All 7 models inherit from `src/base.py:BaseRecommender` and must implement `fit(train)`, `predict(user_id, item_id)`, `recommend(user_id, n, exclude_seen)`.

| Model | File | Notes |
|---|---|---|
| PopularityRecommender | models/popularity.py | Bayesian average; same top-N for all users |
| SegmentedPopularityRecommender | models/popularity.py | Per-gender Bayesian avg |
| UserBasedCF / ItemBasedCF | models/collaborative.py | Cosine k-NN on sparse matrix |
| ALSRecommender | models/collaborative.py | `implicit` library, confidence-weighted |
| ContentBasedRecommender | models/content_based.py | TF-IDF genres+title + decade one-hot |
| HybridRecommender | models/hybrid.py | `alpha·CF + (1-alpha)·CB`; alpha grid-searched on val set |

### Configuration

**All hyperparameters are in `config.yaml`** — no magic numbers in code. Key sections: `split`, `evaluation` (thresholds at K=10), `collaborative`, `als`, `hybrid`, `content`, `artifacts` (output paths).

### Evaluation

- **Split:** 80/10/10 temporal (no leakage validated by `check_no_leakage`)
- **Metrics:** precision, recall, NDCG, MRR, coverage, diversity — all at K=10
- **Threshold gate:** `evaluator.assert_thresholds()` enforces minimums defined in `config.yaml`
- Hyperparameter tuning is done on **val**; final numbers are reported on **test**

### Artifacts (data/processed/)

Trained artifacts required by the dashboard:
- `best_model.pkl` — joblib-serialized HybridRecommender
- `named_models.pkl` — dict of all 7 models
- `ablation_metrics.csv` — 7×6 metric matrix
- `content_features.npz` + `item_ids.npy` — sparse feature matrix and item index

## Key constraints

- **SEED=42** everywhere (numpy, sklearn, surprise, implicit) for reproducibility.
- **No leakage:** eval timestamps must be strictly greater than train max timestamp.
- **Sparse matrices throughout:** `scipy.sparse.csr_matrix`, not dense arrays.
- Cold-start users (not in train) are silently skipped during evaluation.
