import csv
import json
import os
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_JSON = os.path.join(SCRIPT_DIR, "train", "train.json")
TRAIN_EMB = os.path.join(SCRIPT_DIR, "train", "embeddings.npz")
TEST_CSV = os.path.join(SCRIPT_DIR, "test", "videos.csv")
TEST_EMB = os.path.join(SCRIPT_DIR, "test", "embeddings.npz")
OUT_CSV = os.path.join(SCRIPT_DIR, "predictions.csv")

LAGS = (1, 2, 3, 5, 10, 20, 30)
N_PCA = 64
N_SM_PCA = 16
RATIO = 3
S2_LAGS = (-15, -10, -5, -2, -1, 0, 1, 2, 5, 10, 15)

THRESHOLD = 0.54
SMOOTH_WIDTH = 5
MIN_SECONDS = 4

S1_LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=5.0,
    reg_alpha=1.0,
    n_jobs=-1,
    verbose=-1,
)

S1_CAT_PARAMS = dict(
    iterations=450,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=10.0,
    verbose=0,
)

S2_LGB_PARAMS = dict(
    n_estimators=150,
    learning_rate=0.04,
    max_depth=3,
    num_leaves=7,
    min_child_samples=200,
    reg_lambda=10.0,
    reg_alpha=1.0,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    scale_pos_weight=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


def change_lags(x, lags=LAGS):
    n = len(x)
    cols = []
    for lag in lags:
        ba = np.ones((n, 2), dtype=np.float32)
        if lag < n:
            same = (x[:-lag] * x[lag:]).sum(axis=1)
            ba[lag:, 0] = same
            ba[:-lag, 1] = same
        cols.append(ba)
    return np.hstack(cols)


def fit_pca_numpy(X, n_components=N_PCA):
    mu = X.mean(axis=0, dtype=np.float64)
    Xc = X.astype(np.float64) - mu
    cov = (Xc.T @ Xc) / max(1, len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    top = np.argsort(vals)[::-1][:n_components]
    W = vecs[:, top].astype(np.float32)
    return mu.astype(np.float32), W


def build_s1_features(x, mu, W):
    lags = change_lags(x, LAGS)
    pca = ((x - mu) @ W).astype(np.float32)
    sm16 = uniform_filter1d(pca[:, :N_SM_PCA], 5, axis=0, mode="nearest").astype(np.float32)
    return np.hstack([lags, pca, sm16]).astype(np.float32)


def build_s2_features(p):
    """17 probability-curve features: 11 lags + 6 rolling mean/max/min (5s, 15s)."""
    n = len(p)
    idx = np.arange(n)
    cols = [p[np.clip(idx + lag, 0, n - 1)] for lag in S2_LAGS]
    for w in (5, 15):
        cols.append(uniform_filter1d(p, w, mode="nearest"))
        cols.append(maximum_filter1d(p, w, mode="nearest"))
        cols.append(minimum_filter1d(p, w, mode="nearest"))
    return np.column_stack(cols).astype(np.float32)


def shrink(X, y, ratio=RATIO, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg_all = np.flatnonzero(y == 0)
    n_keep = min(len(neg_all), int(ratio * len(pos)))
    neg = rng.choice(neg_all, n_keep, replace=False)
    keep = np.concatenate([pos, neg])
    return X[keep], y[keep]


def stretches(chance, threshold=THRESHOLD, width=SMOOTH_WIDTH, min_seconds=MIN_SECONDS):
    if len(chance) == 0:
        return []
    c = uniform_filter1d(chance, width, mode="nearest") if width > 1 else chance
    found, start = [], None
    for k, val in enumerate(list(c) + [0.0]):
        if val > threshold and start is None:
            start = k
        elif val <= threshold and start is not None:
            if k - start >= min_seconds:
                found.append((start, k))
            start = None
    return found


def main():
    t0 = time.time()
    emb_tr = np.load(TRAIN_EMB)
    with open(TRAIN_JSON, encoding="utf-8") as f:
        raw_train = json.load(f)

    raw_xs, ys, groups = [], [], []
    for v in raw_train:
        vid = v["id"]
        if vid not in emb_tr:
            continue
        x = emb_tr[vid].astype(np.float32)
        if len(x) == 0:
            continue
        y = np.zeros(len(x), dtype=np.int8)
        for s, e in v.get("segments", []):
            s_i, e_i = max(0, int(s)), min(len(x), int(np.ceil(e)))
            if e_i > s_i:
                y[s_i:e_i] = 1
        raw_xs.append(x)
        ys.append(y)
        groups.append(v["person"])
    groups = np.array(groups)
    print(f"Loaded {len(raw_xs)} train videos in {time.time() - t0:.1f}s")

    # Stage 1: 5-fold GroupKFold (PCA64 + sm5_pca16 -> 60% LGB + 40% CatBoost)
    folds = []
    oof_lgb = [None] * len(raw_xs)
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(np.arange(len(raw_xs)), groups=groups)):
        X_raw_tr = np.concatenate([raw_xs[i] for i in tr])
        mu, W = fit_pca_numpy(X_raw_tr, N_PCA)

        X_all = np.concatenate([build_s1_features(raw_xs[i], mu, W) for i in tr])
        y_all = np.concatenate([ys[i] for i in tr])
        X_tr, y_tr = shrink(X_all, y_all, ratio=RATIO, seed=fold)

        m_lgb = LGBMClassifier(random_state=fold, **S1_LGB_PARAMS).fit(X_tr, y_tr)
        m_cat = CatBoostClassifier(random_seed=fold, **S1_CAT_PARAMS).fit(X_tr, y_tr)
        folds.append((mu, W, m_lgb, m_cat))

        for i in va:
            f_va = build_s1_features(raw_xs[i], mu, W)
            oof_lgb[i] = m_lgb.predict_proba(f_va)[:, 1].astype(np.float32)

    print(f"Trained 5-fold Stage-1 (LGB + CatBoost) in {time.time() - t0:.1f}s")

    # Stage 2: Fit temporal refiner once on 5-fold OOF Stage-1 LGB probabilities
    X_s2 = np.concatenate([build_s2_features(p) for p in oof_lgb])
    y_s2 = np.concatenate(ys)
    m_s2 = LGBMClassifier(**S2_LGB_PARAMS).fit(X_s2, y_s2)
    print(f"Trained Stage-2 temporal refiner in {time.time() - t0:.1f}s")

    # Predict on test set
    test_df = pd.read_csv(TEST_CSV)
    id_col = "id" if "id" in test_df.columns else test_df.columns[0]
    emb_te = np.load(TEST_EMB)

    rows = []
    n_flagged_vids = 0
    for vid in test_df[id_col].astype(str):
        if vid not in emb_te:
            continue
        x = emb_te[vid].astype(np.float32)
        if len(x) == 0:
            continue

        p_lgb = np.zeros(len(x), dtype=np.float32)
        p_cat = np.zeros(len(x), dtype=np.float32)
        for mu, W, m_lgb, m_cat in folds:
            feats = build_s1_features(x, mu, W)
            p_lgb += m_lgb.predict_proba(feats)[:, 1].astype(np.float32) / len(folds)
            p_cat += m_cat.predict_proba(feats)[:, 1].astype(np.float32) / len(folds)

        p_s1 = 0.60 * p_lgb + 0.40 * p_cat
        p_s2 = m_s2.predict_proba(build_s2_features(p_lgb))[:, 1].astype(np.float32)
        probs = 0.50 * p_s1 + 0.50 * p_s2

        segs = stretches(probs)
        if segs:
            n_flagged_vids += 1
        for s, e in segs:
            rows.append((vid, int(s), int(e)))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "start", "end"])
        w.writerows(rows)

    print(
        f"Saved {len(rows)} segment rows across {n_flagged_vids}/{len(test_df)} videos "
        f"to {OUT_CSV} in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()