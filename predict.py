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
N_CPCA = 16
CPCA_ALPHA = 0.8
RATIO = 3
S2_LAGS = (-15, -10, -5, -2, -1, 0, 1, 2, 5, 10, 15)

VITERBI_THR = 0.36
VITERBI_PEN = 1.0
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
    scale_pos_weight=1.0,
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

def ssm_core(x):
    n = len(x)
    if n <= 1:
        return np.zeros((n, 10), dtype=np.float32)
    S = x @ x.T
    d80 = (S > 0.80).mean(axis=1)
    d85 = (S > 0.85).mean(axis=1)
    d90 = (S > 0.90).mean(axis=1)
    d95 = (S > 0.95).mean(axis=1)
    mean_s = S.mean(axis=1)
    std_s = S.std(axis=1)

    idx = np.arange(n)
    dist_mat = np.abs(idx[:, None] - idx[None, :])
    S_far10 = np.where(dist_mat > 10, S, -2.0)
    far_max10 = np.where(S_far10.max(axis=1) > -1.5, S_far10.max(axis=1), mean_s)
    S_far30 = np.where(dist_mat > 30, S, -2.0)
    far_max30 = np.where(S_far30.max(axis=1) > -1.5, S_far30.max(axis=1), far_max10)

    medoid_idx = int(np.argmax(mean_s))
    sim_medoid = S[:, medoid_idx]
    loc_mask = dist_mat <= 2
    loc_sim = (S * loc_mask).sum(axis=1) / np.maximum(1, loc_mask.sum(axis=1))
    contrast = loc_sim - mean_s
    return np.column_stack(
        [d80, d85, d90, d95, mean_s, std_s, far_max10, far_max30, sim_medoid, contrast]
    ).astype(np.float32)

def fit_pca_numpy(X, n_components=N_PCA):
    mu = X.mean(axis=0, dtype=np.float64)
    Xc = X.astype(np.float64) - mu
    cov = (Xc.T @ Xc) / max(1, len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    top = np.argsort(vals)[::-1][:n_components]
    W = vecs[:, top].astype(np.float32)
    return mu.astype(np.float32), W

def fit_cpca_numpy(X_pos, X_neg, n_components=N_CPCA, alpha=CPCA_ALPHA):
    mu_p = X_pos.mean(axis=0, dtype=np.float64)
    mu_n = X_neg.mean(axis=0, dtype=np.float64)
    Xp = X_pos.astype(np.float64) - mu_p
    Xn = X_neg.astype(np.float64) - mu_n
    cov_p = (Xp.T @ Xp) / max(1, len(Xp) - 1)
    cov_n = (Xn.T @ Xn) / max(1, len(Xn) - 1)
    diff_cov = cov_p - alpha * cov_n
    vals, vecs = np.linalg.eigh(diff_cov)
    top = np.argsort(vals)[::-1][:n_components]
    W = vecs[:, top].astype(np.float32)
    mu_all = (0.5 * (mu_p + mu_n)).astype(np.float32)
    return mu_all, W

def build_s1_features(x, lags_x, ssm_x, mu_p, W_p, mu_c, W_c):
    pca = ((x - mu_p) @ W_p).astype(np.float32)
    sm16 = uniform_filter1d(pca[:, :N_SM_PCA], 5, axis=0, mode="nearest").astype(np.float32)
    cpca = ((x - mu_c) @ W_c).astype(np.float32)
    return np.hstack([lags_x, pca, sm16, ssm_x, cpca]).astype(np.float32)

def build_s2_features(p):
    n = len(p)
    if n == 0:
        return np.zeros((0, len(S2_LAGS) + 6), dtype=np.float32)
    idx = np.arange(n)
    cols = [p[np.clip(idx + lag, 0, n-1)] for lag in S2_LAGS]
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

def viterbi_decode(prob, thr=VITERBI_THR, pen_on=VITERBI_PEN, pen_off=VITERBI_PEN, min_seconds=MIN_SECONDS):
    p = np.clip(prob, 1e-5, 1.0 - 1e-5)
    e1 = np.log(p / (1.0 - p)) - np.log(thr / (1.0 - thr))
    n = len(p)
    if n == 0:
        return []
    dp0 = np.zeros(n, dtype=np.float32)
    dp1 = np.zeros(n, dtype=np.float32)
    bt0 = np.zeros(n, dtype=np.int8)
    bt1 = np.zeros(n, dtype=np.int8)
    dp1[0] = e1[0] - pen_on
    for t in range(1, n):
        s10 = dp1[t - 1] - pen_off
        if s10 > dp0[t - 1]:
            dp0[t] = s10
            bt0[t] = 1
        else:
            dp0[t] = dp0[t - 1]
            bt0[t] = 0
        s01 = dp0[t - 1] - pen_on + e1[t]
        s11 = dp1[t - 1] + e1[t]
        if s11 >= s01:
            dp1[t] = s11
            bt1[t] = 1
        else:
            dp1[t] = s01
            bt1[t] = 0
    state = 1 if dp1[-1] > dp0[-1] else 0
    path = np.zeros(n, dtype=np.int8)
    path[-1] = state
    for t in range(n - 1, 0, -1):
        state = bt1[t] if state == 1 else bt0[t]
        path[t - 1] = state
    segs, start = [], None
    for k, v in enumerate(list(path) + [0]):
        if v == 1 and start is None:
            start = k
        elif v == 0 and start is not None:
            if k - start >= min_seconds:
                segs.append((start, k))
            start = None
    return segs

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

    lags_tr = [change_lags(x, LAGS) for x in raw_xs]
    ssm_tr = [ssm_core(x) for x in raw_xs]
    print(f"Loaded {len(raw_xs)} train videos + precomputed lags/SSM in {time.time() - t0:.1f}s")

    folds = []
    oof_lgb = [None] * len(raw_xs)
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(np.arange(len(raw_xs)), groups=groups)):
        X_raw_tr = np.concatenate([raw_xs[i] for i in tr])
        y_all = np.concatenate([ys[i] for i in tr])

        mu_p, W_p = fit_pca_numpy(X_raw_tr, N_PCA)
        mu_c, W_c = fit_cpca_numpy(
            X_raw_tr[y_all == 1], X_raw_tr[y_all == 0], n_components=N_CPCA, alpha=CPCA_ALPHA
        )

        X_all = np.concatenate(
            [build_s1_features(raw_xs[i], lags_tr[i], ssm_tr[i], mu_p, W_p, mu_c, W_c) for i in tr]
        )
        X_tr, y_tr = shrink(X_all, y_all, ratio=RATIO, seed=fold)

        m_lgb = LGBMClassifier(random_state=fold, **S1_LGB_PARAMS).fit(X_tr, y_tr)
        m_cat = CatBoostClassifier(random_seed=fold, **S1_CAT_PARAMS).fit(X_tr, y_tr)
        folds.append((mu_p, W_p, mu_c, W_c, m_lgb, m_cat))

        for i in va:
            f_va = build_s1_features(raw_xs[i], lags_tr[i], ssm_tr[i], mu_p, W_p, mu_c, W_c)
            oof_lgb[i] = m_lgb.predict_proba(f_va)[:, 1].astype(np.float32)

    print(f"Trained 5-fold Stage-1 (120-d LGB + CatBoost) in {time.time() - t0:.1f}s")

    X_s2 = np.concatenate([build_s2_features(p) for p in oof_lgb])
    y_s2 = np.concatenate(ys)
    m_s2 = LGBMClassifier(**S2_LGB_PARAMS).fit(X_s2, y_s2)
    print(f"Trained Stage-2 temporal refiner in {time.time() - t0:.1f}s")
    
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

        lx = change_lags(x, LAGS)
        sx = ssm_core(x)
        p_lgb = np.zeros(len(x), dtype=np.float32)
        p_cat = np.zeros(len(x), dtype=np.float32)
        for mu_p, W_p, mu_c, W_c, m_lgb, m_cat in folds:
            feats = build_s1_features(x, lx, sx, mu_p, W_p, mu_c, W_c)
            p_lgb += m_lgb.predict_proba(feats)[:, 1].astype(np.float32) / len(folds)
            p_cat += m_cat.predict_proba(feats)[:, 1].astype(np.float32) / len(folds)

        p_s1 = 0.50 * p_lgb + 0.50 * p_cat
        p_s2 = m_s2.predict_proba(build_s2_features(p_lgb))[:, 1].astype(np.float32)
        probs = 0.50 * p_s1 + 0.50 * p_s2

        segs = viterbi_decode(probs)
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