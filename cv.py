import json
import os
import time
import numpy as np
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_JSON = os.path.join(SCRIPT_DIR, "train", "train.json")
TRAIN_EMB = os.path.join(SCRIPT_DIR, "train", "embeddings.npz")

def labels(video, seconds):
    y = np.zeros(seconds, dtype=np.int8)
    for start, end in video.get("segments", []):
        s = max(0, int(start))
        e = min(seconds, int(np.ceil(end)))
        if e > s:
            y[s:e] = 1
    return y

def change(x, lags=(1, 2, 3, 5, 10)):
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

def shrink(x, y, ratio=3, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    keep_neg = rng.choice(neg, min(len(neg), ratio * len(pos)), replace=False)
    keep = np.concatenate([pos, keep_neg])
    return x[keep], y[keep]

def stretches(chance, threshold=0.60, width=5, min_seconds=3, max_gap=0):
    if len(chance) == 0:
        return []
    chance = uniform_filter1d(chance, width, mode="nearest")
    found, start = [], None
    for k, c in enumerate(list(chance) + [0.0]):
        if c > threshold and start is None:
            start = k
        elif c <= threshold and start is not None:
            found.append([start, k])
            start = None
    merged = []
    for s, e in found:
        if merged and s - merged[-1][1] <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_seconds]

def time_f1(videos, pred_segs_list):
    tp = fp = fn = 0.0
    for v, preds in zip(videos, pred_segs_list):
        dur = max(1, int(np.ceil(float(v["duration"]))))
        y_true = np.zeros(dur, dtype=bool)
        for s, e in v.get("segments", []):
            y_true[max(0, int(s)) : min(dur, int(np.ceil(e)))] = True
        y_pred = np.zeros(dur, dtype=bool)
        for s, e in preds:
            y_pred[max(0, int(s)) : min(dur, int(np.ceil(e)))] = True
        tp += np.logical_and(y_true, y_pred).sum()
        fp += np.logical_and(~y_true, y_pred).sum()
        fn += np.logical_and(y_true, ~y_pred).sum()
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0

def main():
    t0 = time.time()
    emb = np.load(TRAIN_EMB)
    with open(TRAIN_JSON, encoding="utf-8") as f:
        raw = json.load(f)

    videos, xs, ys, groups = [], [], [], []
    for v in raw:
        vid = v["id"]
        if vid not in emb:
            continue
        x = emb[vid]
        if len(x) == 0:
            continue
        videos.append(v)
        xs.append(change(x.astype(np.float32)))
        ys.append(labels(v, len(x)))
        groups.append(v["person"])

    groups = np.array(groups)
    oof_lgb = [None] * len(videos)
    oof_cat = [None] * len(videos)

    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(np.arange(len(videos)), groups=groups)):
        X_tr, y_tr = shrink(
            np.concatenate([xs[i] for i in tr]),
            np.concatenate([ys[i] for i in tr]),
            ratio=3,
            seed=fold,
        )
        m_lgb = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=fold,
            n_jobs=-1,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)

        m_cat = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=fold,
            verbose=0,
        )
        m_cat.fit(X_tr, y_tr)

        for i in va:
            oof_lgb[i] = m_lgb.predict_proba(xs[i])[:, 1]
            oof_cat[i] = m_cat.predict_proba(xs[i])[:, 1]

    unique_people = sorted(set(groups))
    half = set(unique_people[::2])
    idx_a = [i for i, g in enumerate(groups) if g in half]
    idx_b = [i for i, g in enumerate(groups) if g not in half]

    print(f"Finished 5-fold training in {time.time() - t0:.1f}s\n")
    print("--- Blend Weight Sweep (default threshold=0.60, width=5, min_seconds=3) ---")
    for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        probs = [(1 - w) * pl + w * pc for pl, pc in zip(oof_lgb, oof_cat)]
        preds = [stretches(p, threshold=0.60, width=5, min_seconds=3) for p in probs]
        s = time_f1(videos, preds)
        sa = time_f1([videos[i] for i in idx_a], [preds[i] for i in idx_a])
        sb = time_f1([videos[i] for i in idx_b], [preds[i] for i in idx_b])
        print(f"  cat_weight={w:.2f} -> OOF: {s:.4f} (half A: {sa:.4f}, half B: {sb:.4f})")

    print("\n--- Post-Processing Sweep (using 50/50 blend) ---")
    probs_50 = [0.5 * pl + 0.5 * pc for pl, pc in zip(oof_lgb, oof_cat)]
    for thr in (0.55, 0.60, 0.65, 0.70):
        for width in (3, 5, 7):
            preds = [stretches(p, threshold=thr, width=width, min_seconds=3) for p in probs_50]
            s = time_f1(videos, preds)
            sa = time_f1([videos[i] for i in idx_a], [preds[i] for i in idx_a])
            sb = time_f1([videos[i] for i in idx_b], [preds[i] for i in idx_b])
            print(f"  thr={thr:.2f}, w={width} -> OOF: {s:.4f} (half A: {sa:.4f}, half B: {sb:.4f})")

if __name__ == "__main__":
    main()