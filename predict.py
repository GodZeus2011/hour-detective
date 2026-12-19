import csv
import json
import os
import time
import numpy as np
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier

CAT_WEIGHT = 0.75
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_JSON = os.path.join(SCRIPT_DIR, "train", "train.json")
TRAIN_EMB = os.path.join(SCRIPT_DIR, "train", "embeddings.npz")
TEST_CSV = os.path.join(SCRIPT_DIR, "test", "videos.csv")
TEST_EMB = os.path.join(SCRIPT_DIR, "test", "embeddings.npz")
OUT_CSV = os.path.join(SCRIPT_DIR, "predictions.csv")

THRESHOLD = 0.60
SMOOTH_WIDTH = 5
MIN_SECONDS = 3
MAX_GAP = 0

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
    columns = []
    for lag in lags:
        before_after = np.ones((n, 2), dtype=np.float32)
        if lag < n:
            same = (x[:-lag] * x[lag:]).sum(axis=1)
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)
    return np.hstack(columns)

def shrink(x, y, ratio=3, seed=0):
    rng = np.random.default_rng(seed)
    unfocused = np.flatnonzero(y == 1)
    focused_all = np.flatnonzero(y == 0)
    n_keep = min(len(focused_all), ratio * len(unfocused))
    focused = rng.choice(focused_all, n_keep, replace=False)
    keep = np.concatenate([unfocused, focused])
    return x[keep], y[keep]

def stretches(chance, threshold=THRESHOLD, width=SMOOTH_WIDTH, min_seconds=MIN_SECONDS, max_gap=MAX_GAP):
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
    for start, end in found:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged if end - start >= min_seconds]


def main():
    t0 = time.time()
    test_emb = np.load(TEST_EMB)
    with open(TEST_CSV, encoding="utf-8") as f:
        test_videos = list(csv.DictReader(f))
    skip_ids = {row["id"] for row in test_videos}

    train_emb = np.load(TRAIN_EMB)
    with open(TRAIN_JSON, encoding="utf-8") as f:
        raw_train = json.load(f)

    xs, ys, groups = [], [], []
    for video in raw_train:
        vid = video["id"]
        if vid in skip_ids or vid not in train_emb:
            continue
        x = train_emb[vid]
        if len(x) == 0:
            continue
        xs.append(change(x.astype(np.float32)))
        ys.append(labels(video, len(x)))
        groups.append(video["person"])

    print(f"Loaded {len(xs)} train videos (skipped {len(skip_ids)} test ids) in {time.time() - t0:.1f}s")

    lgb_models, cat_models = [], []
    idx = np.arange(len(xs))
    groups = np.array(groups)
    for fold, (tr_idx, _) in enumerate(GroupKFold(n_splits=5).split(idx, groups=groups)):
        X_tr, y_tr = shrink(
            np.concatenate([xs[i] for i in tr_idx]),
            np.concatenate([ys[i] for i in tr_idx]),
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
        lgb_models.append(m_lgb)

        m_cat = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=fold,
            verbose=0,
        )
        m_cat.fit(X_tr, y_tr)
        cat_models.append(m_cat)

    print(f"Trained 5-fold LightGBM + CatBoost ensemble in {time.time() - t0:.1f}s")

    total_rows = 0
    flagged_videos = 0
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for row in test_videos:
            vid = row["id"]
            if vid not in test_emb:
                continue
            seconds = test_emb[vid].astype(np.float32)
            if len(seconds) == 0:
                continue
            X_te = change(seconds)
            p_lgb = np.mean([m.predict_proba(X_te)[:, 1] for m in lgb_models], axis=0)
            p_cat = np.mean([m.predict_proba(X_te)[:, 1] for m in cat_models], axis=0)
            chance = (1.0 - CAT_WEIGHT) * p_lgb + CAT_WEIGHT * p_cat
            dur = float(row["duration"])
            segs = stretches(chance)
            if segs:
                flagged_videos += 1
            for start, end in segs:
                clipped_end = min(float(end), dur)
                if start < clipped_end:
                    out.writerow([vid, float(start), clipped_end])
                    total_rows += 1

    print(
        f"Saved {total_rows} segment rows across {flagged_videos}/{len(test_videos)} "
        f"videos to {OUT_CSV} in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()