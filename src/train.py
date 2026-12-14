import glob
import os

import joblib
import lightgbm as lgb
import numpy as np

from features import add_temporal_features, get_feature_names
from metrics import f1


def load_cached_videos(cache_dir="data/cache"):
    videos = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        data = np.load(path)
        X_raw = data["X"]
        if len(X_raw) == 0:
            continue
        videos.append(
            {
                "id": os.path.splitext(os.path.basename(path))[0],
                "X": add_temporal_features(X_raw),
                "y": data["y"],
                "timestamps": data["timestamps"],
                "segments": data["segments"].tolist(),
                "duration": float(data["duration"]),
                "fold": int(data["fold"]),
            }
        )
    return videos


def probs_to_segments(
    probs, timestamps, duration, threshold=0.3, merge_gap=0.5, min_duration=0.5
):
    if len(probs) == 0:
        return []

    active = probs >= threshold
    raw_segments = []
    in_seg = False
    start = 0.0

    for i, flag in enumerate(active):
        t = float(timestamps[i])
        if flag and not in_seg:
            start = t
            in_seg = True
        elif not flag and in_seg:
            end = min(t, duration)
            raw_segments.append([start, end])
            in_seg = False

    if in_seg:
        last_end = min(float(timestamps[-1]) + 0.5, duration)
        raw_segments.append([start, last_end])

    if not raw_segments:
        return []

    merged = [raw_segments[0]]
    for s, e in raw_segments[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    return [[round(s, 3), round(e, 3)] for s, e in merged if (e - s) >= min_duration]


def train_and_evaluate():
    videos = load_cached_videos("data/cache")
    feature_names = get_feature_names()
    print(f"Loaded {len(videos)} cached videos with {len(feature_names)} features.")

    oof_probs = [None] * len(videos)
    models = []
    importances = np.zeros(len(feature_names), dtype=np.float64)

    for fold in range(5):
        train_idx = [i for i, v in enumerate(videos) if v["fold"] != fold]
        val_idx = [i for i, v in enumerate(videos) if v["fold"] == fold]

        X_train = np.vstack([videos[i]["X"] for i in train_idx])
        y_train = np.concatenate([videos[i]["y"] for i in train_idx])

        X_val = np.vstack([videos[i]["X"] for i in val_idx])
        y_val = np.concatenate([videos[i]["y"] for i in val_idx])

        model = lgb.LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        models.append(model)
        importances += model.booster_.feature_importance(importance_type="gain") / 5.0

        for i in val_idx:
            oof_probs[i] = model.predict_proba(videos[i]["X"])[:, 1]

        print(f"Fold {fold} trained (best_iteration={model.best_iteration_})")

    top_idx = np.argsort(importances)[::-1][:15]
    print("\nTop 15 features by gain:")
    for rank, idx in enumerate(top_idx, 1):
        print(f"  {rank:2d}. {feature_names[idx]:<28s} {importances[idx]:.1f}")

    actuals = [v["segments"] for v in videos]
    best_params = {"threshold": 0.25, "merge_gap": 0.5, "min_duration": 0.5}
    best_score = -1.0

    for merge_gap in (0.5, 1.0, 1.5):
        for min_dur in (0.5, 1.0):
            for thresh in np.arange(0.10, 0.525, 0.025):
                preds = [
                    probs_to_segments(
                        oof_probs[i],
                        videos[i]["timestamps"],
                        videos[i]["duration"],
                        threshold=float(thresh),
                        merge_gap=merge_gap,
                        min_duration=min_dur,
                    )
                    for i in range(len(videos))
                ]
                score = f1(actuals, preds)
                if score > best_score:
                    best_score = score
                    best_params = {
                        "threshold": round(float(thresh), 4),
                        "merge_gap": merge_gap,
                        "min_duration": min_dur,
                    }

    print(f"\nBest OOF micro-F1: {best_score:.4f} | params={best_params}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"models": models, **best_params},
        "models/lgb_v2.joblib",
    )
    print("Saved models/lgb_v2.joblib")


if __name__ == "__main__":
    train_and_evaluate()