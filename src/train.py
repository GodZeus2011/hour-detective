import glob
import os

from catboost import CatBoostClassifier
import joblib
import lightgbm as lgb
import numpy as np

from features import add_temporal_features, get_feature_names
from metrics import f1


def load_cached_videos(cache_dir="data/cache_v2"):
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

def smooth_probs(probs):
    if len(probs) < 3:
        return probs
    padded = np.pad(probs, (1, 1), mode="edge")
    return 0.2 * padded[:-2] + 0.6 * padded[1:-1] + 0.2 * padded[2:]

def probs_to_segments(
    probs, timestamps, duration, threshold=0.3, merge_gap=0.5, min_duration=1.0
):
    if len(probs) == 0:
        return []

    probs = smooth_probs(probs)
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
    videos = load_cached_videos("data/cache_v2")
    feature_names = get_feature_names()
    print(f"Loaded {len(videos)} cached videos with {len(feature_names)} features.")

    oof_lgb = [None] * len(videos)
    oof_cat = [None] * len(videos)
    lgb_models = []
    cat_models = []

    for fold in range(5):
        train_idx = [i for i, v in enumerate(videos) if v["fold"] != fold]
        val_idx = [i for i, v in enumerate(videos) if v["fold"] == fold]

        X_train = np.vstack([videos[i]["X"] for i in train_idx])
        y_train = np.concatenate([videos[i]["y"] for i in train_idx])

        X_val = np.vstack([videos[i]["X"] for i in val_idx])
        y_val = np.concatenate([videos[i]["y"] for i in val_idx])

        model_lgb = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )

        model_lgb.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        lgb_models.append(model_lgb)

        model_cat = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42 + fold,
            thread_count=-1,
            verbose=0,
        )
        model_cat.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=60,
            verbose=False,
        )
        cat_models.append(model_cat)

        for i in val_idx:
            oof_lgb[i] = model_lgb.predict_proba(videos[i]["X"])[:, 1]
            oof_cat[i] = model_cat.predict_proba(videos[i]["X"])[:, 1]

        print(
            f"Fold {fold} | LGB iter={model_lgb.best_iteration_} | CAT iter={model_cat.get_best_iteration()}"
        )

    actuals = [v["segments"] for v in videos]

    for name, probs_list in [("LightGBM only", oof_lgb), ("CatBoost only", oof_cat)]:
        score = f1(
            actuals,
            [
                probs_to_segments(
                    probs_list[i],
                    videos[i]["timestamps"],
                    videos[i]["duration"],
                    threshold=0.275,
                    merge_gap=1.0,
                    min_duration=1.0,
                )
                for i in range(len(videos))
            ],
        )
        print(f"{name} (default params) -> OOF micro-F1 = {score:.4f}")

    best_params = {"cat_weight": 0.45, "threshold": 0.275, "merge_gap": 1.0, "min_duration": 1.0}
    best_score = -1.0

    for cat_w in (0.35, 0.45, 0.55):
        blended = [(1.0 - cat_w) * oof_lgb[i] + cat_w * oof_cat[i] for i in range(len(videos))]
        for merge_gap in (0.5, 1.0, 1.5):
            for min_dur in (0.5, 1.0):
                for thresh in np.arange(0.175, 0.475, 0.025):
                    preds = [
                        probs_to_segments(
                            blended[i],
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
                            "cat_weight": cat_w,
                            "threshold": round(float(thresh), 4),
                            "merge_gap": merge_gap,
                            "min_duration": min_dur,
                        }

    print(f"\nBest Ensemble OOF micro-F1: {best_score:.4f} | params={best_params}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "lgb_models": lgb_models,
            "cat_models": cat_models,
            **best_params,
        },
        "models/ensemble_v4.joblib",
    )
    print("Saved models/ensemble_v4.joblib")

if __name__ == "__main__":
    train_and_evaluate()