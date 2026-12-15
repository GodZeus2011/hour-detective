import csv
from datetime import datetime
import glob
import os
import random
import time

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

def smooth_probs(probs, kernel_name="gauss5"):
    if len(probs) < 3 or kernel_name == "none":
        return probs
    if kernel_name == "tri3":
        padded = np.pad(probs, (1, 1), mode="edge")
        return 0.2 * padded[:-2] + 0.6 * padded[1:-1] + 0.2 * padded[2:]
    if len(probs) < 5:
        padded = np.pad(probs, (1, 1), mode="edge")
        return 0.2 * padded[:-2] + 0.6 * padded[1:-1] + 0.2 * padded[2:]
    padded = np.pad(probs, (2, 2), mode="edge")
    return (
        0.10 * padded[:-4]
        + 0.22 * padded[1:-3]
        + 0.36 * padded[2:-2]
        + 0.22 * padded[3:-1]
        + 0.10 * padded[4:]
    )

def probs_to_segments(
    probs,
    timestamps,
    duration,
    threshold=0.25,
    peak_threshold=0.35,
    merge_gap=1.5,
    min_duration=1.0,
    kernel_name="gauss5",
):
    if len(probs) == 0:
        return []

    smoothed = smooth_probs(probs, kernel_name=kernel_name)

    if float(np.max(smoothed)) < peak_threshold:
        return []

    active = smoothed >= threshold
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

def sample_hyperparams(trial_idx, rng):
    if trial_idx == 0:
        return {
            "lgb_lr": 0.03,
            "lgb_leaves": 31,
            "lgb_min_child": 40,
            "lgb_colsample": 0.7,
            "lgb_subsample": 0.8,
            "lgb_reg_alpha": 1.0,
            "lgb_reg_lambda": 2.0,
            "cat_lr": 0.04,
            "cat_depth": 6,
            "cat_l2": 5.0,
        }
    return {
        "lgb_lr": rng.choice([0.02, 0.03, 0.04]),
        "lgb_leaves": rng.choice([23, 31, 47, 63]),
        "lgb_min_child": rng.choice([30, 50, 80, 120]),
        "lgb_colsample": rng.choice([0.5, 0.65, 0.8]),
        "lgb_subsample": rng.choice([0.75, 0.85, 0.9]),
        "lgb_reg_alpha": rng.choice([0.5, 1.5, 3.0]),
        "lgb_reg_lambda": rng.choice([1.0, 3.0, 6.0]),
        "cat_lr": rng.choice([0.03, 0.045, 0.06]),
        "cat_depth": rng.choice([5, 6, 7]),
        "cat_l2": rng.choice([3.0, 6.0, 10.0]),
    }

def evaluate_postprocessing(videos, actuals, oof_lgb, oof_cat):
    best_score = -1.0
    best_pp = {}

    for cat_w in (0.35, 0.45, 0.55):
        blended = [(1.0 - cat_w) * oof_lgb[i] + cat_w * oof_cat[i] for i in range(len(videos))]
        for kernel in ("tri3", "gauss5"):
            smoothed_all = [smooth_probs(p, kernel_name=kernel) for p in blended]
            max_peaks = np.array([float(np.max(p)) if len(p) else 0.0 for p in smoothed_all])

            for peak_th in (0.30, 0.36, 0.42, 0.48):
                for merge_gap in (1.0, 1.5, 2.0):
                    for thresh in np.arange(0.20, 0.38, 0.025):
                        if peak_th < thresh:
                            continue
                        preds = []
                        for i in range(len(videos)):
                            if max_peaks[i] < peak_th:
                                preds.append([])
                            else:
                                preds.append(
                                    probs_to_segments(
                                        blended[i],
                                        videos[i]["timestamps"],
                                        videos[i]["duration"],
                                        threshold=float(thresh),
                                        peak_threshold=float(peak_th),
                                        merge_gap=merge_gap,
                                        min_duration=1.0,
                                        kernel_name=kernel,
                                    )
                                )
                        score = f1(actuals, preds)
                        if score > best_score:
                            best_score = score
                            best_pp = {
                                "cat_weight": cat_w,
                                "kernel_name": kernel,
                                "peak_threshold": round(float(peak_th), 4),
                                "threshold": round(float(thresh), 4),
                                "merge_gap": merge_gap,
                                "min_duration": 1.0,
                            }
    return best_score, best_pp

def run_auto_search(n_trials=12, seed=42):
    os.makedirs("models", exist_ok=True)
    log_path = "models/experiments.csv"
    model_out = "models/ensemble_v4.joblib"

    videos = load_cached_videos("data/cache_v2")
    actuals = [v["segments"] for v in videos]
    print(f"Loaded {len(videos)} cached videos with {len(get_feature_names())} features.")

    best_global_score = 0.0
    if os.path.exists(model_out):
        try:
            existing = joblib.load(model_out)
            best_global_score = float(existing.get("oof_f1", 0.5978))
        except Exception:
            best_global_score = 0.5978
    print(f"Current champion OOF micro-F1: {best_global_score:.4f}\n")

    write_header = not os.path.exists(log_path)
    rng = random.Random(seed)

    for trial in range(n_trials):
        t0 = time.time()
        hp = sample_hyperparams(trial, rng)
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

            m_lgb = lgb.LGBMClassifier(
                n_estimators=1200,
                learning_rate=hp["lgb_lr"],
                num_leaves=hp["lgb_leaves"],
                min_child_samples=hp["lgb_min_child"],
                colsample_bytree=hp["lgb_colsample"],
                subsample=hp["lgb_subsample"],
                subsample_freq=1,
                reg_alpha=hp["lgb_reg_alpha"],
                reg_lambda=hp["lgb_reg_lambda"],
                random_state=seed + fold + trial * 10,
                n_jobs=-1,
                verbose=-1,
            )
            m_lgb.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            lgb_models.append(m_lgb)

            m_cat = CatBoostClassifier(
                iterations=1400,
                learning_rate=hp["cat_lr"],
                depth=hp["cat_depth"],
                l2_leaf_reg=hp["cat_l2"],
                random_seed=seed + fold + trial * 10,
                thread_count=-1,
                verbose=0,
            )
            m_cat.fit(
                X_train,
                y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=60,
                verbose=False,
            )
            cat_models.append(m_cat)

            for i in val_idx:
                oof_lgb[i] = m_lgb.predict_proba(videos[i]["X"])[:, 1]
                oof_cat[i] = m_cat.predict_proba(videos[i]["X"])[:, 1]

        score, pp = evaluate_postprocessing(videos, actuals, oof_lgb, oof_cat)
        elapsed = time.time() - t0
        promoted = score > best_global_score

        print(
            f"[Trial {trial + 1}/{n_trials}] OOF micro-F1 = {score:.4f} "
            f"({'NEW BEST!' if promoted else f'best={best_global_score:.4f}'}) "
            f"| {elapsed:.1f}s | pp={pp}"
        )

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp", "trial", "oof_f1", "promoted", "hyperparams", "postprocess"])
                write_header = False
            writer.writerow([datetime.now().isoformat(timespec="seconds"), trial, f"{score:.5f}", promoted, hp, pp])

        if promoted:
            best_global_score = score
            joblib.dump(
                {
                    "lgb_models": lgb_models,
                    "cat_models": cat_models,
                    "oof_f1": round(score, 5),
                    **pp,
                },
                model_out,
            )
            print(f"  -> Saved new champion model to {model_out} (OOF F1 = {score:.5f})")

if __name__ == "__main__":
    run_auto_search(n_trials=12)