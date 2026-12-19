import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))

from auto_optimize import probs_to_segments
from extract import compute_frame_features, extract_video_frames
from features import add_temporal_features


def predict_single_video(
    row,
    lgb_models,
    cat_models,
    cat_weight,
    threshold,
    peak_threshold,
    merge_gap,
    min_duration,
    kernel_name,
):
    vid = str(row.get("id", ""))
    try:
        duration = float(row.get("duration", 0.0))
        video_url = str(row.get("video_url", "")).strip()
        if not video_url or duration <= 0:
            return {"id": vid, "segments": []}, "empty"

        frames, timestamps = extract_video_frames(video_url, target_fps=2.0)
        if len(frames) == 0:
            return {"id": vid, "segments": []}, "empty"

        is_lookout = int("lookout" in video_url)
        X_base = compute_frame_features(frames, timestamps, duration, is_lookout)
        X_full = add_temporal_features(X_base)

        lgb_prob = np.mean([m.predict_proba(X_full)[:, 1] for m in lgb_models], axis=0)
        cat_prob = np.mean([m.predict_proba(X_full)[:, 1] for m in cat_models], axis=0)
        avg_probs = (1.0 - cat_weight) * lgb_prob + cat_weight * cat_prob

        segments = probs_to_segments(
            avg_probs,
            timestamps,
            duration,
            threshold=threshold,
            peak_threshold=peak_threshold,
            merge_gap=merge_gap,
            min_duration=min_duration,
            kernel_name=kernel_name,
        )
        return {"id": vid, "segments": segments}, "ok"

    except Exception as e:
        return {"id": vid, "segments": []}, f"error: {e}"


def run_inference(
    input_path=None,
    output_path=None,
    model_path=None,
    max_workers=12,
    limit=None,
):
    if model_path is None:
        model_path = os.path.join(SCRIPT_DIR, "models", "ensemble_v4.joblib")

    if input_path is None:
        haggle_csv = os.path.join(SCRIPT_DIR, "test", "videos.csv")
        local_json = os.path.join(SCRIPT_DIR, "data", "train.json")
        if os.path.exists(haggle_csv):
            input_path = haggle_csv
            output_path = output_path or os.path.join(SCRIPT_DIR, "predictions.csv")
        elif os.path.exists(local_json):
            print("test/videos.csv not found; running local 20-video dry run on data/train.json.")
            input_path = local_json
            output_path = output_path or os.path.join(SCRIPT_DIR, "submissions", "dry_run.json")
            if limit is None:
                limit = 20
        else:
            raise FileNotFoundError(f"Neither {haggle_csv} nor {local_json} was found.")

    if output_path is None:
        output_path = os.path.join(SCRIPT_DIR, "predictions.csv")

    t0 = time.time()
    bundle = joblib.load(model_path)
    lgb_models = bundle["lgb_models"]
    cat_models = bundle["cat_models"]
    cat_weight = bundle["cat_weight"]
    threshold = bundle["threshold"]
    peak_threshold = bundle.get("peak_threshold", threshold)
    merge_gap = bundle["merge_gap"]
    min_duration = bundle["min_duration"]
    kernel_name = bundle.get("kernel_name", "tri3")

    if input_path.endswith(".csv"):
        df = pd.read_csv(input_path)
    else:
        df = pd.read_json(input_path)

    if limit is not None:
        df = df.head(limit).copy()

    rows = [row.to_dict() for _, row in df.iterrows()]
    results = [None] * len(rows)
    counts = {"ok": 0, "empty": 0, "error": 0}

    print(
        f"Running ensemble inference on {len(rows)} videos "
        f"(cat_weight={cat_weight}, threshold={threshold}, peak={peak_threshold}, "
        f"merge_gap={merge_gap}, kernel={kernel_name})..."
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {
            pool.submit(
                predict_single_video,
                r,
                lgb_models,
                cat_models,
                cat_weight,
                threshold,
                peak_threshold,
                merge_gap,
                min_duration,
                kernel_name,
            ): idx
            for idx, r in enumerate(rows)
        }

        for done_count, future in enumerate(as_completed(future_to_idx), 1):
            idx = future_to_idx[future]
            pred_obj, status = future.result()
            results[idx] = pred_obj

            if status == "ok":
                counts["ok"] += 1
            elif status == "empty":
                counts["empty"] += 1
            else:
                counts["error"] += 1
                print(f"  [{pred_obj['id']}] {status}")

            if done_count % 50 == 0 or done_count == len(rows):
                elapsed = time.time() - t0
                print(f"Processed {done_count}/{len(rows)} in {elapsed:.1f}s | {counts}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if output_path.endswith(".csv"):
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "start", "end"])
            for item in results:
                for start, end in item["segments"]:
                    writer.writerow([item["id"], start, end])
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    total_time = time.time() - t0
    print(f"\nSaved {len(results)} predictions to {output_path} in {total_time:.1f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Haggle focus predictions.")
    parser.add_argument("--input", default=None, help="Path to input CSV or JSON")
    parser.add_argument("--output", default=None, help="Path to output CSV or JSON")
    parser.add_argument("--model", default=None, help="Path to trained model bundle")
    parser.add_argument("--workers", type=int, default=12, help="Parallel workers")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit")
    args = parser.parse_args()

    run_inference(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        max_workers=args.workers,
        limit=args.limit,
    )