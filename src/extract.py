import cv2
import os
import tempfile
import urllib.request
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

def extract_video_frames(video_url, target_fps=2.0):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_path = tmp.name
    tmp.close()

    try:
        req = urllib.request.Request(video_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(temp_path, "wb") as f:
            f.write(resp.read())

        cap = cv2.VideoCapture(temp_path)
        native_fps = cap.get(cv2.CAP_PROP_FPS)

        if native_fps <= 0: 
            native_fps = 30

        step = max(1, round(native_fps / target_fps))

        frames = []
        timestamps = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % step == 0:
                frames.append(cv2.resize(frame, (160, 90)))
                timestamps.append(frame_idx / native_fps)
            frame_idx += 1

        cap.release()
        return np.array(frames), np.array(timestamps)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def compute_frame_features(frames, timestamps, duration, is_lookout):
    if len(frames) == 0:
        return np.empty((0, 17), dtype=np.float32)

    gray = frames.mean(axis=3).astype(np.float32) / 255.0
    raw_diff = np.abs(gray[1:] - gray[:-1]).mean(axis=(1, 2))
    diff_prev = np.concatenate([[0.0], raw_diff])
    diff_next = np.concatenate([raw_diff, [0.0]])

    diff_series = pd.Series(diff_prev)
    diff_roll_mean = diff_series.rolling(5, min_periods=1, center=True).mean().to_numpy()
    diff_roll_std = (
        diff_series.rolling(5, min_periods=1, center=True).std().fillna(0.0).to_numpy()
    )

    rgb = frames.astype(np.float32) / 255.0
    bgr_mean = rgb.mean(axis=(1, 2))  
    bgr_std = rgb.std(axis=(1, 2))

    sat_mean = []
    sat_std = []
    edge_density = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        sat_mean.append(hsv[:, :, 1].mean() / 255.0)
        sat_std.append(hsv[:, :, 1].std() / 255.0)

        g_u8 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        edge_density.append(cv2.Laplacian(g_u8, cv2.CV_64F).var() / 10000.0)
    
    top_diff = np.abs(
        gray[:, :14, :].mean(axis=(1, 2)) - gray[:, 14:76, :].mean(axis=(1, 2))
    )

    n = len(frames)
    rel_time = timestamps / max(float(duration), 0.1)
    dur_col = np.full(n, float(duration), dtype=np.float32)
    plat_col = np.full(n, float(is_lookout), dtype=np.float32)

    features = np.column_stack(
        [
            diff_prev,
            diff_next,
            diff_roll_mean,
            diff_roll_std,
            bgr_mean,
            bgr_std,
            sat_mean,
            sat_std,
            edge_density,
            top_diff,
            timestamps,
            rel_time,
            dur_col,
            plat_col,
        ]
    ).astype(np.float32)

    return features

def make_frame_labels(timestamps, segments, duration):
    y = np.zeros(len(timestamps), dtype=np.int64)
    for start, end in segments:
        clamped_end = min(float(end), float(duration))
        mask = (timestamps >= float(start)) & (timestamps <= clamped_end)
        y[mask] = 1
    return y

def process_and_cache_video(row, cache_dir):
    vid = row["id"]
    out_path = os.path.join(cache_dir, f"{vid}.npz")
    if os.path.exists(out_path):
        return vid, "skipped"

    try:
        frames, timestamps = extract_video_frames(row["video_url"])
        is_lookout = int("lookout" in row["video_url"])
        X = compute_frame_features(frames, timestamps, row["duration"], is_lookout)
        y = make_frame_labels(timestamps, row["segments"], row["duration"])
        segs = np.array(row["segments"], dtype=np.float32).reshape(-1, 2)

        np.savez_compressed(
            out_path,
            X=X,
            y=y,
            timestamps=timestamps,
            segments=segs,
            duration=np.float32(row["duration"]),
            fold=np.int64(row["fold"]),
        )
        return vid, "ok"
    except Exception as e:
        return vid, f"error: {e}"

def build_cache(sample_per_group=40, cache_dir="data/cache", max_workers=12):
    os.makedirs(cache_dir, exist_ok=True)

    train_df = pd.read_json("data/train.json")
    folds_df = pd.read_csv("data/folds.csv")
    df = train_df.merge(folds_df[["id", "fold"]], on="id")
    df["has_unfocused"] = df["segments"].apply(len) > 0

    subset = (
        df.groupby(["fold", "has_unfocused"], group_keys=False)
        .sample(n=sample_per_group, random_state=42)
        .reset_index(drop=True)
    )

    print(f"Caching {len(subset)} videos into {cache_dir}...")
    rows = [row for _, row in subset.iterrows()]
    counts = {"ok": 0, "skipped": 0, "error": 0}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_and_cache_video, r, cache_dir) for r in rows]
        for idx, future in enumerate(as_completed(futures), 1):
            vid, status = future.result()
            if status == "ok":
                counts["ok"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            else:
                counts["error"] += 1
                print(f"  [{vid}] {status}")

            if idx % 50 == 0 or idx == len(rows):
                print(f"Progress: {idx}/{len(rows)} | {counts}")


if __name__ == "__main__":
    build_cache(sample_per_group=150)