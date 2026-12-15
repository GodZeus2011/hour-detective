from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import cv2
import numpy as np
import pandas as pd

def extract_video_frames(video_url, target_fps=2.0, width=160, height=90):
    cap = cv2.VideoCapture(video_url)
    if not cap.isOpened():
        return np.empty((0, height, width, 3), dtype=np.uint8), np.empty((0,), dtype=np.float32)

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or np.isnan(src_fps):
        src_fps = 10.0

    step = max(1, int(round(src_fps / target_fps)))
    frames = []
    timestamps = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(resized)
            timestamps.append(frame_idx / src_fps)
        frame_idx += 1

    cap.release()
    if not frames:
        return np.empty((0, height, width, 3), dtype=np.uint8), np.empty((0,), dtype=np.float32)

    return np.asarray(frames, dtype=np.uint8), np.asarray(timestamps, dtype=np.float32)

def compute_frame_features(frames, timestamps, duration, is_lookout=0):
    n = len(frames)
    if n == 0:
        return np.empty((0, 22), dtype=np.float32)

    f_float = frames.astype(np.float32) / 255.0
    gray = np.mean(f_float, axis=3)  

    diff_prev = np.zeros(n, dtype=np.float32)
    diff_next = np.zeros(n, dtype=np.float32)
    if n > 1:
        frame_diffs = np.mean(np.abs(gray[1:] - gray[:-1]), axis=(1, 2))
        diff_prev[1:] = frame_diffs
        diff_next[:-1] = frame_diffs

    s_diff = pd.Series(diff_prev)
    diff_roll_mean = s_diff.rolling(5, min_periods=1, center=True).mean().to_numpy(dtype=np.float32)
    diff_roll_std = (
        s_diff.rolling(5, min_periods=1, center=True).std().fillna(0.0).to_numpy(dtype=np.float32)
    )

    center_mask = np.zeros((90, 160), dtype=bool)
    center_mask[22:68, 40:120] = True
    border_mask = ~center_mask

    center_diff = np.zeros(n, dtype=np.float32)
    border_diff = np.zeros(n, dtype=np.float32)
    hist_l1_diff = np.zeros(n, dtype=np.float32)

    if n > 1:
        abs_pixel_diff = np.abs(gray[1:] - gray[:-1])
        center_diff[1:] = np.mean(abs_pixel_diff[:, center_mask], axis=1)
        border_diff[1:] = np.mean(abs_pixel_diff[:, border_mask], axis=1)

        hists = np.zeros((n, 16), dtype=np.float32)
        for i in range(n):
            h = np.histogram(gray[i], bins=16, range=(0.0, 1.0))[0].astype(np.float32)
            hists[i] = h / max(h.sum(), 1.0)
        hist_l1_diff[1:] = np.sum(np.abs(hists[1:] - hists[:-1]), axis=1)

    center_border_ratio = center_diff / (border_diff + 1e-4)

    b_mean = np.mean(f_float[:, :, :, 0], axis=(1, 2))
    g_mean = np.mean(f_float[:, :, :, 1], axis=(1, 2))
    r_mean = np.mean(f_float[:, :, :, 2], axis=(1, 2))
    b_std = np.std(f_float[:, :, :, 0], axis=(1, 2))
    g_std = np.std(f_float[:, :, :, 1], axis=(1, 2))
    r_std = np.std(f_float[:, :, :, 2], axis=(1, 2))

    c_max = np.max(f_float, axis=3)
    c_min = np.min(f_float, axis=3)
    sat = np.where(c_max > 1e-5, (c_max - c_min) / np.maximum(c_max, 1e-5), 0.0)
    sat_mean = np.mean(sat, axis=(1, 2))
    sat_std = np.std(sat, axis=(1, 2))

    gx = np.abs(gray[:, :, 1:] - gray[:, :, :-1])
    gy = np.abs(gray[:, 1:, :] - gray[:, :-1, :])
    edge_density = 0.5 * (np.mean(gx, axis=(1, 2)) + np.mean(gy, axis=(1, 2)))

    top_diff = np.zeros(n, dtype=np.float32)
    if n > 1:
        top_diff[1:] = np.mean(np.abs(gray[1:, :14, :] - gray[:-1, :14, :]), axis=(1, 2))

    safe_dur = max(float(duration), 1e-3)
    rel_time = np.clip(timestamps / safe_dur, 0.0, 1.0).astype(np.float32)
    dur_col = np.full(n, float(duration), dtype=np.float32)
    lookout_col = np.full(n, float(is_lookout), dtype=np.float32)

    X = np.column_stack(
        [
            diff_prev,
            diff_next,
            diff_roll_mean,
            diff_roll_std,
            center_diff,
            border_diff,
            center_border_ratio,
            hist_l1_diff,
            b_mean,
            g_mean,
            r_mean,
            b_std,
            g_std,
            r_std,
            sat_mean,
            sat_std,
            edge_density,
            top_diff,
            timestamps,
            rel_time,
            dur_col,
            lookout_col,
        ]
    ).astype(np.float32)
    return X

def label_frames(timestamps, segments):
    y = np.zeros(len(timestamps), dtype=np.int32)
    if not segments:
        return y
    for start, end in segments:
        mask = (timestamps >= float(start)) & (timestamps <= float(end))
        y[mask] = 1
    return y

def process_and_cache_row(row, cache_dir):
    vid = row["id"]
    out_path = os.path.join(cache_dir, f"{vid}.npz")
    if os.path.exists(out_path):
        return vid, "skipped"

    frames, timestamps = extract_video_frames(row["video_url"], target_fps=2.0)
    if len(frames) == 0:
        return vid, "empty"

    is_lookout = int("lookout" in row["video_url"])
    X = compute_frame_features(frames, timestamps, row["duration"], is_lookout=is_lookout)
    y = label_frames(timestamps, row["segments"])
    segs_arr = (
        np.asarray(row["segments"], dtype=np.float32)
        if row["segments"]
        else np.empty((0, 2), dtype=np.float32)
    )

    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        timestamps=timestamps,
        segments=segs_arr,
        duration=np.float32(row["duration"]),
        fold=np.int32(row["fold"]),
    )
    return vid, "ok"

def build_cache(
        train_json="data/train.json",
    folds_csv="data/folds.csv",
    cache_dir="data/cache_v2",
    max_workers=16,
    sample_per_group=None,
):
    os.makedirs(cache_dir, exist_ok=True)
    df = pd.read_json(train_json)
    folds = pd.read_csv(folds_csv)
    df = df.merge(folds[["id", "fold"]], on="id", how="inner")

    if sample_per_group is not None:
        df["has_pos"] = df["segments"].apply(lambda s: int(len(s) > 0))
        df = (
            df.groupby(["fold", "has_pos"], group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), sample_per_group), random_state=42))
            .reset_index(drop=True)
        )

    rows = [row for _, row in df.iterrows()]
    print(f"Starting v2 feature extraction for {len(rows)} videos with {max_workers} workers...")
    t0 = time.time()
    counts = {"ok": 0, "skipped": 0, "empty": 0, "err": 0}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_and_cache_row, r, cache_dir): r["id"] for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            vid = futures[fut]
            try:
                _, status = fut.result()
                counts[status] = counts.get(status, 0) + 1
            except Exception as e:
                counts["err"] += 1
                print(f"[{vid}] error: {e}")

            if i % 100 == 0 or i == len(rows):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-3)
                eta_min = ((len(rows) - i) / max(rate, 1e-3)) / 60.0
                print(
                    f"Progress: {i}/{len(rows)} ({elapsed/60:.1f}m elapsed, ~{eta_min:.1f}m left) | {counts}"
                )

if __name__ == "__main__":
    build_cache(cache_dir="data/cache_v2", max_workers=16, sample_per_group=None)