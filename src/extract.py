import cv2
import os
import tempfile
import urllib.request
import numpy as np
import pandas as pd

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

if __name__ == "__main__":
    df = pd.read_json("data/train.json")

    for name in ["lookout", "lapse-legacy"]:
        row = df[df["video_url"].str.contains(name)].iloc[0]
        frames, timestamps = extract_video_frames(row["video_url"])
        X = compute_frame_features(
            frames,
            timestamps,
            duration=row["duration"],
            is_lookout=int(name == "lookout"),
        )
        print(f"{name}: frames={frames.shape}, X={X.shape}, has_nan={np.isnan(X).any()}")
                