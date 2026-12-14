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

if __name__ == "__main__":
    df = pd.read_json("data/train.json")
    lookout_url = df[df["video_url"].str.contains("lookout")]["video_url"].iloc[0]
    lapse_url = df[df["video_url"].str.contains("lapse-legacy")]["video_url"].iloc[0]

    for name, url in [("lookout", lookout_url), ("lapse-legacy", lapse_url)]:
        frames, timestamps = extract_video_frames(url)
        print(name, frames.shape)
        print(timestamps[:5])
                