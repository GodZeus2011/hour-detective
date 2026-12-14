import numpy as np
import pandas as pd

BASE_COLS = [
    "diff_prev",
    "diff_next",
    "diff_roll_mean",
    "diff_roll_std",
    "b_mean",
    "g_mean",
    "r_mean",
    "b_std",
    "g_std",
    "r_std",
    "sat_mean",
    "sat_std",
    "edge_density",
    "top_diff",
    "timestamp",
    "rel_time",
    "duration",
    "is_lookout",
]

SIGNAL_INDICES = [0, 4, 5, 6, 10, 12, 13]

def add_temporal_features(X):
    if len(X) == 0:
        return np.empty((0, 75), dtype=np.float32)

    n = len(X)
    extra_blocks = []

    for idx in SIGNAL_INDICES:
        col = X[:, idx]
        med = float(np.median(col))
        iqr = float(np.percentile(col, 75) - np.percentile(col, 25))
        scale = max(iqr, 1e-4)

        centered = col - med
        z_robust = centered / scale
        vid_med_col = np.full(n, med, dtype=np.float32)
        vid_std_col = np.full(n, float(np.std(col)), dtype=np.float32)
        extra_blocks.extend([centered, z_robust, vid_med_col, vid_std_col])

    roll_indices = [0, 10, 12, 13]  
    for idx in roll_indices:
        s = pd.Series(X[:, idx])
        for win in (3, 11, 31):
            r = s.rolling(win, min_periods=1, center=True)
            r_mean = r.mean().to_numpy(dtype=np.float32)
            r_std = r.std().fillna(0.0).to_numpy(dtype=np.float32)
            extra_blocks.extend([r_mean, r_std])

    for idx in (0, 10, 12):  
        s = pd.Series(X[:, idx])
        lag1 = s.shift(1).bfill().to_numpy(dtype=np.float32)
        lag2 = s.shift(2).bfill().to_numpy(dtype=np.float32)
        lead1 = s.shift(-1).ffill().to_numpy(dtype=np.float32)
        lead2 = s.shift(-2).ffill().to_numpy(dtype=np.float32)
        extra_blocks.extend(
            [X[:, idx] - lag1, X[:, idx] - lag2, X[:, idx] - lead1, X[:, idx] - lead2]
        )

    high_motion_ratio = np.full(n, float(np.mean(X[:, 0] > 0.05)), dtype=np.float32)
    extra_blocks.append(high_motion_ratio)

    return np.column_stack([X] + extra_blocks).astype(np.float32)

def get_feature_names():
    names = list(BASE_COLS)
    for idx in SIGNAL_INDICES:
        b = BASE_COLS[idx]
        names.extend([f"{b}_centered", f"{b}_z", f"{b}_vid_med", f"{b}_vid_std"])
    for idx in [0, 10, 12, 13]:
        b = BASE_COLS[idx]
        for win in (3, 11, 31):
            names.extend([f"{b}_roll{win}_mean", f"{b}_roll{win}_std"])
    for idx in (0, 10, 12):
        b = BASE_COLS[idx]
        names.extend([f"{b}_dlag1", f"{b}_dlag2", f"{b}_dlead1", f"{b}_dlead2"])
    names.append("vid_high_motion_ratio")
    return names