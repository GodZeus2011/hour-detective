import numpy as np
import pandas as pd

BASE_COLS = [
    "diff_prev",
    "diff_next",
    "diff_roll_mean",
    "diff_roll_std",
    "center_diff",
    "border_diff",
    "center_border_ratio",
    "hist_l1_diff",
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

SIGNAL_INDICES = [0, 4, 6, 7, 8, 9, 10, 14, 16, 17]
ROLL_INDICES = [0, 4, 6, 7, 14, 16, 17]
KEEP_BASE_INDICES = [i for i in range(22) if i not in (18, 20)]

def add_temporal_features(X):
    if len(X) == 0:
        return np.empty((0, 100), dtype=np.float32)

    blocks = [X[:, KEEP_BASE_INDICES]]

    for idx in SIGNAL_INDICES:
        col = X[:, idx]
        med = float(np.median(col))
        iqr = float(np.percentile(col, 75) - np.percentile(col, 25))
        scale = max(iqr, 1e-4)

        centered = col - med
        z_robust = centered / scale
        blocks.extend([centered, z_robust])

    for idx in ROLL_INDICES:
        s = pd.Series(X[:, idx])
        for win in (3, 11, 31):
            r = s.rolling(win, min_periods=1, center=True)
            r_mean = r.mean().to_numpy(dtype=np.float32)
            r_std = r.std().fillna(0.0).to_numpy(dtype=np.float32)
            blocks.extend([r_mean, r_std])

    for idx in (0, 4, 7):  
        s = pd.Series(X[:, idx])
        past5 = s.rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)
        fut5 = s.iloc[::-1].rolling(5, min_periods=1).mean().iloc[::-1].to_numpy(dtype=np.float32)
        blocks.extend([past5, fut5, fut5 - past5])

    for idx in (0, 4, 7, 16):  
        s = pd.Series(X[:, idx])
        lag1 = s.shift(1).bfill().to_numpy(dtype=np.float32)
        lag2 = s.shift(2).bfill().to_numpy(dtype=np.float32)
        lead1 = s.shift(-1).ffill().to_numpy(dtype=np.float32)
        lead2 = s.shift(-2).ffill().to_numpy(dtype=np.float32)
        blocks.extend(
            [X[:, idx] - lag1, X[:, idx] - lag2, X[:, idx] - lead1, X[:, idx] - lead2]
        )

    return np.column_stack(blocks).astype(np.float32)

def get_feature_names():
    names = [BASE_COLS[i] for i in KEEP_BASE_INDICES]
    for idx in SIGNAL_INDICES:
        b = BASE_COLS[idx]
        names.extend([f"{b}_centered", f"{b}_z"])
    for idx in ROLL_INDICES:
        b = BASE_COLS[idx]
        for win in (3, 11, 31):
            names.extend([f"{b}_roll{win}_mean", f"{b}_roll{win}_std"])
    for idx in (0, 4, 7):
        b = BASE_COLS[idx]
        names.extend([f"{b}_past5", f"{b}_fut5", f"{b}_jump5"])
    for idx in (0, 4, 7, 16):
        b = BASE_COLS[idx]
        names.extend([f"{b}_dlag1", f"{b}_dlag2", f"{b}_dlead1", f"{b}_dlead2"])
    return names