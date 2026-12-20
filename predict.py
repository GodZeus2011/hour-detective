import csv
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_JSON = os.path.join(SCRIPT_DIR, "train", "train.json")
TRAIN_EMB = os.path.join(SCRIPT_DIR, "train", "embeddings.npz")
TEST_CSV = os.path.join(SCRIPT_DIR, "test", "videos.csv")
TEST_EMB = os.path.join(SCRIPT_DIR, "test", "embeddings.npz")
OUT_CSV = os.path.join(SCRIPT_DIR, "predictions.csv")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

# Winning Level-2 Stacker post-processing (0.5723 OOF F1)
THRESHOLD = 0.30
SMOOTH_WIDTH = 7
MIN_SECONDS = 3
MAX_GAP = 2


def labels(video, seconds):
    y = np.zeros(seconds, dtype=np.int8)
    for start, end in video.get("segments", []):
        s = max(0, int(start))
        e = min(seconds, int(np.ceil(end)))
        if e > s:
            y[s:e] = 1
    return y


def change(x, lags=(1, 2, 3, 5, 10)):
    n = len(x)
    columns = []
    for lag in lags:
        before_after = np.ones((n, 2), dtype=np.float32)
        if lag < n:
            same = (x[:-lag] * x[lag:]).sum(axis=1)
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)
    return np.hstack(columns)


def build_meta_features(lags, prob_cols):
    feats = [lags]
    for p in prob_cols:
        feats.append(p[:, None])
        for w in (3, 5, 11):
            rm = uniform_filter1d(p, w, mode="nearest")
            feats.append(rm[:, None])
            feats.append((p - rm)[:, None])
    return np.hstack(feats).astype(np.float32)


def stretches(chance, threshold=THRESHOLD, width=SMOOTH_WIDTH, min_seconds=MIN_SECONDS, max_gap=MAX_GAP):
    if len(chance) == 0:
        return []
    chance = uniform_filter1d(chance, width, mode="nearest")
    found, start = [], None
    for k, c in enumerate(list(chance) + [0.0]):
        if c > threshold and start is None:
            start = k
        elif c <= threshold and start is not None:
            found.append([start, k])
            start = None

    merged = []
    for start, end in found:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged if end - start >= min_seconds]


class ClipBiGRU(nn.Module):
    def __init__(self, in_dim=522, hidden=96):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gru = nn.GRU(
            128, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x, lengths):
        x = self.proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


class ConvBiGRU(nn.Module):
    def __init__(self, in_dim=522, hidden=96):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.conv3 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(128, 64, kernel_size=7, padding=3)
        self.conv_norm = nn.LayerNorm(128)
        self.conv_drop = nn.Dropout(0.25)
        self.gru = nn.GRU(
            128, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x, lengths):
        x = self.proj(x)
        xt = x.transpose(1, 2)
        c = torch.cat([torch.relu(self.conv3(xt)), torch.relu(self.conv7(xt))], dim=1)
        c = c.transpose(1, 2)
        x = self.conv_drop(self.conv_norm(x + c))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


def load_fold_models(cls, prefix):
    models = []
    for fold in range(5):
        m = cls(in_dim=522, hidden=96)
        path = os.path.join(MODELS_DIR, f"{prefix}_fold{fold}.pt")
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        models.append(m)
    return models


def main():
    t0 = time.time()
    test_emb = np.load(TEST_EMB)
    with open(TEST_CSV, encoding="utf-8") as f:
        test_videos = list(csv.DictReader(f))
    skip_ids = {row["id"] for row in test_videos}

    train_emb = np.load(TRAIN_EMB)
    with open(TRAIN_JSON, encoding="utf-8") as f:
        raw_train = json.load(f)

    # Load all 3 neural families on CPU
    gru_models = load_fold_models(ClipBiGRU, "bigru")
    conv_models = load_fold_models(ConvBiGRU, "conv_bigru")
    dice_models = load_fold_models(ConvBiGRU, "conv_dice")
    print(f"Loaded 15 neural fold weights (ClipBiGRU, ConvBiGRU, ConvDice) in {time.time() - t0:.1f}s")

    # Build Level-2 meta-training features using out-of-fold predictions
    # Match each train video's assigned fold model to prevent in-sample leakage
    videos, raw_xs, lags_list, ys, groups = [], [], [], [], []
    for video in raw_train:
        vid = video["id"]
        if vid in skip_ids or vid not in train_emb:
            continue
        x = train_emb[vid].astype(np.float32)
        if len(x) == 0:
            continue
        videos.append(video)
        raw_xs.append(x)
        lags_list.append(change(x))
        ys.append(labels(video, len(x)))
        groups.append(video["person"])

    groups = np.array(groups)
    meta_xs = [None] * len(videos)
    with torch.no_grad():
        for fold, (_, va) in enumerate(GroupKFold(n_splits=5).split(np.arange(len(videos)), groups=groups)):
            m_gru = gru_models[fold]
            m_conv = conv_models[fold]
            m_dice = dice_models[fold]
            for i in va:
                X_full = np.hstack([raw_xs[i], lags_list[i]])
                xt = torch.from_numpy(X_full).unsqueeze(0)
                lt = torch.tensor([len(X_full)], dtype=torch.long)
                p_gru = torch.sigmoid(m_gru(xt, lt)).squeeze(0).numpy()
                p_conv = torch.sigmoid(m_conv(xt, lt)).squeeze(0).numpy()
                p_dice = torch.sigmoid(m_dice(xt, lt)).squeeze(0).numpy()
                meta_xs[i] = build_meta_features(lags_list[i], [p_gru, p_conv, p_dice])

    print(f"Built Level-2 OOF meta-features for {len(videos)} train videos in {time.time() - t0:.1f}s")

    # Train 5-fold Level-2 LightGBM + CatBoost meta-stacker
    lgb_meta, cat_meta = [], []
    for fold, (tr, _) in enumerate(GroupKFold(n_splits=5).split(np.arange(len(videos)), groups=groups)):
        X_tr = np.concatenate([meta_xs[i] for i in tr])
        y_tr = np.concatenate([ys[i] for i in tr])

        m_lgb = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=fold,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_tr, y_tr)
        m_cat = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=5,
            random_seed=fold,
            verbose=0,
        ).fit(X_tr, y_tr)

        lgb_meta.append(m_lgb)
        cat_meta.append(m_cat)

    print(f"Trained 5-fold Level-2 Meta-Stacker (LGB + CAT) in {time.time() - t0:.1f}s")

    total_rows = 0
    flagged_videos = 0
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for row in test_videos:
            vid = row["id"]
            if vid not in test_emb:
                continue
            seconds = test_emb[vid].astype(np.float32)
            if len(seconds) == 0:
                continue

            X_te_lag = change(seconds)
            X_te_full = np.hstack([seconds, X_te_lag])
            with torch.no_grad():
                xt = torch.from_numpy(X_te_full).unsqueeze(0)
                lt = torch.tensor([len(X_te_full)], dtype=torch.long)
                p_gru = np.mean([torch.sigmoid(m(xt, lt)).squeeze(0).numpy() for m in gru_models], axis=0)
                p_conv = np.mean([torch.sigmoid(m(xt, lt)).squeeze(0).numpy() for m in conv_models], axis=0)
                p_dice = np.mean([torch.sigmoid(m(xt, lt)).squeeze(0).numpy() for m in dice_models], axis=0)

            X_meta = build_meta_features(X_te_lag, [p_gru, p_conv, p_dice])
            p_lgb = np.mean([m.predict_proba(X_meta)[:, 1] for m in lgb_meta], axis=0)
            p_cat = np.mean([m.predict_proba(X_meta)[:, 1] for m in cat_meta], axis=0)
            chance = 0.5 * p_lgb + 0.5 * p_cat

            dur = float(row["duration"])
            segs = stretches(chance)
            if segs:
                flagged_videos += 1
            for start, end in segs:
                clipped_end = min(float(end), dur)
                if start < clipped_end:
                    out.writerow([vid, float(start), clipped_end])
                    total_rows += 1

    print(
        f"Saved {total_rows} segment rows across {flagged_videos}/{len(test_videos)} "
        f"videos to {OUT_CSV} in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()