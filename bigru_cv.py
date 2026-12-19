import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_JSON = os.path.join(SCRIPT_DIR, "train", "train.json")
TRAIN_EMB = os.path.join(SCRIPT_DIR, "train", "embeddings.npz")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 12
BATCH_SIZE = 32
LR = 1e-3
HIDDEN = 64
SEED = 42

def labels(video, seconds):
    y = np.zeros(seconds, dtype=np.float32)
    for start, end in video.get("segments", []):
        s = max(0, int(start))
        e = min(seconds, int(np.ceil(end)))
        if e > s:
            y[s:e] = 1.0
    return y

def change(x, lags=(1, 2, 3, 5, 10)):
    n = len(x)
    cols = []
    for lag in lags:
        ba = np.ones((n, 2), dtype=np.float32)
        if lag < n:
            same = (x[:-lag] * x[lag:]).sum(axis=1)
            ba[lag:, 0] = same
            ba[:-lag, 1] = same
        cols.append(ba)
    return np.hstack(cols)

def stretches(chance, threshold=0.50, width=3, min_seconds=3, max_gap=0):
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
    for s, e in found:
        if merged and s - merged[-1][1] <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_seconds]

def time_f1(videos, pred_segs_list):
    tp = fp = fn = 0.0
    for v, preds in zip(videos, pred_segs_list):
        dur = max(1, int(np.ceil(float(v["duration"]))))
        y_true = np.zeros(dur, dtype=bool)
        for s, e in v.get("segments", []):
            y_true[max(0, int(s)) : min(dur, int(np.ceil(e)))] = True
        y_pred = np.zeros(dur, dtype=bool)
        for s, e in preds:
            y_pred[max(0, int(s)) : min(dur, int(np.ceil(e)))] = True
        tp += np.logical_and(y_true, y_pred).sum()
        fp += np.logical_and(~y_true, y_pred).sum()
        fn += np.logical_and(y_true, ~y_pred).sum()
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0

class SeqBiGRU(nn.Module):
    def __init__(self, in_dim=10, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(
            in_dim, 
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)

def make_batches(indices, xs, ys, shuffle=True, rng=None):
    idx = np.array(indices)
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, len(idx), BATCH_SIZE):
        b_idx = idx[start : start + BATCH_SIZE]
        lengths = torch.tensor([len(xs[i]) for i in b_idx], dtype=torch.long)
        max_len = int(lengths.max())
        feat_dim = xs[b_idx[0]].shape[1]

        x_pad = np.zeros((len(b_idx), max_len, feat_dim), dtype=np.float32)
        y_pad = np.zeros((len(b_idx), max_len), dtype=np.float32)
        mask = np.zeros((len(b_idx), max_len), dtype=np.float32)

        for r, i in enumerate(b_idx):
            L = len(xs[i])
            x_pad[r, :L] = xs[i]
            y_pad[r, :L] = ys[i]
            mask[r, :L] = 1.0

        yield (
            torch.from_numpy(x_pad).to(DEVICE),
            torch.from_numpy(y_pad).to(DEVICE),
            torch.from_numpy(mask).to(DEVICE),
            lengths,
            b_idx,
        )

def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Using device: {DEVICE}")

    emb = np.load(TRAIN_EMB)
    with open(TRAIN_JSON, encoding="utf-8") as f:
        raw = json.load(f)

    videos, xs, ys, groups = [], [], [], []
    for v in raw:
        vid = v["id"]
        if vid not in emb:
            continue
        x = emb[vid]
        if len(x) == 0:
            continue
        videos.append(v)
        xs.append(change(x.astype(np.float32)))
        ys.append(labels(v, len(x)))
        groups.append(v["person"])

    groups = np.array(groups)
    oof_gru = [None] * len(videos)

    all_y = np.concatenate(ys)
    pos_rate = float(all_y.mean())
    pos_weight = torch.tensor([min(8.0, (1.0 - pos_rate) / max(pos_rate, 1e-6))], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    rng = np.random.default_rng(SEED)
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(np.arange(len(videos)), groups=groups)):
        model = SeqBiGRU(in_dim=xs[0].shape[1], hidden=HIDDEN).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

        for epoch in range(EPOCHS):
            model.train()
            for xb, yb, mb, lengths, _ in make_batches(tr, xs, ys, shuffle=True, rng=rng):
                opt.zero_grad()
                logits = model(xb, lengths)
                loss = (criterion(logits, yb) * mb).sum() / mb.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            for xb, _, _, lengths, b_idx in make_batches(va, xs, ys, shuffle=False):
                probs = torch.sigmoid(model(xb, lengths)).cpu().numpy()
                for r, i in enumerate(b_idx):
                    oof_gru[i] = probs[r, : len(xs[i])]

        print(f"Finished fold {fold + 1}/5 ({time.time() - t0:.1f}s)")

    unique_people = sorted(set(groups))
    half = set(unique_people[::2])
    idx_a = [i for i, g in enumerate(groups) if g in half]
    idx_b = [i for i, g in enumerate(groups) if g not in half]

    print("\n--- BiGRU Threshold Sweep (width=3, min_seconds=3) ---")
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        preds = [stretches(p, threshold=thr, width=3, min_seconds=3) for p in oof_gru]
        s = time_f1(videos, preds)
        sa = time_f1([videos[i] for i in idx_a], [preds[i] for i in idx_a])
        sb = time_f1([videos[i] for i in idx_b], [preds[i] for i in idx_b])
        print(f"  thr={thr:.2f} -> OOF: {s:.4f} (half A: {sa:.4f}, half B: {sb:.4f})")

    np.savez("oof_bigru.npz", **{videos[i]["id"]: oof_gru[i] for i in range(len(videos))})
    print(f"\nSaved oof_bigru.npz in {time.time() - t0:.1f}s total.")

if __name__ == "__main__":
    main()