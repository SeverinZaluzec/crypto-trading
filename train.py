"""
Training utilities for the TCN walk-forward model.

Exposes:
    train_fold(train_df, val_df, label_col, seq_len, epochs, verbose) -> (model, history)
    predict_proba(model, df, seq_len) -> np.ndarray  (same length as df, NaN where no history)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_score, f1_score

from tcn import TCN
from data_loader import FEATURE_COLS_ALL

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 512
LR         = 1e-3

# Cap training examples per fold — keeps each fold under ~5 min on a mid-range GPU.
# With 286 symbols × ~60 days × 1440 bars × 20% valid labels ≈ 1.9M candidate windows.
# Randomly sampling 400k preserves distribution while keeping training fast.
MAX_TRAIN_EXAMPLES = 400_000


# ── Dataset ──────────────────────────────────────────────────────────────────

class _SeqDataset(Dataset):
    """
    Lazy sequence dataset: stores raw feature arrays per symbol, computes
    windows on the fly in __getitem__ to avoid materialising all windows at once.

    Memory: ~(total_rows × n_feats × 4 bytes). For a 60-day fold with 286
    symbols that's roughly 20M × 17 × 4 ≈ 1.4 GB — acceptable on a 16 GB machine.
    """

    def __init__(
        self,
        df:          pd.DataFrame,
        label_col:   str,
        seq_len:     int,
        max_examples: int | None = None,
        seed:        int         = 42,
    ):
        self.seq_len = seq_len

        # Per-symbol feature arrays (shared across examples, not duplicated)
        self.sym_feats:  dict[str, np.ndarray] = {}
        self.sym_labels: dict[str, np.ndarray] = {}

        examples: list[tuple[str, int]] = []

        for sym, grp in df.groupby("symbol", sort=False, observed=True):
            grp    = grp.reset_index(drop=True)
            feats  = np.nan_to_num(
                grp[FEATURE_COLS_ALL].to_numpy(dtype=np.float32), nan=0.0
            )
            labels = grp[label_col].to_numpy(dtype=np.float32)
            self.sym_feats[sym]  = feats
            self.sym_labels[sym] = labels

            for i in range(seq_len - 1, len(feats)):
                if not np.isnan(labels[i]):
                    examples.append((sym, i))

        if max_examples is not None and len(examples) > max_examples:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(examples), max_examples, replace=False)
            examples = [examples[j] for j in sorted(chosen)]

        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        sym, i = self.examples[idx]
        feats  = self.sym_feats[sym]
        window = feats[i - self.seq_len + 1 : i + 1]   # (seq_len, n_features)
        label  = self.sym_labels[sym][i]
        return (
            torch.tensor(window, dtype=torch.float32),
            torch.tensor(label,  dtype=torch.float32),
        )


# ── Training ─────────────────────────────────────────────────────────────────

def train_fold(
    train_df:  pd.DataFrame,
    val_df:    pd.DataFrame,
    label_col: str  = "label_dz",
    seq_len:   int  = 60,
    epochs:    int  = 20,
    verbose:   bool = False,
) -> tuple:
    """
    Train a fresh TCN on train_df, validate on val_df.

    Returns
    -------
    model   : trained TCN (on DEVICE)
    history : dict with keys val_precision, val_f1, train_loss, val_loss
    """
    n_feats = len(FEATURE_COLS_ALL)

    train_ds = _SeqDataset(train_df, label_col, seq_len, MAX_TRAIN_EXAMPLES)
    val_ds   = _SeqDataset(val_df,   label_col, seq_len)  # no cap on val

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty — check label_col and data coverage.")

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=pin)

    model = TCN(in_channels=n_feats, seq_len=seq_len).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Class-balance weight for imbalanced label_dz
    pos_count = sum(
        1 for sym, i in train_ds.examples
        if train_ds.sym_labels[sym][i] == 1
    )
    neg_count = len(train_ds) - pos_count
    pos_weight = torch.tensor([neg_count / max(pos_count, 1)], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history: dict[str, list] = {
        "train_loss": [], "val_loss": [],
        "val_precision": [], "val_f1": [],
    }

    for ep in range(epochs):
        # ── Train ─────────────────────────────────────────────────────
        model.train()
        run_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * len(yb)
        sched.step()
        train_loss = run_loss / len(train_ds)

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        v_loss = 0.0
        preds_all: list[int] = []
        trues_all: list[int] = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                v_loss += loss_fn(logits, yb).item() * len(yb)
                preds_all.extend(
                    (torch.sigmoid(logits) >= 0.5).long().cpu().numpy().tolist()
                )
                trues_all.extend(yb.long().cpu().numpy().tolist())

        val_loss = v_loss / max(len(val_ds), 1)
        prec = precision_score(trues_all, preds_all, zero_division=0)
        f1   = f1_score(trues_all, preds_all, zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_precision"].append(prec)
        history["val_f1"].append(f1)

        if verbose:
            print(f"  ep {ep+1:02d}/{epochs}  "
                  f"loss {train_loss:.4f}/{val_loss:.4f}  "
                  f"prec {prec:.3f}  f1 {f1:.3f}")

    return model, history


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_proba(
    model:   nn.Module,
    df:      pd.DataFrame,
    seq_len: int = 60,
) -> np.ndarray:
    """
    Generate per-row probability estimates aligned with df.

    Returns a float32 array of length len(df). Rows without enough history
    (first seq_len-1 bars of each symbol) are set to NaN.
    """
    model.eval()
    df_r   = df.reset_index(drop=True)          # guarantee 0-based index
    result = np.full(len(df_r), np.nan, dtype=np.float32)

    for sym, grp in df_r.groupby("symbol", sort=False, observed=True):
        grp_idx = grp.index.to_numpy()           # positions in df_r / result
        feats   = np.nan_to_num(
            grp[FEATURE_COLS_ALL].to_numpy(dtype=np.float32), nan=0.0
        )
        n = len(feats)
        if n < seq_len:
            continue

        n_valid = n - seq_len + 1
        probas: list[np.ndarray] = []

        for start in range(0, n_valid, BATCH_SIZE):
            end    = min(start + BATCH_SIZE, n_valid)
            batch  = np.stack([feats[j : j + seq_len] for j in range(start, end)])
            xb     = torch.tensor(batch, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                p = torch.sigmoid(model(xb)).cpu().numpy()
            probas.append(p)

        all_probas = np.concatenate(probas)           # (n_valid,)
        target_idx = grp_idx[seq_len - 1:]            # matching df_r rows
        result[target_idx] = all_probas

    return result
