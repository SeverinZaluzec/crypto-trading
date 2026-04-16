"""
Training loop for the TCN binary classifier.

Wires together:
  - CryptoDataset  (lazy sequence sampler)
  - TCN            (model)
  - BCEWithLogitsLoss with pos_weight  (handles class imbalance)
  - OneCycleLR     (fixed-epoch schedule, no early stopping needed)
  - Walk-forward splitter (from walk_forward.py)

Typical usage:

    import pandas as pd
    from data_loader import FEATURE_COLS_ALL
    from dataset import LABEL_COL, FWD_RETURN_COL, SLIPPAGE_COL
    from walk_forward import WalkForwardSplitter
    from train import train_fold, eval_fold_metrics

    df = pd.read_parquet("dataset_h30.parquet")
    splitter = WalkForwardSplitter()

    for fold in splitter.split(df):
        model, history = train_fold(fold.train_df, fold.test_df)
        metrics = eval_fold_metrics(model, fold.test_df)
        print(metrics)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score

from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL
from models.tcn import TCN
from torch_dataset import CryptoDataset
import pandas as pd 

# ── Defaults ───────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_SEQ_LEN     = 120
DEFAULT_EPOCHS      = 30
DEFAULT_BATCH_SIZE  = 512
DEFAULT_MAX_LR      = 1e-3


# ── Training ───────────────────────────────────────────────────────────────────

def train_fold(
    train_df,
    val_df,
    feature_cols: list[str] = FEATURE_COLS_ALL,
    label_col:    str        = LABEL_COL,
    seq_len:      int        = DEFAULT_SEQ_LEN,
    epochs:       int        = DEFAULT_EPOCHS,
    batch_size:   int        = DEFAULT_BATCH_SIZE,
    max_lr:       float      = DEFAULT_MAX_LR,
    num_workers:  int        = 0,        # keep 0 for WSL2 stability
    # TCN architecture
    num_channels: int        = 32,
    num_layers:   int        = 5,
    kernel_size:  int        = 3,
    dropout:      float      = 0.35,
    patience:     int        = 8,    # early stop if val_prec doesn't improve
    min_delta:    float      = 0.001,
    verbose:      bool       = True,
) -> tuple[TCN, dict]:
    """
    Train a TCN on one walk-forward fold.

    Parameters
    ----------
    train_df, val_df : pd.DataFrame
        Train and validation splits from WalkForwardSplitter.
    feature_cols : list[str]
        Feature columns — must match the columns in the DataFrame.
    seq_len : int
        Sequence length in bars.
    epochs : int
        Fixed number of training epochs (OneCycleLR runs for exactly this long).
    batch_size : int
        Mini-batch size.
    max_lr : float
        Peak learning rate for OneCycleLR.

    Returns
    -------
    model : TCN
        Trained model (on CPU for easy serialisation).
    history : dict
        Per-epoch train/val metrics.
    """
    # ── Datasets & loaders ────────────────────────────────────────────────────
    train_ds = CryptoDataset(train_df, feature_cols, label_col, seq_len)
    val_ds   = CryptoDataset(val_df,   feature_cols, label_col, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(DEVICE.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=(DEVICE.type == "cuda"))

    if verbose:
        print(f"Train sequences: {len(train_ds):,}  |  Val sequences: {len(val_ds):,}")
        print(f"Device: {DEVICE}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TCN(
        in_channels=len(feature_cols),
        seq_len=seq_len,
        num_channels=num_channels,
        num_layers=num_layers,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(DEVICE)

    # ── Loss: weight positive class to correct for imbalance ──────────────────
    labelled  = train_df[label_col].dropna()
    pos_rate  = float(labelled.mean())
    pos_weight = torch.tensor([(1 - pos_rate) / pos_rate], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if verbose:
        print(f"Positive rate: {pos_rate:.3f}  |  pos_weight: {pos_weight.item():.2f}")

    # ── Optimiser + scheduler ─────────────────────────────────────────────────
    optimiser = torch.optim.AdamW(model.parameters(), lr=max_lr / 10, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=max_lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.3,        # 30% warmup
        anneal_strategy="cos",
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_precision": [], "val_recall": []}

    best_prec       = -1.0
    best_state      = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimiser.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            scheduler.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_ds)

        # Validate
        val_loss, val_f1, val_prec, val_rec = _validate(model, val_loader, criterion, DEVICE)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["val_precision"].append(val_prec)
        history["val_recall"].append(val_rec)

        # Early stopping on val_prec
        if val_prec > best_prec + min_delta:
            best_prec  = val_prec
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = f"  (no improve {epochs_no_improve}/{patience})"

        if verbose:
            print(
                f"Epoch {epoch:>3}/{epochs}"
                f"  train_loss={train_loss:.4f}"
                f"  val_loss={val_loss:.4f}"
                f"  val_f1={val_f1:.3f}"
                f"  val_prec={val_prec:.3f}"
                f"  val_rec={val_rec:.3f}"
                + marker
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(f"Early stop at epoch {epoch} — best val_prec={best_prec:.3f}")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    model.cpu()
    return model, history


# ── Validation helper ──────────────────────────────────────────────────────────

def _validate(model, loader, criterion, device, threshold: float = 0.5):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            preds = (torch.sigmoid(logits) >= threshold).long().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.long().cpu().numpy())

    val_loss  = total_loss / len(all_labels)
    val_f1    = f1_score(all_labels,    all_preds, zero_division=0)
    val_prec  = precision_score(all_labels, all_preds, zero_division=0)
    val_rec   = recall_score(all_labels,   all_preds, zero_division=0)

    return val_loss, val_f1, val_prec, val_rec


# ── Inference ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_proba(model: TCN, df, feature_cols: list[str] = FEATURE_COLS_ALL,
                  label_col: str = LABEL_COL, seq_len: int = DEFAULT_SEQ_LEN,
                  batch_size: int = DEFAULT_BATCH_SIZE) -> pd.Series:
    """
    Run inference on a DataFrame.

    Returns a Series indexed by the original df row indices that received
    a prediction — use df['proba'] = predict_proba(model, df) to attach.
    Rows near segment boundaries (insufficient context) are omitted.
    """
    import pandas as pd
    ds     = CryptoDataset(df, feature_cols, label_col, seq_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    model.eval()
    device = next(model.parameters()).device
    probas = []
    for x, _ in loader:
        logits = model(x.to(device))
        probas.append(torch.sigmoid(logits).cpu().numpy())

    return pd.Series(np.concatenate(probas), index=ds.df_indices())
