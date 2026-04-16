"""
Batch test: all horizon × seq_len combinations.

Horizons : 15, 30, 60, 90
seq_len  : 1×, 2×, 3× the horizon
Epochs   : 8 per run
Fold     : 30 (mid-range, harder regime)

Results written to results/batch_test.txt
"""

import os
import math
import pandas as pd
from walk_forward import WalkForwardSplitter, Fold
from train import train_fold
import config


def min_layers(seq_len: int, kernel_size: int = 3) -> int:
    """Minimum TCN layers so receptive field >= seq_len."""
    needed = (seq_len - 1) / (2 * (kernel_size - 1)) + 1
    return max(3, math.ceil(math.log2(needed)))

RESULTS_DIR = config.RESULTS_DIR
OUT_FILE    = os.path.join(RESULTS_DIR, "batch_test.txt")
CUTOFF      = config.CUTOFF
FOLD_IDX    = config.BATCH_FOLD_IDX
EPOCHS      = config.BATCH_EPOCHS
HORIZONS    = config.BATCH_HORIZONS
SEQ_MULTS   = config.BATCH_SEQ_MULTS

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Determine fold dates once (all parquets share the same timestamps) ─────────
ref_parquet = "/home/severin/algo_trading/dataset_h30.parquet"
ts = pd.read_parquet(ref_parquet, columns=["timestamp"])
ts = ts[ts["timestamp"] >= CUTOFF]
t_min, t_max = ts["timestamp"].min(), ts["timestamp"].max()
del ts

splitter   = WalkForwardSplitter()
fold_dates = list(splitter.iter_dates(t_min, t_max))
train_start, train_end, test_start, test_end = fold_dates[FOLD_IDX]

print(f"Fold {FOLD_IDX + 1}/{len(fold_dates)}: "
      f"train {train_start:%Y-%m-%d} → {train_end:%Y-%m-%d}  |  "
      f"test  {test_start:%Y-%m-%d} → {test_end:%Y-%m-%d}")
print(f"Running {len(HORIZONS) * len(SEQ_MULTS)} combinations × {EPOCHS} epochs each")
print(f"Results → {OUT_FILE}\n")

# ── Run all combinations ────────────────────────────────────────────────────────
with open(OUT_FILE, "w") as out:
    out.write(f"Batch test  fold={FOLD_IDX + 1}  epochs={EPOCHS}\n")
    out.write(f"train {train_start:%Y-%m-%d} → {train_end:%Y-%m-%d}  "
              f"test {test_start:%Y-%m-%d} → {test_end:%Y-%m-%d}\n")
    out.write("=" * 80 + "\n\n")

    for horizon in HORIZONS:
        parquet = f"/home/severin/algo_trading/dataset_h{horizon}.parquet"
        if not os.path.exists(parquet):
            msg = f"SKIP h={horizon}: {parquet} not found\n\n"
            print(msg, end="")
            out.write(msg)
            out.flush()
            continue

        # Load fold window once per horizon (shared across seq_len runs)
        train_df = pd.read_parquet(parquet, filters=[
            ("timestamp", ">=", train_start), ("timestamp", "<", train_end)
        ])
        test_df = pd.read_parquet(parquet, filters=[
            ("timestamp", ">=", test_start), ("timestamp", "<", test_end)
        ])
        fold = Fold(idx=FOLD_IDX, train_df=train_df, test_df=test_df,
                    train_start=train_start, train_end=train_end,
                    test_start=test_start, test_end=test_end)

        for mult in SEQ_MULTS:
            if horizon == 60 and mult == 1:
                continue
            if horizon == 60 and mult == 2:
                continue
            seq_len = horizon * mult
            label = f"h={horizon:>3}  seq={seq_len:>4}  ({mult}x)"
            header = f"── {label} " + "─" * (60 - len(label))
            print(header, flush=True)
            out.write(header + "\n")
            out.flush()

            n_layers = min_layers(seq_len)
            print(f"  num_layers={n_layers}  (RF={1 + 4*(2**n_layers - 1)} bars)")
            _, history = train_fold(
                fold.train_df, fold.test_df,
                seq_len=seq_len,
                epochs=EPOCHS,
                num_layers=n_layers,
                verbose=True,
            )

            # Write per-epoch metrics
            for ep in range(EPOCHS):
                line = (
                    f"  epoch {ep+1:>2}/{EPOCHS}"
                    f"  train_loss={history['train_loss'][ep]:.4f}"
                    f"  val_loss={history['val_loss'][ep]:.4f}"
                    f"  val_f1={history['val_f1'][ep]:.3f}"
                    f"  val_prec={history['val_precision'][ep]:.3f}"
                    f"  val_rec={history['val_recall'][ep]:.3f}"
                )
                out.write(line + "\n")

            best_ep  = max(range(EPOCHS), key=lambda i: history['val_precision'][i])
            best_line = (f"  BEST epoch {best_ep+1}"
                         f"  val_prec={history['val_precision'][best_ep]:.3f}"
                         f"  val_f1={history['val_f1'][best_ep]:.3f}\n\n")
            out.write(best_line)
            out.flush()

        del train_df, test_df, fold

print(f"\nDone. Results saved to {OUT_FILE}")
