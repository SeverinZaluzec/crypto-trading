import json
import torch
import pandas as pd
from walk_forward import WalkForwardSplitter, Fold
from train import train_fold, predict_proba
from simulator import sweep_threshold, print_summary

PARQUET    = "/home/severin/algo_trading/dataset_touch60.parquet"
CUTOFF     = pd.Timestamp("2021-01-01", tz="UTC")
FOLD_IDX   = 29   # fold 30 — harder mid-range regime
SEQ_LEN    = 120
NUM_LAYERS = 5    # RF=253 with kernel_size=3, covers seq_len=240
EPOCHS     = 30

ts = pd.read_parquet(PARQUET, columns=["timestamp"])
ts = ts[ts["timestamp"] >= CUTOFF]
t_min, t_max = ts["timestamp"].min(), ts["timestamp"].max()
del ts

splitter   = WalkForwardSplitter()
fold_dates = list(splitter.iter_dates(t_min, t_max))
train_start, train_end, test_start, test_end = fold_dates[FOLD_IDX]
print(f"Fold {FOLD_IDX+1}/{len(fold_dates)}: "
      f"train {train_start:%Y-%m-%d} → {train_end:%Y-%m-%d}  |  "
      f"test {test_start:%Y-%m-%d} → {test_end:%Y-%m-%d}")

train_df = pd.read_parquet(PARQUET, filters=[
    ("timestamp", ">=", train_start), ("timestamp", "<", train_end)
])
test_df = pd.read_parquet(PARQUET, filters=[
    ("timestamp", ">=", test_start), ("timestamp", "<", test_end)
])
fold = Fold(idx=FOLD_IDX, train_df=train_df, test_df=test_df,
            train_start=train_start, train_end=train_end,
            test_start=test_start, test_end=test_end)

model, history = train_fold(fold.train_df, fold.test_df, seq_len=SEQ_LEN, num_layers=NUM_LAYERS, epochs=EPOCHS)

torch.save(model.state_dict(), "/home/severin/algo_trading/results/h60_fold30_model.pt")
with open("/home/severin/algo_trading/results/h60_fold30_history.json", "w") as f:
    json.dump(history, f, indent=2)

best_ep   = max(range(len(history["val_precision"])), key=lambda i: history["val_precision"][i])
print(f"\nBest epoch {best_ep+1}: val_prec={history['val_precision'][best_ep]:.3f}  val_f1={history['val_f1'][best_ep]:.3f}")
print("Saved model → results/h60_fold30_model.pt")

# ── Simulation ──────────────────────────────────────────────────────────────────
print("\nRunning threshold sweep on test fold...")
model.eval()

test_df = test_df.copy()
test_df["proba"] = predict_proba(model, test_df, seq_len=SEQ_LEN)

test_df.to_feather("/home/severin/algo_trading/results/test_df.df")
results = sweep_threshold(test_df, horizon=60, exit_mode="touch_tp")
print("\n" + results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

best_row = results.loc[results["total_return_pct"].idxmax()]
print_summary(best_row.to_dict(), threshold=best_row["threshold"])

results.to_csv("/home/severin/algo_trading/results/h60_fold30_sim.csv", index=False)
print("\nSaved simulation → results/h60_fold30_sim.csv")
