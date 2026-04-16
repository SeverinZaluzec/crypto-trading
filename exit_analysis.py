"""
Exit timing analysis — when should we exit relative to the fixed horizon?

For each high-confidence signal, computes the return at bar+1, bar+2, bar+3
and shows whether early exit (take profit) or holding improves performance.

Usage:
    python exit_analysis.py --symbols-file data/profitable_symbols.txt
    python exit_analysis.py --threshold 0.65 --tp-pct 0.5
"""

import argparse
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--symbols-file", default="data/profitable_symbols.txt")
parser.add_argument("--feather",      default=None)
parser.add_argument("--threshold",    type=float, default=0.65)
parser.add_argument("--fee-pct",      type=float, default=config.LGBM_FEE_PCT)
args = parser.parse_args()

FEE_LOG   = 2 * np.log(1 + args.fee_pct)
THRESHOLD = args.threshold

FEATHER = args.feather or os.path.join(
    os.path.dirname(__file__),
    "results/lgbm_h3_full_correct_predictions.feather"
)

with open(args.symbols_file) as f:
    symbols = {l.strip() for l in f if l.strip()}

print(f"Loading feather...")
df = pd.read_feather(FEATHER)
df = df[df["symbol"].isin(symbols)].copy()
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
print(f"  {len(df):,} rows, {df['symbol'].nunique()} symbols")

# ── Compute bar+1, bar+2, bar+3 log returns ───────────────────────────────────
# Within each symbol, shift close forward to get future prices

print("Computing per-bar returns...")
df["close_1"] = df.groupby("symbol")["close"].shift(-1)
df["close_2"] = df.groupby("symbol")["close"].shift(-2)
df["close_3"] = df.groupby("symbol")["close"].shift(-3)

df["ret_1"] = np.log(df["close_1"] / df["close"])
df["ret_2"] = np.log(df["close_2"] / df["close"])
df["ret_3"] = np.log(df["close_3"] / df["close"])

# ── Filter to signals ─────────────────────────────────────────────────────────

MAX_SPREAD = 0.005  # match paper trader live filter

sig_all = df[
    (df["proba"] >= THRESHOLD) &
    df["ret_1"].notna() & df["ret_2"].notna() & df["ret_3"].notna()
].copy()

# Spread-filtered: only bars where spread is known and <= MAX_SPREAD
sig = sig_all[
    sig_all["spread_mean"].notna() & (sig_all["spread_mean"] <= MAX_SPREAD)
].copy()

print(f"\nSignals at threshold={THRESHOLD}: {len(sig_all):,} total, "
      f"{len(sig):,} after spread filter (<={MAX_SPREAD*100:.1f}%)\n")

# ── Basic exit comparison ─────────────────────────────────────────────────────

fee  = FEE_LOG
sp   = sig["spread_mean"].fillna(0.0).values   # round-trip spread cost
r1   = sig["ret_1"].values
r2   = sig["ret_2"].values
r3   = sig["ret_3"].values

net1 = r1 - fee - sp
net2 = r2 - fee - sp
net3 = r3 - fee - sp

print("── Exit at fixed bar ─────────────────────────────────────────────────")
print(f"  {'Exit':<8}  {'Mean net%':>10}  {'Median net%':>12}  {'WR':>6}  {'Sharpe':>8}")
print(f"  {'─'*8}  {'─'*10}  {'─'*12}  {'─'*6}  {'─'*8}")
for label, net in [("Bar 1", net1), ("Bar 2", net2), ("Bar 3", net3)]:
    mn   = np.expm1(net.mean()) * 100
    md   = np.expm1(np.median(net)) * 100
    wr   = (net > 0).mean()
    sh   = net.mean() / (net.std() + 1e-9) * np.sqrt(len(net))
    print(f"  {label:<8}  {mn:>+10.3f}%  {md:>+12.3f}%  {wr:>5.1%}  {sh:>8.2f}")

# ── Take profit analysis ──────────────────────────────────────────────────────

print("\n── Take profit: exit at bar1 if gross >= TP, else hold to bar3 ──────")
print(f"  {'TP':>6}  {'% taken early':>14}  {'Mean net%':>10}  {'WR':>6}  {'Sharpe':>8}")
print(f"  {'─'*6}  {'─'*14}  {'─'*10}  {'─'*6}  {'─'*8}")

for tp_pct in [0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]:
    tp_log  = np.log(1 + tp_pct / 100)
    early   = r1 >= tp_log
    ret_mix = np.where(early, r1, r3)
    net_mix = ret_mix - fee - sp
    pct_early = early.mean()
    mn  = np.expm1(net_mix.mean()) * 100
    wr  = (net_mix > 0).mean()
    sh  = net_mix.mean() / (net_mix.std() + 1e-9) * np.sqrt(len(net_mix))
    print(f"  {tp_pct:>5.1f}%  {pct_early:>14.1%}  {mn:>+10.3f}%  {wr:>5.1%}  {sh:>8.2f}")

# ── Take profit at bar1 OR bar2 ───────────────────────────────────────────────

print("\n── Take profit: exit at first bar hitting TP, else hold to bar3 ─────")
print(f"  {'TP':>6}  {'bar1':>6}  {'bar2':>6}  {'bar3':>6}  {'Mean net%':>10}  {'WR':>6}  {'Sharpe':>8}")
print(f"  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*10}  {'─'*6}  {'─'*8}")

for tp_pct in [0.3, 0.5, 0.75, 1.0, 1.5]:
    tp_log   = np.log(1 + tp_pct / 100)
    hit_bar1 = r1 >= tp_log
    hit_bar2 = (~hit_bar1) & (r2 >= tp_log)
    hit_bar3 = ~(hit_bar1 | hit_bar2)
    ret_mix  = np.where(hit_bar1, r1, np.where(hit_bar2, r2, r3))
    net_mix  = ret_mix - fee - sp
    mn  = np.expm1(net_mix.mean()) * 100
    wr  = (net_mix > 0).mean()
    sh  = net_mix.mean() / (net_mix.std() + 1e-9) * np.sqrt(len(net_mix))
    print(f"  {tp_pct:>5.1f}%  {hit_bar1.mean():>5.1%}  {hit_bar2.mean():>5.1%}  "
          f"{hit_bar3.mean():>5.1%}  {mn:>+10.3f}%  {wr:>5.1%}  {sh:>8.2f}")

# ── Return distribution at each bar ──────────────────────────────────────────

print("\n── Return distribution at bar+1 (gross %) ───────────────────────────")
pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
r1_pct = np.expm1(r1) * 100
r3_pct = np.expm1(r3) * 100
print(f"  {'Pctile':>8}  {'Bar+1':>8}  {'Bar+3':>8}")
print(f"  {'─'*8}  {'─'*8}  {'─'*8}")
for p in pcts:
    print(f"  {p:>7}%  {np.percentile(r1_pct, p):>+8.3f}%  {np.percentile(r3_pct, p):>+8.3f}%")

# ── Peak return within horizon ────────────────────────────────────────────────

peak = np.maximum(np.maximum(r1, r2), r3)
peak_pct = np.expm1(peak) * 100
print(f"\n── Peak gross return within 3 bars ──────────────────────────────────")
print(f"  Mean peak      : {peak_pct.mean():+.3f}%")
print(f"  Median peak    : {np.median(peak_pct):+.3f}%")
print(f"  Trades where peak > 0.5% : {(peak_pct > 0.5).mean():.1%}")
print(f"  Trades where peak > 1.0% : {(peak_pct > 1.0).mean():.1%}")
print(f"  Trades where peak > 2.0% : {(peak_pct > 2.0).mean():.1%}")

print("\nDone.")
