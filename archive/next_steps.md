# Next Steps & Proposals

## Current State (as of 2026-03-23)

- **Best model**: `h30_dz_label_dz` — median pnl +2.69%, 100% of active folds positive, 8/28 active folds
- **Runner-up**: `h60_dz_label_dz` — median pnl +1.059%, 31/60 active folds, 96.8% positive
- **Regression model** (`reg_h60_dz`): median +1.740%, 29/60 active, but only on folds where it trades
- **TCN**: consistently underperforming, Optuna hyperparameter search currently running on h60_dz post-2025 fold to determine if it's salvageable
- **Dead zone label is essential**: h30_dz_label (without dead zone) is -0.835% median, 13% positive — catastrophic
- **Regime models**: high variance, fat tails, some -100% worst cases — unusable as-is
- **Zero-trade problem**: h30_dz_label_dz sits out 71% of folds. Active folds cluster Mar–Apr 2025 and Sep–Dec 2025. Dead zone Apr–Aug 2025 attributed to peak tariff/policy uncertainty making technical signals unreliable.
- **Feature set**: pruned to 8 features (ATR_pct, BBB, EMA_20_rel, EMA_50_rel, MACD/MACDh/MACDs, spread_mean). BTC cross-symbol features still all NaN — data logger not collecting BTC yet.
- **Fees**: 0.40% taker per side (0.80% round trip). Kraken+ discount only applies to app instant buy/sell, not API.

---

## Label Approaches Tried

| Label | Positive Rate | Result |
|---|---|---|
| Fixed horizon h=15 | ~15% | Low precision, fees too dominant |
| Fixed horizon h=30 | ~20% | Marginal |
| Fixed horizon h=60 | ~15-25% | Best so far, some edge in bull folds |
| Fixed horizon h=90 | ~27% | Worse than h=60 |
| Touch h=60 | ~33% | High prec@0.75 in diagnostics but sim misaligned |
| EMA segment (30/60/120/240) | 5-7% | Too few positives, unlearnable |

---

## Proposals

### 1. Dead Zone Labels *(fast, high priority)*
Remove ambiguous near-threshold bars from training.
- Label=1 if return > **2x fees** (~1.6%)
- Label=0 if return < **-1x fees** (-0.8%)
- NaN (masked) for everything in between
- Effect: model only trains on clear wins and clear losses. Fewer confusing gradient signals near the boundary. Positive rate drops but signal per sample improves.
- Implementation: one-line change in `_add_labels()` in dataset.py. Requires dataset rebuild (~4 hours).

### 2. Raise Label Threshold (variant of dead zone)
Instead of full dead zone, just raise the positive threshold:
- Label=1 if return > 1.5-2.0% (instead of 0.8%)
- Forces the model to learn to find bigger moves, not marginal ones
- Can be combined with dead zone

### 3. BTC Cross-Symbol Momentum *(medium effort, no rebuild)*
BTC tends to lead altcoin moves. Add BTC's recent returns as a feature for every market.
- Extract BTCUSD rows from existing h60 parquet (already present as a symbol)
- Compute BTC lagged returns: 1, 5, 15, 60 bar
- Merge back to all rows by timestamp
- No full dataset rebuild needed — post-process existing parquet
- Adds a crypto-specific regime signal the current feature set completely lacks

### 4. Volatility Regime Feature *(fast, no rebuild needed)*
Current ATR_pct is an absolute volatility measure. Add ATR relative to its own rolling history (ATR z-score over 200-500 bars).
- High ATR z-score = elevated volatility regime → larger expected moves → easier to clear fee hurdle
- Could be used as a gate: only trade when ATR z-score > threshold
- Add to data_loader.py and rebuild, or compute on the fly in fold_sweep

### 5. Regression Instead of Classification *(medium effort)*
Predict the actual forward return value instead of a binary label.
- Target: `fwd_return` column directly (continuous)
- Trade when predicted return > 2x fees (gives confidence margin)
- Loss: MSE or Huber loss
- Benefit: model can express "I think this will go up 0.5%" vs "2%" — binary classification collapses both to label=1
- Requires changes to train.py (loss function, output head) and simulator (threshold on predicted return, not proba)

### 6. Time-of-Day / Day-of-Week Features *(fast)*
Crypto has well-known intraday volatility patterns. Currently not in feature set at all.
- Hour of day (UTC), day of week
- Rolling return by hour (does this hour tend to go up?)
- Low effort to add to data_loader.py, but requires dataset rebuild

### 7. Maker Fee Exit Modeling *(simulator change only)*
When using touch_tp exit, the take-profit is a passive limit sell → maker fee (0.25%) not taker (0.40%).
- Change: mixed fee model in simulator — taker on entry (0.40%), maker on TP exit (0.25%)
- Round-trip drops from 0.80% to 0.65% when TP fires
- Simulator-only change, no retraining needed

### 8. Market Selection — Top Liquid Only *(medium effort)*
Training cross-sectionally on 50+ coins assumes all are equally learnable.
- Restrict to top 10-15 by volume/liquidity (BTC, ETH, SOL, XRP, etc.)
- More predictable price action, cleaner microstructure
- Requires dataset rebuild with filtered symbol list

### 9. LightGBM + TCN Ensemble *(after both work individually)*
Require agreement between LightGBM and TCN predictions before entering.
- Only trade when both predict proba > threshold
- Reduces trade count but should improve precision
- No retraining needed if both models exist

### 10. Regime Detection + Longer Horizon *(medium effort, high potential)*
Key insight: even in a month-long downtrend, there's enough intraday volatility at 4-12 hour scope to be profitable. At h=240-480, a 0.8% fee hurdle is a normal move rather than an exceptional one.

**Regime detection pipeline:**
1. Compute 24-hour block features for each bar using only past data (no lookahead):
   - 24h return (overall direction)
   - 24h realized volatility (sum of |1-min returns|)
   - 24h volume profile
   - High-low range / open price
2. K-means cluster blocks into regimes (e.g. k=4-5: bull trending, bear trending, high-vol ranging, low-vol ranging, sharp correction)
3. Assign each bar a regime ID based on the trailing 24h window

**Usage options:**
- **Gate**: only trade in regimes historically associated with tradeable volatility
- **Feature**: add regime ID as a categorical feature and let the model learn regime-conditional behaviour
- **Separate models**: train one model per regime — more data-hungry but potentially more precise

**Longer horizon (h=240 or h=480):**
- Pairs naturally with regime detection — in high-volatility regimes, 4-8 hour moves of 2-5% are common even during broader downtrends
- Fewer total trades per fold (one trade per 4-8 hours per symbol) but each trade has larger expected magnitude
- Fee hurdle (0.8%) becomes a smaller fraction of the expected move
- Requires larger seq_len (e.g. 480-960 bars) and more TCN layers; LightGBM unaffected

**Combined approach**: regime detection + h=240/480 + dead zone labels at 1.5-2x fees could address multiple failure modes simultaneously — the model only trades in favorable regimes, on longer-horizon signals, where the expected move clearly clears fees.

---

## Multi-Horizon Stacking (new proposal, 2026-03-23)

**Idea**: train regression LGBMs at h15, h30, h45. At inference time, use all three predictions together to infer not just *whether* to enter but *where you are* in the move.

**Derived signals from 3 predictions (r15, r30, r45)**:
- Rate of change: `roc_near = (r30-r15)/15`, `roc_far = (r45-r30)/15` — no extra model needed, computed analytically
- Quadratic fit through (15, r15), (30, r30), (45, r45) → vertex x-coordinate = estimated bars to peak
- Entry condition: all returns positive + vertex in the future (you're early in the move)
- Skip if vertex is < 5 bars away (already near peak) or returns are decelerating

**Why not multi-task neural net**: architecturally cleaner but significant work. LGBM stacking gets most of the benefit — 3 regression models + meta-LGBM taking all 6 values (3 returns + 3 derived ROC) as features. Multi-task neural net is a later refinement if stacking shows promise.

**Correlation concern**: heads will correlate in trending conditions — that's fine and expected. The *divergence* between heads (e.g. h15 flips negative while h30/h45 still positive) is exactly the local maxima signal. Correlation isn't a bug here.

**Prerequisite**: h15_dz and h45_dz datasets needed. h30_dz is already built.

---

## 3-Class Label: Enter / Hold / Exit (new proposal, 2026-03-23)

Currently `label_dz` is binary with the dead zone (between -1x and +2x fees) thrown away as NaN.
Instead, make it a 3-class label:

- **2**: return > 2x fees → enter
- **1**: return between -1x and +2x fees → hold (weak positive — not worth entering but not a reason to exit)
- **0**: return < -1x fees → exit / don't enter

**Why**: the dead zone is currently wasted training signal. Making it a "hold" class gives the model a gradient between strong enter and exit, rather than a hard binary.

**For the exit classifier specifically**: if you're in a position and the signal drops from "enter" (2) to "hold" (1), that's an early warning without being a hard exit. Exit only triggers at 0.

**Implementation**: new column `label_3c` in dataset.py alongside `label_dz`. Requires dataset rebuild.

---

## Learned Exit Policy (new proposal, 2026-03-23)

Current exit is static (fixed horizon or TP multiplier from exit_sweep.py). A learned exit would look at features at each bar post-entry and decide hold vs exit.

- Training: label each bar after entry as "should have held" or "should have exited" based on what actually happened
- Model: small LGBM or logistic regression on current features → hold/exit
- Much simpler than full RL — it's just a binary classifier on sequential decisions
- Natural extension of exit_sweep.py which already found static TP multipliers help

---

## Priority Order (updated 2026-03-23)

1. **Wait for TCN Optuna results** — if TCN finds signal in the dead zone period, that changes direction
2. **Multi-horizon stacking** — build h15_dz + h45_dz, train regression models, implement quadratic curve fit at inference
3. **Learned exit policy** — after entry signal is stable, improve exit timing
4. **BTC cross-symbol feature** — add BTC to data logger, rebuild dataset in ~5 months when enough history exists
5. **Maker fee exit** (free improvement, simulator only)
