"""
Add long-horizon labels to an existing parquet without rebuilding features.

Processes one symbol at a time — never loads the full parquet into RAM.

Usage:
    python add_long_horizon_labels.py --horizon 720  --dz-pct 0.01
    python add_long_horizon_labels.py --horizon 1440 --dz-pct 0.015
"""

import argparse
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--horizon",  type=int,   default=720,   help="Forward bars (720=12h, 1440=24h)")
parser.add_argument("--dz-pct",   type=float, default=0.01,  help="Dead-zone half-width (0.01=1%%)")
parser.add_argument("--source",   default="data/orderflow_h3_full.parquet")
parser.add_argument("--output",   default=None)
args = parser.parse_args()

if args.output is None:
    dz_str = str(int(args.dz_pct * 100))
    args.output = f"data/orderflow_h{args.horizon}_dz{dz_str}pct.parquet"

print(f"Source  : {args.source}")
print(f"Output  : {args.output}")
print(f"Horizon : {args.horizon} bars  ({args.horizon//60}h {args.horizon%60}m)")
print(f"DZ      : ±{args.dz_pct*100:.1f}%")
print()

# Read symbol list without loading full data
src = pq.ParquetFile(args.source)
schema = src.schema_arrow
symbols = src.read(columns=["symbol"]).column("symbol").to_pylist()
unique_symbols = list(dict.fromkeys(symbols))  # preserve order, deduplicate
print(f"  {len(symbols):,} rows, {len(unique_symbols)} symbols\n")

tmp = args.output + ".tmp"
writer = None
pos_total = neg_total = dz_total = 0

print("Computing forward labels per symbol...")
for sym in tqdm(unique_symbols, unit="sym"):
    # Load one symbol at a time
    import duckdb
    grp = duckdb.query(f"""
        SELECT * FROM read_parquet('{args.source}')
        WHERE symbol = '{sym}'
        ORDER BY timestamp
    """).df()

    log_close = np.log(grp["close"].to_numpy(dtype=np.float64))
    n = len(log_close)
    h = args.horizon

    fwd = np.full(n, np.nan, dtype=np.float32)
    if n > h:
        fwd[:n - h] = (log_close[h:] - log_close[:n - h]).astype(np.float32)

    lbl = np.full(n, np.nan, dtype=np.float32)
    mask = ~np.isnan(fwd) & (np.abs(fwd) >= args.dz_pct)
    lbl[mask] = (fwd[mask] > 0).astype(np.float32)

    grp["label_fwd"] = fwd
    grp["label_dz"]  = lbl

    pos_total += int((lbl == 1).sum())
    neg_total += int((lbl == 0).sum())
    dz_total  += int(np.isnan(lbl).sum())

    table = pa.Table.from_pandas(grp, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(tmp, table.schema)
    writer.write_table(table)
    del grp, table

if writer:
    writer.close()

import os
os.replace(tmp, args.output)

total = pos_total + neg_total + dz_total
print(f"\nLabel stats: pos={pos_total:,} ({pos_total/total:.1%})  neg={neg_total:,} ({neg_total/total:.1%})  dz={dz_total:,} ({dz_total/total:.1%})")
print(f"Written → {args.output}")
print("Done.")
