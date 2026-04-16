# import pandas as pd
# import numpy as np
# df = pd.read_csv('/home/severin/algo_trading/paper_trader_trades.csv', header=None, on_bad_lines='skip',
#                  names=['symbol','side','bar_time','price','col4','col5','net_pct','bars_held','reason','dry_run'])

# exits = df[df['side'] == 'exit'].copy()
# exits['net_pct'] = pd.to_numeric(exits['net_pct'], errors='coerce')
# pnl = exits['net_pct'].dropna().values

# print(f'Completed trades : {len(exits)}')
# print(f'Win rate         : {(pnl > 0).mean():.1%}')
# print(f'Mean PnL/trade   : {pnl.mean():+.3f}%')
# print(f'Total return     : {pnl.sum():+.3f}%')
# print(f'Open positions   : {len(df[df["side"]=="entry"]) - len(exits)}')


import pandas as pd
import config

df = pd.read_parquet(config.PARQUET, columns=["symbol", "timestamp", "spread_mean"])
df = df[df["spread_mean"].notna()]

# top 15 symbols by row count
top15 = df.groupby("symbol").size().sort_values(ascending=False).head(15).index
df = df[df["symbol"].isin(top15)]

print(df.groupby("symbol")["spread_mean"].describe()[["mean", "50%", "75%"]])
print(f"\nOverall mean: {df['spread_mean'].mean():.4f}")