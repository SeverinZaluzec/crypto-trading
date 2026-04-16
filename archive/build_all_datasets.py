from dataset import build_dataset
from experimental.add_swing_labels import run as add_swing_labels

# Top liquid Kraken USD markets with history back to at least 2021.
# Adjust this list if you want to add or remove markets.
SYMBOLS = [
    # "BTCUSD",  # not being logged — 5-month data gap, add back once logger fixed
    "ENAUSD",
    "ETHUSD",
    "XRPUSD",
    "SOLUSD",
    "ADAUSD",
    "LTCUSD",
    "DOTUSD",
    "LINKUSD",
    "AVAXUSD",
    "ATOMUSD",
    "UNIUSD",
    "BCHUSD",
    "XLMUSD",
    "XMRUSD",
    "ALGOUSD",
]


DATASETS = [
    dict(horizon=30,  save_path="data/dataset_h15_dz.parquet"),

]
for d in DATASETS:
    print("=" * 50)
    print(f"Building h{d['horizon']}_dz dataset...")
    print("=" * 50)
    save_path = "/home/severin/algo_trading/dataset.parquet"
    build_dataset(
        symbols=SYMBOLS,
        horizon=d["horizon"],
        label_mode="fixed_horizon",
        save_path=save_path,
    )
    print(f"Adding swing labels...")
    add_swing_labels(save_path)
    print(f"Done: {d['save_path']}\n")

print("All datasets built.")
