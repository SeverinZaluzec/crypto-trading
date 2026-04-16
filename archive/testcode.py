from dataset import build_dataset

build_dataset(
    horizon=30,
    label_mode="fixed_horizon",
    save_path="/home/severin/algo_trading/data/dataset_swing_label_h30_dz.parquet",
    start_date="2021-01-01",
)

# # build_dataset(
# #     label_mode="ema_segment",
# #     ema_period=30,
# #     save_path="/home/severin/algo_trading/dataset_ema30.parquet",
# # )
# from dataset import build_dataset
# import gc

# for period in [15,30,45,60]:
#     print(f"\nBuilding ema_period={period}...")
#     build_dataset(
#         label_mode="fixed_horizon",
#         ema_period=period,
#         save_path=f"/home/severin/algo_trading/dataset_swing_label_{period}.parquet",
#     )
#     collected = gc.collect()
#     print(f"Garbage collector: Collected {collected} objects.")