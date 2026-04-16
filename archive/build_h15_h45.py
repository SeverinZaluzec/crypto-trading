from dataset import build_dataset

# print("=" * 50)
# print("Building h15_dz dataset...")
# print("=" * 50)
# build_dataset(
#     horizon=15,
#     label_mode="fixed_horizon",
#     save_path="/home/severin/algo_trading/data/dataset_h15_dz.parquet",
#     start_date="2025-01-01",
# )

print("=" * 50)
print("Building h45_dz dataset...")
print("=" * 50)
build_dataset(
    horizon=45,
    label_mode="fixed_horizon",
    save_path="/home/severin/algo_trading/data/dataset_h45_dz.parquet",
    start_date="2025-01-01",
)

print("Done.")
