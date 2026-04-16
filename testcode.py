# import pandas as pd

# file_path = '/home/severin/algo_trading/data/2stage/h240_stage1_predictions.feather'

# try:
#     # Load the feather file into a pandas DataFrame
#     df = pd.read_feather(file_path)

#     # Print all column names
#     print("Columns in the DataFrame:")
#     for col in df.columns:
#         print(f"- {col}")

#     # Optionally, print the DataFrame info including dtypes
#     print("\nDataFrame Info:")
#     df.info()

# except FileNotFoundError:
#     print(f"Error: The file '{file_path}' was not found.")
# except Exception as e:
#     print(f"An error occurred: {e}")

import gc

collected_objects_count = gc.collect()
print(f"Garbage collector ran. Collected {collected_objects_count} objects.")
