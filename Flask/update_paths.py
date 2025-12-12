import pickle
import numpy as np
import os

# --- CONFIGURATION ---
# The original path prefix saved in your pickle files (e.g., Colab mount point)
OLD_PREFIX = "/content/drive/MyDrive/Code/COSC680/Datasets/oxford-102-flowers-dataset"

# The new, correct local Windows path prefix
NEW_PREFIX = "E:\\PhD\\Fall 2025\\COSC 680\\Final\\Datasets\\_archive\\oxford-102-flowers-dataset" 

FILES_TO_FIX = ["cnn_features.pkl", "ae_features.pkl"]

# 1. Function to update a list of paths
def update_paths(path_list, old, new):
    return [p.replace(old, new) for p in path_list]

# 2. Iterate and fix each file
for filename in FILES_TO_FIX:
    INPUT_FILENAME = filename
    OUTPUT_FILENAME = filename.replace(".pkl", "_local_fixed.pkl")

    try:
        with open(INPUT_FILENAME, "rb") as f:
            db = pickle.load(f)
    except FileNotFoundError:
        print(f"ERROR: {INPUT_FILENAME} not found. Skipping.")
        continue
    except Exception as e:
        print(f"Error loading {INPUT_FILENAME}: {e}")
        continue

    # Update paths in the dictionary (assuming the path keys are 'train_paths' and 'query_paths')
    print(f"Updating paths in {INPUT_FILENAME}...")
    if "train_paths" in db:
        db["train_paths"] = update_paths(db["train_paths"], OLD_PREFIX, NEW_PREFIX)
    if "query_paths" in db:
        db["query_paths"] = update_paths(db["query_paths"], OLD_PREFIX, NEW_PREFIX)

    # Save the modified database file
    with open(OUTPUT_FILENAME, "wb") as f:
        pickle.dump(db, f)

    print(f"SUCCESS! Saved fixed database to: {OUTPUT_FILENAME}\n")

print("Path updating complete.")