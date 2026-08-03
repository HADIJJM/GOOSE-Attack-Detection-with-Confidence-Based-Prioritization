"""
Problem: GOOSE messages in IEC 61850 substations are vulnerable to
cyberattacks (replay, message injection, masquerade, high-rate poisoning)
due to lack of native encryption/authentication over Ethernet (Layer 2).

Goal: Build a two-stage ML pipeline
  Stage 1 - Classify traffic into attack_type (replay/injection/masquerade/poisoning)
  Stage 2 - Provide a confidence-based priority score for detected attacks

This script loads the raw per-attack CSV files, merges them into a
single training set and a single test set, and saves the result for
the next stage.
"""

import pandas as pd
import os

print("Importing libraries done.")
print("-" * 30)


# File paths
BASE_PATH = r"data/preprocessed_csv_files"
TRAIN_PATH = os.path.join(BASE_PATH, "train_folder")
TEST_PATH = os.path.join(BASE_PATH, "test_folder")

print("Base path:", BASE_PATH)
print("Train path:", TRAIN_PATH)
print("Test path:", TEST_PATH)
print("-" * 30)


# List of raw files per attack type
train_files = [
    "masquerade_train.csv",
    "message_injection_train.csv",
    "poisoning_train.csv",
    "replay_train.csv",
]

test_files = [
    "masquerade_test.csv",
    "message_injection_test.csv",
    "poisoning_test.csv",
    "replay_test.csv",
]


def check_files_exist(data_type, file_list, folder_path):
    """Checks whether each file in file_list exists inside folder_path."""
    print(f"\n{data_type} files:")
    for file in file_list:
        file_path = os.path.join(folder_path, file)
        status = "EXISTS" if os.path.exists(file_path) else "NOT FOUND"
        print(f"  {file} - {status}")


check_files_exist("Training", train_files, TRAIN_PATH)
check_files_exist("Testing", test_files, TEST_PATH)


def load_and_merge(file_list, folder_path, suffix):
    """
    Loads each CSV in file_list and adds:
      - attack_type: derived from the filename
      - session_id: same as attack_type, marks which capture session a row belongs to
      - row_order: original row position within that session (true temporal order)
    Then merges everything into one DataFrame.
    """
    dfs = []
    for file in file_list:
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path)

        attack_type = file.replace(suffix, "")
        df["attack_type"] = attack_type
        df["session_id"] = attack_type
        df["row_order"] = range(len(df))

        dfs.append(df)
        print(f"Loaded: {file} | shape: {df.shape} | Attack: {attack_type}")

    merged_df = pd.concat(dfs, ignore_index=True)
    return merged_df


print("\nLoading training data...")
train_df = load_and_merge(train_files, TRAIN_PATH, "_train.csv")
print(f"\nTraining data shape: {train_df.shape}")

print("\nLoading test data...")
test_df = load_and_merge(test_files, TEST_PATH, "_test.csv")
print(f"\nTest data shape: {test_df.shape}")


# Save merged data for the next stage
merged_folder = "../data/merged"
os.makedirs(merged_folder, exist_ok=True)

train_out_path = os.path.join(merged_folder, "train_data_merged.csv")
test_out_path = os.path.join(merged_folder, "test_data_merged.csv")

train_df.to_csv(train_out_path, index=False)
test_df.to_csv(test_out_path, index=False)

print(f"\nData saved in: {merged_folder}")
print(f"  - train_data_merged.csv ({train_df.shape[0]:,} rows)")
print(f"  - test_data_merged.csv ({test_df.shape[0]:,} rows)")
