"""
Feature selection.
Removes columns that are perfectly correlated duplicates of
goose.appid (same device identity encoded multiple times),
removes goose.length (a fixed offset of frame.len), and
saves the final clean dataset used for training.
"""

import os
import pandas as pd

train_df = pd.read_csv("../data/merged/train_data_preprocessed.csv")
test_df = pd.read_csv("../data/merged/test_data_preprocessed.csv")


# Check for perfectly correlated (duplicate-signal) one-hot columns
one_hot_cols = [
    col for col in train_df.columns
    if any(key in col for key in ["appid", "eth.dst", "eth.src", "gocbRef", "datSet", "goID"])
]

corr_matrix = train_df[one_hot_cols].corr().abs()

redundant_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        if corr_matrix.iloc[i, j] == 1.0:
            redundant_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))

print("Perfectly redundant column pairs (correlation = 1.0):")
for pair in redundant_pairs:
    print(pair)
print(f"\nTotal redundant pairs found: {len(redundant_pairs)}")


# Remove redundant device identity columns, keep goose.appid_* only
cols_to_remove_redundant = [
    # eth.dst columns, duplicate of appid
    "eth.dst_01:0c:cd:01:00:10", "eth.dst_01:0c:cd:01:00:11",
    "eth.dst_01:0c:cd:01:00:12", "eth.dst_01:0c:cd:01:00:13",
    "eth.dst_01:0c:cd:01:00:14", "eth.dst_01:0c:cd:01:00:15",

    # gocbRef columns, duplicate of appid
    "goose.gocbRef_SEL_421_distCFG/LLN0$GO$CB_disj1",
    "goose.gocbRef_SEL_421_distCFG/LLN0$GO$CB_prot",
    "goose.gocbRef_ied_disjuntor2ied_disjuntor2/LLN0$GO$disjuntor2_CB",
    "goose.gocbRef_ied_disjuntoried_disjuntor1/LLN0$GO$DISJ_cb",
    "goose.gocbRef_ied_protecaoPROT/LLN0$GO$prot_cb",
    "goose.gocbRef_ied_protecaoPROT/LLN0$GO$trip2_dataset",

    # datSet columns, duplicate of appid
    "goose.datSet_SEL_421_distCFG/LLN0$dataset_disj",
    "goose.datSet_SEL_421_distCFG/LLN0$dataset_pott",
    "goose.datSet_ied_disjuntor2ied_disjuntor2/LLN0$disjuntor2_dataset",
    "goose.datSet_ied_disjuntoried_disjuntor1/LLN0$disjuntor1_dataset",
    "goose.datSet_ied_protecaoPROT/LLN0$prot_dataset",
    "goose.datSet_ied_protecaoPROT/LLN0$trip2_dataset",

    # goID columns, duplicate of appid / eth.src
    "goose.goID_Prot_POTT", "goose.goID_Prot_disj1", "goose.goID_rtds",
]

train_df = train_df.drop(columns=cols_to_remove_redundant)
test_df = test_df.drop(columns=cols_to_remove_redundant)

print("\nRedundant columns removed:", len(cols_to_remove_redundant))
print("New train shape:", train_df.shape)
print("New test shape:", test_df.shape)


# Check frame.len vs goose.length redundancy
print("\nCorrelation between frame.len and goose.length:")
print(train_df[["frame.len", "goose.length"]].corr())

print("\nDifference check (frame.len - goose.length):")
print((train_df["frame.len"] - train_df["goose.length"]).value_counts())


# Drop goose.length, it is always frame.len minus a fixed offset
train_df = train_df.drop(columns=["goose.length"])
test_df = test_df.drop(columns=["goose.length"])

print("\ngoose.length dropped.")
print("New train shape:", train_df.shape)
print("New test shape:", test_df.shape)


# Safety check, confirm frame.time did not reappear
assert "frame.time" not in train_df.columns, "frame.time leakage column reappeared"
assert "frame.time" not in test_df.columns, "frame.time leakage column reappeared"
print("\nSafety check passed, frame.time is not present.")

print("\nFinal remaining columns:")
print(train_df.columns.tolist())


# Save cleaned data for the training stage
clean_folder = "../data/clean"
os.makedirs(clean_folder, exist_ok=True)

train_clean_path = os.path.join(clean_folder, "train_data_clean.csv")
test_clean_path = os.path.join(clean_folder, "test_data_clean.csv")

train_df.to_csv(train_clean_path, index=False)
test_df.to_csv(test_clean_path, index=False)

print("\nClean data saved in:", clean_folder)
print(f"  - train_data_clean.csv ({train_df.shape[0]:,} rows, {train_df.shape[1]} columns)")
print(f"  - test_data_clean.csv ({test_df.shape[0]:,} rows, {test_df.shape[1]} columns)")
