"""
Preprocessing step.
Drops leakage and constant columns, one-hot encodes goose.appid,
and aligns train/test columns so both have the same structure.
"""

import pandas as pd

train_df = pd.read_csv("../data/merged/train_data_merged.csv")
test_df = pd.read_csv("../data/merged/test_data_merged.csv")


# Drop leakage and constant columns
cols_to_drop = [
    "frame.number", "target",
    "goose.goosePdu_element", "goose.test",
    "goose.confRev", "goose.ndsCom", "eth.type_0x000088b8",
]

print("Dropping leakage and constant columns:")
train_df = train_df.drop(columns=cols_to_drop)
test_df = test_df.drop(columns=cols_to_drop)

print("Columns dropped:", cols_to_drop)
print("New train shape:", train_df.shape)
print("New test shape:", test_df.shape)


# One-hot encode goose.appid
print("\nOne-hot encoding goose.appid:")
train_df = pd.get_dummies(train_df, columns=["goose.appid"], prefix="goose.appid")
test_df = pd.get_dummies(test_df, columns=["goose.appid"], prefix="goose.appid")

print("New train shape:", train_df.shape)
print("New test shape:", test_df.shape)


# Align train/test columns in case one-hot created a mismatch
print("\nAligning train/test columns:")
train_cols = set(train_df.columns)
test_cols = set(test_df.columns)

missing_in_test = train_cols - test_cols
missing_in_train = test_cols - train_cols

print("Missing in test but not in train:", missing_in_test)
print("Missing in train but not in test:", missing_in_train)

for col in missing_in_test:
    if col != "attack_type":
        test_df[col] = 0

for col in missing_in_train:
    if col != "attack_type":
        train_df[col] = 0

test_df = test_df[train_df.columns]

print("\nFinal aligned shapes:")
print("Train:", train_df.shape)
print("Test:", test_df.shape)


# Save intermediate result for the next stage
train_df.to_csv("../data/merged/train_data_preprocessed.csv", index=False)
test_df.to_csv("../data/merged/test_data_preprocessed.csv", index=False)
print("\nPreprocessed data saved for feature selection stage.")
