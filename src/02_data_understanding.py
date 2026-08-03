"""
Loads the merged data and reports basic structure info:
column types, attack type distribution, missing values,
constant columns, duplicate rows, and unique values for
goose.appid and the undocumented target column.
"""

import pandas as pd

train_df = pd.read_csv("../data/merged/train_data_merged.csv")
test_df = pd.read_csv("../data/merged/test_data_merged.csv")

# Structure and types
print("Structure:")
train_df.info()

# Attack type distribution
print("\nAttack type distribution:")
print(train_df["attack_type"].value_counts())

# Missing values
print("\nMissing values:")
missing_train = train_df.isnull().sum()
print(missing_train[missing_train > 0])

# Constant columns (zero variance, no predictive value)
print("\nConstant columns:")
constant_cols = [col for col in train_df.columns if train_df[col].nunique(dropna=False) <= 1]
print(constant_cols)

# Duplicate rows
print("\nDuplicates:")
print(train_df.duplicated().sum())

# goose.appid values (used later for one-hot encoding)
print("\ngoose.appid unique values:")
print(train_df["goose.appid"].value_counts())

# target column: undocumented, not the same as attack_type, dropped later
print("\ntarget column unique values:")
print(train_df["target"].value_counts())
