"""
Data Preprocessing (continued).

We return to preprocessing here because EDA showed that frame.time is
a leakage column. Its correlation with attack_type was almost -0.96,
which is not realistic. frame.time reflects the capture session the
row came from, not actual attack behavior. This was only discoverable
after exploring correlations, not during the first cleaning pass.
This back and forth between EDA and preprocessing is normal: EDA
findings can send you back to fix preprocessing.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

train_df = pd.read_csv("../data/merged/train_data_preprocessed.csv")
test_df = pd.read_csv("../data/merged/test_data_preprocessed.csv")


# Remove confirmed leakage column
train_df = train_df.drop(columns=["frame.time"])
test_df = test_df.drop(columns=["frame.time"])

print("frame.time dropped.")
print("New train shape:", train_df.shape)
print("New test shape:", test_df.shape)


# Re-check correlation after removal, confirms no more extreme leakage
le = LabelEncoder()
temp_encoded = le.fit_transform(train_df["attack_type"])

numeric_df = train_df.select_dtypes(include=["int64", "float64", "bool"]).copy()
numeric_df = numeric_df.drop(columns=["row_order"], errors="ignore")
numeric_df["attack_type_encoded"] = temp_encoded

correlations = numeric_df.corr()["attack_type_encoded"].sort_values(ascending=False)
print("\nCorrelation with attack_type after dropping frame.time:")
print(correlations)


# Save result for the feature selection stage
train_df.to_csv("../data/merged/train_data_preprocessed.csv", index=False)
test_df.to_csv("../data/merged/test_data_preprocessed.csv", index=False)
print("\nUpdated preprocessed data saved.")
