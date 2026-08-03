"""
Exploratory data analysis on the preprocessed data.
Covers descriptive statistics, correlation with attack_type,
outlier check on engineered features, a check for whether
device identity columns are experiment artifacts, and
supporting visualizations.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Paths relative to this script's own location, works regardless of
# which folder you run the script from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "merged", "train_data_preprocessed.csv")
eda_folder = os.path.join(SCRIPT_DIR, "..", "reports", "EDA")

train_df = pd.read_csv(DATA_PATH)

os.makedirs(eda_folder, exist_ok=True)
print("Saving EDA plots to:", os.path.abspath(eda_folder))


# Basic statistics for numeric columns
print("Descriptive statistics (numeric columns):")
print(train_df.describe())

# Attack type distribution
print("\nAttack type distribution:")
print(train_df["attack_type"].value_counts())


# Correlation check, attack_type encoded temporarily for inspection only
le = LabelEncoder()
temp_encoded = le.fit_transform(train_df["attack_type"])

numeric_df = train_df.select_dtypes(include=["int64", "float64", "bool"]).copy()
numeric_df["attack_type_encoded"] = temp_encoded

correlations = numeric_df.corr()["attack_type_encoded"].sort_values(ascending=False)
print("\nCorrelation with attack_type:")
print(correlations)


# Outlier check on key engineered features
key_features = ["st_dif", "sq_dif", "goose_compr_dif", "timestamp_dif"]
print("\nOutlier check for key features:")
print(train_df[key_features].describe())


# Check whether device identity columns are experiment artifacts
# rather than real predictive signal
device_related_cols = [
    col for col in train_df.columns
    if any(key in col for key in ["appid", "eth.dst", "eth.src", "gocbRef", "datSet", "goID"])
]

print("\nDevice-related columns found:")
print(device_related_cols)

print("\nUnique device-column combinations per attack_type:")
for attack in train_df["attack_type"].unique():
    subset = train_df[train_df["attack_type"] == attack][device_related_cols]
    unique_combinations = subset.drop_duplicates().shape[0]
    total_rows = subset.shape[0]
    print(f"{attack}: {unique_combinations} unique combination(s) out of {total_rows} rows")

print("\nDoes each device-column combination map to a single attack_type:")
combo_to_attacks = train_df.groupby(device_related_cols)["attack_type"].nunique()
print("Combinations mapping to more than 1 attack_type:", (combo_to_attacks > 1).sum())
print("Total unique combinations:", combo_to_attacks.shape[0])


# Attack type distribution, bar chart
plt.figure(figsize=(8, 5))
train_df["attack_type"].value_counts().plot(kind="bar", color="skyblue")
plt.xlabel("Attack Type")
plt.ylabel("Count")
plt.title("Distribution of Attack Types (Training Data)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(eda_folder, "attack_type_distribution.png"), dpi=150)
plt.show()


# Correlation heatmap, top features with attack_type
corr_with_target = numeric_df.corr()["attack_type_encoded"].sort_values(ascending=False)
top_features = corr_with_target[1:11].index  # exclude the target itself

plt.figure(figsize=(8, 8))
sns.heatmap(
    numeric_df[top_features.tolist() + ["attack_type_encoded"]].corr()[["attack_type_encoded"]].sort_values(
        by="attack_type_encoded", ascending=False
    ),
    annot=True, cmap="coolwarm", center=0,
)
plt.title("Top Features Correlation with Attack Type")
plt.tight_layout()
plt.savefig(os.path.join(eda_folder, "correlation_heatmap.png"), dpi=150)
plt.show()


# Distribution of goose.stNum and goose.sqNum, strongest linear features
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(data=train_df, x="goose.stNum", hue="attack_type", bins=50, ax=axes[0])
axes[0].set_title("Distribution of goose.stNum by Attack Type")

sns.histplot(data=train_df, x="goose.sqNum", hue="attack_type", bins=50, ax=axes[1])
axes[1].set_title("Distribution of goose.sqNum by Attack Type")

plt.tight_layout()
plt.savefig(os.path.join(eda_folder, "stnum_sqnum_distribution.png"), dpi=150)
plt.show()


# Boxplots of key engineered features by attack_type
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, feature in enumerate(key_features):
    sns.boxplot(data=train_df, x="attack_type", y=feature, ax=axes[i])
    axes[i].set_title(f"{feature} by Attack Type")
    axes[i].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(eda_folder, "engineered_features_boxplots.png"), dpi=150)
plt.show()

print(f"\nAll EDA plots saved to: {eda_folder}/")
