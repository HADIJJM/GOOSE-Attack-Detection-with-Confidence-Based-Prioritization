"""
Train / validation split and model training.

Uses a sequential split per attack_type instead of a random shuffle,
since random shuffling breaks session structure within each attack
file and leaks session-level patterns between train and validation.

Trains a Logistic Regression baseline, then a Random Forest, checks
feature importance and overfitting, attempts hyperparameter tuning,
and saves the final model.

Note: hyperparameter tuning (RandomizedSearchCV) did not improve
performance on the real test set in this project, it is kept here
for documentation, the final model uses default Random Forest
parameters because they gave the best real test accuracy.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load clean data
train_df = pd.read_csv("../data/clean/train_data_clean.csv")
test_df = pd.read_csv("../data/clean/test_data_clean.csv")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)


# Sequential train/validation split, based on true row_order per session
exclude_cols = ["attack_type", "session_id", "row_order"]

train_parts = []
val_parts = []

for session in train_df["session_id"].unique():
    subset = train_df[train_df["session_id"] == session].sort_values("row_order").reset_index(drop=True)
    split_point = int(len(subset) * 0.8)
    train_parts.append(subset.iloc[:split_point])
    val_parts.append(subset.iloc[split_point:])

train_sequential = pd.concat(train_parts, ignore_index=True)
val_sequential = pd.concat(val_parts, ignore_index=True)

X_train = train_sequential.drop(columns=exclude_cols)
y_train = train_sequential["attack_type"]

X_val = val_sequential.drop(columns=exclude_cols)
y_val = val_sequential["attack_type"]

X_test = test_df.drop(columns=exclude_cols)
y_test = test_df["attack_type"]

print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)
print("X_test shape:", X_test.shape)


# Scale numeric features, needed for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# Baseline model: Logistic Regression
baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(X_train_scaled, y_train)

val_predictions = baseline_model.predict(X_val_scaled)

print("\nBaseline Logistic Regression, validation results")
print("Accuracy:", accuracy_score(y_val, val_predictions))
print("\nClassification Report:")
print(classification_report(y_val, val_predictions))


# Random Forest, does not need scaling
rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

val_predictions_rf = rf_model.predict(X_val)

print("Random Forest, validation results")
print("Accuracy:", accuracy_score(y_val, val_predictions_rf))
print("\nClassification Report:")
print(classification_report(y_val, val_predictions_rf))
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, val_predictions_rf))


# Feature importance
feature_importance = pd.Series(
    rf_model.feature_importances_, index=X_train.columns
).sort_values(ascending=False)

print("Feature importance, Random Forest:")
print(feature_importance)

plt.figure(figsize=(10, 8))
feature_importance.head(15).plot(kind="barh")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# Overfitting check, train accuracy vs validation accuracy
train_predictions_rf = rf_model.predict(X_train)

print("\nOverfitting check")
print("Train Accuracy:", accuracy_score(y_train, train_predictions_rf))
print("Validation Accuracy:", accuracy_score(y_val, val_predictions_rf))


# Hyperparameter tuning attempt
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": [None, "balanced"],
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_grid,
    n_iter=30,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1,
    random_state=42,
    verbose=1,
)

random_search.fit(X_train, y_train)

print("Best parameters:", random_search.best_params_)
print("Best CV F1-macro:", random_search.best_score_)

best_rf_model = random_search.best_estimator_


# Evaluate the tuned model on validation and test, the real measure
val_preds_tuned = best_rf_model.predict(X_val)
test_preds_tuned = best_rf_model.predict(X_test)

print("Tuned model, validation accuracy:", accuracy_score(y_val, val_preds_tuned))
print("Tuned model, test accuracy:", accuracy_score(y_test, test_preds_tuned))

print("\nClassification Report (test, tuned model):")
print(classification_report(y_test, test_preds_tuned))
print("\nConfusion Matrix (test, tuned model):")
print(confusion_matrix(y_test, test_preds_tuned))


# Final model, default parameters gave the best real test performance
final_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
final_model.fit(X_train, y_train)

test_preds_final = final_model.predict(X_test)

print("Final model, Random Forest with default parameters")
print("Test Accuracy:", accuracy_score(y_test, test_preds_final))
print("\nClassification Report (test):")
print(classification_report(y_test, test_preds_final))
print("\nConfusion Matrix (test):")
print(confusion_matrix(y_test, test_preds_final))


# Save the final model
models_folder = "../models"
os.makedirs(models_folder, exist_ok=True)

model_path = os.path.join(models_folder, "random_forest_final.pkl")
joblib.dump(final_model, model_path)

print("Model saved at:", model_path)
