"""
Stage 2, confidence-based priority score.

Instead of training a separate regression model for a synthetic
severity score, this stage derives a confidence score directly from
the trained Random Forest classifier's predicted probabilities.
This avoids designing a target that risks leakage or lacks
independent predictive signal, which is what happened when a
manual severity formula was tried and failed during development.
"""

import numpy as np
import pandas as pd
import joblib

final_model = joblib.load("../models/random_forest_final.pkl")

exclude_cols = ["attack_type", "session_id", "row_order"]
test_df = pd.read_csv("../data/clean/test_data_clean.csv")

X_test = test_df.drop(columns=exclude_cols)
y_test = test_df["attack_type"]


# Get predicted probabilities for each class
test_probabilities = final_model.predict_proba(X_test)

# Confidence is the probability of the predicted (winning) class
confidence_scores = np.max(test_probabilities, axis=1)
confidence_scores_scaled = confidence_scores * 100

results_df = pd.DataFrame({
    "true_attack_type": y_test.values,
    "predicted_attack_type": final_model.predict(X_test),
    "confidence_score": confidence_scores_scaled,
})

print("Confidence score summary, test set:")
print(results_df["confidence_score"].describe())

print("\nConfidence score by predicted attack type:")
print(results_df.groupby("predicted_attack_type")["confidence_score"].agg(["mean", "std", "min", "max"]))


# Check whether confidence is a reliable signal, compare correct vs incorrect predictions
results_df["is_correct"] = results_df["true_attack_type"] == results_df["predicted_attack_type"]

print("\nAverage confidence when prediction is correct vs incorrect:")
print(results_df.groupby("is_correct")["confidence_score"].mean())


def classify_and_prioritize(model, X_row):
    """Returns the predicted attack type, confidence percentage,
    and a priority label based on the confidence level."""
    prediction = model.predict(X_row)[0]
    probabilities = model.predict_proba(X_row)[0]
    confidence = float(np.max(probabilities) * 100)

    if confidence >= 85:
        priority = "High confidence - act immediately"
    elif confidence >= 70:
        priority = "Medium confidence - review recommended"
    else:
        priority = "Low confidence - manual review required"

    return {
        "attack_type": prediction,
        "confidence": round(confidence, 1),
        "priority": priority,
    }


# Example usage on one test row
sample = X_test.iloc[[0]]
result = classify_and_prioritize(final_model, sample)
print("\nExample prediction:")
print(result)
