"""
Model loading and example predictions.

Loads the saved Random Forest model from disk and runs it on a
few sample rows from the test set, printing the true label next
to the predicted label, confidence, and priority for each one.
Useful as a quick sanity check that the saved model works as
expected before building anything on top of it.
"""

import numpy as np
import pandas as pd
import joblib

# Load the saved model
loaded_model = joblib.load(r"../models/random_forest_final.pkl")
print("Model loaded successfully.")
print(type(loaded_model))


# Load test data, same feature columns used during training
exclude_cols = ["attack_type", "session_id", "row_order"]
test_df = pd.read_csv("../data/clean/test_data_clean.csv")

X_test = test_df.drop(columns=exclude_cols)
y_test = test_df["attack_type"]


def classify_and_prioritize(model, x_row):
    """Returns the predicted attack type, confidence percentage,
    and a priority label based on the confidence level."""
    prediction = model.predict(x_row)[0]
    probabilities = model.predict_proba(x_row)[0]
    confidence = np.max(probabilities) * 100

    if confidence >= 85:
        priority = "High confidence   | ACT IMMEDIATELY"
    elif confidence >= 70:
        priority = "Medium confidence | REVIEW RECOMMENDED"
    else:
        priority = "Low confidence    | MANUAL REVIEW REQUIRED"

    return {
        "attack_type": prediction,
        "confidence": round(confidence, 1),
        "priority": priority,
    }


# Try a few example rows from the test set
print("\nExample predictions on test samples:\n")
for i in [0, 100, 500, 1000, 5000]:
    sample = X_test.iloc[[i]]
    true_label = y_test.iloc[i]
    result = classify_and_prioritize(loaded_model, sample)
    print(
        f"Row {i} | True: {true_label} | Predicted: {result['attack_type']} "
        f"| Confidence: {result['confidence']}% | {result['priority']}"
    )
