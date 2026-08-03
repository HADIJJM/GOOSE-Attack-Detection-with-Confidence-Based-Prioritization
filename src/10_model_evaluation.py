"""
Final model evaluation.

Loads the saved model and test data, computes accuracy, log loss,
classification report, and confusion matrix, and saves everything
as a text summary plus supporting visualizations under
reports/model_evaluation. Also exports a small batch of real
test examples that can be uploaded to the app's Batch Upload tab
for a quick manual check against known true labels.
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, log_loss
from sklearn.preprocessing import LabelBinarizer

report_folder = "../reports/model_evaluation"
os.makedirs(report_folder, exist_ok=True)


# Load model and test data
loaded_model = joblib.load("../models/random_forest_final.pkl")

exclude_cols = ["attack_type", "session_id", "row_order"]
test_df = pd.read_csv("../data/clean/test_data_clean.csv")

X_test = test_df.drop(columns=exclude_cols)
y_test = test_df["attack_type"]


# Text metrics: classification report and confusion matrix
test_predictions_final = loaded_model.predict(X_test)
test_probabilities_final = loaded_model.predict_proba(X_test)

report_text = classification_report(y_test, test_predictions_final)
cm = confusion_matrix(y_test, test_predictions_final)
acc = accuracy_score(y_test, test_predictions_final)
logloss_value = log_loss(y_test, test_probabilities_final)

metrics_summary = f"""
FINAL MODEL EVALUATION - Random Forest (GOOSE Attack Classification)
=======================================================================

Test Accuracy: {acc:.4f}
Log Loss: {logloss_value:.4f}

Classification Report:
{report_text}

Confusion Matrix:
{cm}
"""

with open(os.path.join(report_folder, "model_evaluation_summary.txt"), "w") as f:
    f.write(metrics_summary)

print(metrics_summary)
print(f"Saved to: {report_folder}/model_evaluation_summary.txt")


# Confusion matrix heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=loaded_model.classes_, yticklabels=loaded_model.classes_,
)
plt.title("Confusion Matrix - Final Random Forest Model (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(report_folder, "confusion_matrix.png"), dpi=150)
plt.show()


# Feature importance
feature_importance = pd.Series(
    loaded_model.feature_importances_, index=X_test.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 8))
feature_importance.head(15).plot(kind="barh")
plt.title("Top 15 Feature Importances - Final Model")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(report_folder, "feature_importance.png"), dpi=150)
plt.show()


# Per-class log loss, shows which attack types the model is
# confidently wrong about, not just how often it is wrong
lb = LabelBinarizer()
y_test_binarized = lb.fit_transform(y_test)
epsilon = 1e-15
probs_clipped = np.clip(test_probabilities_final, epsilon, 1 - epsilon)
per_sample_logloss = -np.sum(y_test_binarized * np.log(probs_clipped), axis=1)

logloss_df = pd.DataFrame({"attack_type": y_test.values, "log_loss": per_sample_logloss})
avg_logloss_per_class = logloss_df.groupby("attack_type")["log_loss"].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
avg_logloss_per_class.plot(kind="bar", color="indianred")
plt.title("Average Log Loss per Attack Type")
plt.ylabel("Log Loss")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(report_folder, "logloss_per_class.png"), dpi=150)
plt.show()

print(f"All visualizations saved to: {report_folder}/")


# Export a small batch of real test examples for manual checks in the app
sample_rows = X_test.copy()
sample_rows["true_label"] = y_test.values

examples = sample_rows.groupby("true_label", group_keys=False).apply(
    lambda x: x.sample(3, random_state=42)
)

examples_to_export = examples.drop(columns=["true_label"])
examples_to_export.to_csv(os.path.join(report_folder, "real_examples_batch.csv"), index=False)

print("\nTrue labels for the exported examples, in row order:")
print(examples[["true_label"]])
print(
    f"\nSaved to: {report_folder}/real_examples_batch.csv. "
    "Upload this file to the app's Batch Upload tab and compare predictions to the true labels above."
)
