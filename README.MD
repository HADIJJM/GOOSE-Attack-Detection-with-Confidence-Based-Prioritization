# GOOSE Attack Detection with Confidence-Based Prioritization

Machine learning pipeline for detecting cyberattacks on GOOSE (Generic Object Oriented
Substation Event) messages in IEC 61850 digital substations, with a confidence-based
priority score to support control room decision-making.

## Problem

GOOSE messages are the backbone of protection systems in electrical substations built
on the IEC 61850 standard. These messages are sent directly over Ethernet (Layer 2)
without native encryption or authentication, and rely on broadcast/multicast, making
them a target for attacks such as replay, message injection, identity spoofing
(masquerade), and high-rate flooding (poisoning). An attacker with access to the
substation network can manipulate protection commands, leading to real power outages,
as seen in the Industroyer attack on Ukraine's power grid in 2016.

## Solution

A two-stage pipeline:

1. **Classification** - a Random Forest model classifies GOOSE traffic into one of
   four attack types: `replay`, `message_injection`, `masquerade`, `poisoning`.
2. **Priority scoring** - instead of a separate regression model, the classifier's
   own prediction probability is used as a confidence score, which is mapped to a
   priority level (high / medium / low confidence) for the operator.

## Dataset

Simulated GOOSE network traffic collected from an IEC 61850 digital substation
testbed using real-time simulation (RTDS) and a physical SEL-421 IED. Attacks were
generated with the `libiec61850` library. Dataset by Johnatan Alves de Oliveira
(Military Institute of Engineering, Brazil).

## Results

| Model | Test Accuracy |
|---|---|
| Logistic Regression (baseline) | 77.0% |
| XGBoost | 75.5% |
| **Random Forest (final model)** | **83.6%** |

Per-class performance (final model, test set):

| Attack Type | Precision | Recall | F1-score |
|---|---|---|---|
| masquerade | 0.89 | 0.84 | 0.86 |
| message_injection | 0.83 | 0.68 | 0.75 |
| poisoning | 0.81 | 0.97 | 0.88 |
| replay | 0.83 | 0.89 | 0.86 |

Confidence as a reliability signal: average model confidence is 83.5% on correct
predictions versus 67.3% on incorrect ones, an 16-point gap that supports using
confidence as a practical priority indicator.

## Key findings and challenges

This project involved several rounds of debugging data leakage and failed
improvement attempts, documented here rather than hidden, since they were central
to reaching a trustworthy result:

- **`frame.time` leakage**: this column showed an unrealistic correlation of -0.955
  with the target. It reflected the capture session timestamp, not attack behavior,
  and was dropped.
- **Multicollinearity**: 45 pairs of columns had a correlation of exactly 1.0
  (device identity encoded redundantly across `appid`, `eth.dst`, `gocbRef`, `datSet`,
  `goID`). Only `goose.appid` was kept.
- **Split-level leakage**: a standard random train/validation split leaked
  session-level patterns, giving a misleadingly high validation accuracy (96-98%)
  versus a much lower real test accuracy (85%). Fixed with a sequential split that
  respects session structure.
- **XGBoost exploited the leakage more, not less**: on the same flawed split, XGBoost
  reached 98% validation accuracy but only 75.5% on the real test set, a larger gap
  than Random Forest. It was dropped in favor of the simpler, more robust model.
- **Hyperparameter tuning did not help**: both GridSearchCV and RandomizedSearchCV
  returned parameters that performed worse on the real test set, because their
  internal cross-validation suffered from the same session leakage. Default Random
  Forest parameters were kept as the final model.
- **Four engineered features were tried and did not provide a net improvement**
  (`msg_rate`, `sqnum_reset_violation`, `sqnum_stnum_ratio`, `timing_regularity`),
  confirming a structural limit in how distinguishable `message_injection`,
  `masquerade`, and `replay` are from each other using row-level features alone.
- **A synthetic severity regression target failed**: built from `stNum`/`sqNum`/`t`
  z-scores, it produced a negative R² once the source columns were excluded from the
  features (to avoid leakage), showing no independent predictive signal. Replaced
  with the confidence-based priority approach described above.

## Project structure

```
project/
├── app.py                          # Streamlit app for interactive predictions
├── requirements.txt
├── notebooks/
│   └── Draft_final.ipynb           # Full exploratory notebook, including failed attempts
├── src/
│   ├── 01_load_and_merge.py        # Load raw per-attack CSV files and merge them
│   ├── 02_data_understanding.py    # Structure, missing values, constant columns
│   ├── 03_preprocessing.py         # Drop leakage/constant columns, one-hot encode
│   ├── 04_eda.py                   # Statistics, correlation, visualizations
│   ├── 05_remove_leakage.py        # Remove frame.time after EDA discovery
│   ├── 06_feature_selection.py     # Remove redundant duplicate columns
│   ├── 07_train_model.py           # Sequential split, train and tune models, save best
│   ├── 08_confidence_scoring.py    # Confidence-based priority scoring
│   ├── 09_load_and_test_examples.py# Load saved model, run example predictions
│   └── 10_model_evaluation.py      # Text and visual evaluation report
├── models/
│   └── random_forest_final.pkl
├── data/
│   ├── preprocessed_csv_files/     # Original per-attack train/test CSV files
│   ├── merged/                     # Merged raw data
│   └── clean/                      # Final cleaned data used for training
└── reports/
    └── model_evaluation/           # Saved metrics summary and evaluation plots
```

## Running the pipeline

```bash
python src/01_load_and_merge.py
python src/02_data_understanding.py
python src/03_preprocessing.py
python src/04_eda.py
python src/05_remove_leakage.py
python src/06_feature_selection.py
python src/07_train_model.py
python src/08_confidence_scoring.py
python src/09_load_and_test_examples.py
python src/10_model_evaluation.py
```

## Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app supports single-message prediction with dropdowns for device identity fields,
and batch prediction via CSV upload with a confidence-based priority label for each row.

## Limitations

- The model relies heavily on three protocol fields (`goose.t`, `goose.stNum`,
  `goose.sqNum`), which together account for roughly 80% of feature importance.
  `poisoning` is well separated from the other three attack types due to its
  distinct flooding behavior, while `message_injection`, `masquerade`, and `replay`
  remain difficult to fully separate at the row level.
- This is a proof-of-concept trained on a simulated testbed dataset, not live
  production substation traffic. Validation against real-world traffic and
  compliance with IEC 62351 security testing standards would be required before
  operational deployment.

## Citation
Dataset: Provided by Johnatan Alves de Oliveira, Military Institute of Engineering (IME), Brazil.

Link: [Kaggle - Network Traffic Dataset IEC 61850 Cyber Attacks](https://www.kaggle.com/datasets/johnatandeoliveira/network-traffic-dataset-iec-61850-cyber-attacks)
