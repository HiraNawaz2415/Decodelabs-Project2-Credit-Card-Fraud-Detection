# Supervised Learning — Credit Card Fraud Detection Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-2C7BB6)
![Task](https://img.shields.io/badge/Task-Binary%20classification-red)

> End-to-end supervised-learning pipeline that detects fraudulent credit card transactions in a highly imbalanced dataset, using leakage-safe SMOTE, tuned Logistic Regression and Random Forest models, fraud-focused metrics, threshold analysis and a saved, reusable pipeline.

Built for the **DecodeLabs Data Science Industrial Training (Batch 2026) — Project 2: Supervised Learning, Credit Card Fraud Detection**.

---

## Table of Contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Pipeline Architecture](#pipeline-architecture)
4. [Key Features](#key-features)
5. [Results](#results)
6. [Data Analysis & Visualization](#-data-analysis--visualization)
7. [Repository Structure](#repository-structure)
8. [How to Run](#how-to-run)
9. [Tech Stack](#tech-stack)
10. [Design Decisions](#design-decisions)
11. [Limitations & Next Steps](#limitations--next-steps)
12. [Author](#author)

---

## Overview

Fraud is rare: fewer than 0.2 % of transactions are fraudulent. A model that labels everything "legitimate" is about 99.8 % accurate and catches nothing, so **accuracy is not used** in this project. Instead the work focuses on precision, recall, F1, ROC-AUC and PR-AUC, and on keeping every resampling step free of data leakage.

**Project requirements and how they are met**

| Requirement | Implementation |
|---|---|
| Load and understand the dataset | EDA with 8 figures: class balance, amount, time, correlations, PCA feature distributions |
| Handle imbalance with SMOTE | SMOTE inside an `imblearn.pipeline.Pipeline`, so it only touches training folds |
| Logistic Regression (scikit-learn) | Pipeline: `StandardScaler → SMOTE → LogisticRegression` |
| Random Forest (scikit-learn) | Pipeline: `SMOTE → RandomForestClassifier` |
| Hyperparameter tuning | `GridSearchCV` (LR) and `RandomizedSearchCV` (RF), stratified CV, scoring = average precision |
| Precision, Recall, ROC-AUC (no accuracy) | Plus F1, PR-AUC, confusion matrices and classification reports |
| Compare algorithms; explain FP / FN | Side-by-side tables and figures, business interpretation of both error types |
| Visualizations and conclusions | 18 high-resolution figures and a 19-page PDF report |

---

## Dataset

**Credit Card Fraud Detection** by the ULB Machine Learning Group: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>

| Item | Value |
|---|---|
| Transactions | 284,807 |
| Fraudulent / legitimate | 492 (0.1727 %) / 284,315 (99.8273 %) |
| Imbalance ratio | about 578 : 1 |
| Missing values | 0 |
| Exact duplicate rows | 1,081 (kept, to preserve the original data) |
| Time span | about 48 hours |

| Column | Meaning |
|---|---|
| `Time` | Seconds elapsed since the first transaction |
| `V1` – `V28` | Anonymised PCA components (original meaning is not disclosed) |
| `Amount` | Transaction amount |
| `Class` | Target: 0 = legitimate, 1 = fraud |

The raw file is **not committed** (size and licence). The notebook downloads it with `kagglehub` if `data/creditcard.csv` is missing (needs a Kaggle account and API token), or you can place the file there manually.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["creditcard.csv<br/>284,807 × 31"] --> M1

    subgraph M1["MODULE 1 · INPUT — understanding the data"]
        B["Load + inspect<br/>missing / duplicates"] --> C["EDA<br/>8 figures"]
        C --> D["Stratified 80:20 split<br/>random_state = 42"]
    end

    D --> M2
    subgraph M2["MODULE 2 · PROCESS — leakage-safe modelling"]
        E["Pipeline: Scaler → SMOTE → Logistic Regression"]
        F["Pipeline: SMOTE → Random Forest"]
        E --> G["GridSearchCV<br/>5-fold, average precision"]
        F --> H["RandomizedSearchCV<br/>3-fold, 30% tuning subsample"]
        H --> I["Refit best RF on full training set"]
    end

    G --> M3
    I --> M3
    subgraph M3["MODULE 3 · OUTPUT — evaluation & serving"]
        J["Test-set metrics<br/>P · R · F1 · ROC-AUC · PR-AUC"]
        J --> K["Threshold analysis<br/>out-of-fold, no test labels"]
        K --> L["Feature importance"]
        L --> N["Model choice + joblib export"]
    end
```

---

## Key Features

### 1. Leakage-safe resampling
SMOTE is placed **inside** `imblearn.pipeline.Pipeline`. During cross-validation it is fitted on each training fold only; validation folds and the test set are never resampled, and the scaler learns its statistics from training data only.

### 2. Hyperparameter tuning
| Model | Search | Parameters | CV |
|---|---|---|---|
| Logistic Regression | `GridSearchCV` (15 candidates) | `C`, `penalty` (L1/L2), `solver` (lbfgs / liblinear) | 5-fold stratified |
| Random Forest | `RandomizedSearchCV` (8 candidates) | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` | 3-fold stratified |

Scoring is **average precision**. To keep run time manageable, the Random Forest search runs on a stratified 30 % subsample of the **training** set; the best configuration is then refitted once on the full training set. The test set is never used during tuning.

### 3. Fraud-focused evaluation
Precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion matrices and classification reports, evaluated on a stratified, untouched test set (56,962 transactions, 98 frauds).

### 4. Threshold analysis without test leakage
Thresholds are chosen by maximising F1 on **out-of-fold predictions on the training set** (`cross_val_predict`, with SMOTE inside each fold) and then evaluated once on the test set.

### 5. Feature importance
Random Forest impurity-based importance with the top-10 chart. The features `V1–V28` are anonymised, so no real-world meaning is assigned to them.

### 6. Reusable saved pipeline
The selected pipeline, its decision threshold, the model name and the feature names are saved with `joblib` and reloaded for an example prediction.

### 7. Reproducible outputs
Every figure is saved as a 300-dpi PNG and every result table as CSV / JSON, all generated by the notebook. `build_report.py` assembles the PDF report from those files.

---

## Results

> Numbers below come from the notebook run on the full dataset (seed 42). The test set has only 98 fraud cases, so differences of one or two cases are within noise.

**Data and split**

| Item | Value |
|---|---|
| Train set | 227,845 rows (394 frauds, 0.1729 %) |
| Test set | 56,962 rows (98 frauds, 0.1720 %) |
| After SMOTE (training only) | 227,451 legitimate / 227,451 fraud |

**Best hyperparameters (cross-validation)**

| Model | Best parameters | CV average precision |
|---|---|---|
| Logistic Regression | `C = 100`, `penalty = l2`, `solver = liblinear` | 0.7529 |
| Random Forest | `n_estimators = 150`, `max_depth = 16`, `min_samples_split = 10`, `min_samples_leaf = 2`, `max_features = sqrt` | 0.8795 (on the tuning subsample) |

**Test set at the default threshold 0.5**

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0580 | 0.9184 | 0.1090 | 0.9710 | 0.7243 | 90 | 1,463 | 8 |
| Random Forest | 0.7119 | 0.8571 | 0.7778 | 0.9815 | 0.8598 | 84 | 34 | 14 |

**Final comparison (threshold selected on training out-of-fold predictions)**

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 1.0000 | 0.8333 | 0.8163 | 0.8247 | 0.9710 | 0.7243 | 80 | 16 | 18 |
| **Random Forest (selected)** | 0.7318 | 0.8495 | 0.8061 | 0.8272 | 0.9815 | 0.8598 | 79 | 14 | 19 |

**Top Random Forest features:** V14 (0.217), V10 (0.147), V4 (0.131), V12 (0.109), V17 (0.074), V3 (0.066). The top 5 hold about 68 % and the top 10 about 87 % of total importance.

**Reading the results honestly**
- **Random Forest was selected** for its clearly higher PR-AUC (0.860 vs 0.724) and ROC-AUC, slightly fewer false positives (14 vs 16) and a stable threshold. Recall and F1 are essentially tied (a one-case difference).
- At 0.5, Logistic Regression catches more frauds but raises 1,463 false alarms (about 94 of every 100 alerts are false), which is impractical.
- The Logistic Regression threshold of 1.0 is at the extreme boundary: SMOTE pushes its probabilities toward 0 or 1, so this result is fragile. Probability calibration or class weights would be a better fix.
- The **untuned** Random Forest scored higher at 0.5 (precision 0.818, F1 0.822, PR-AUC 0.874) than the tuned one (0.712, 0.778, 0.860). Tuning on a subsample did not improve test performance, and with 98 test frauds the difference is partly noise.
- Run times observed: Logistic Regression tuning about 8 min; Random Forest baseline about 9 min; final Random Forest refit about 12 min.

---

## 📊 Data Analysis & Visualization

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Class Counts (log scale)</strong><br><br>
      <img src="outputs/figures/fig01_class_counts.png" width="100%" alt="Class counts">
    </td>
    <td align="center" width="50%">
      <strong>Amount by Class</strong><br><br>
      <img src="outputs/figures/fig04_amount_by_class.png" width="100%" alt="Amount by class">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Time Distribution by Class</strong><br><br>
      <img src="outputs/figures/fig05_time_distribution.png" width="100%" alt="Time distribution">
    </td>
    <td align="center" width="50%">
      <strong>Selected PCA Feature Distributions</strong><br><br>
      <img src="outputs/figures/fig07_pca_feature_distributions.png" width="100%" alt="PCA feature distributions">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>SMOTE Before and After</strong><br><br>
      <img src="outputs/figures/fig09_smote_before_after.png" width="100%" alt="SMOTE before and after">
    </td>
    <td align="center" width="50%">
      <strong>Precision-Recall Curve Comparison</strong><br><br>
      <img src="outputs/figures/fig13_precision_recall_curve_comparison.png" width="100%" alt="PR curves">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Confusion Matrix — Random Forest</strong><br><br>
      <img src="outputs/figures/fig11_confusion_matrix_random_forest.png" width="100%" alt="Random Forest confusion matrix">
    </td>
    <td align="center" width="50%">
      <strong>Random Forest Feature Importance</strong><br><br>
      <img src="outputs/figures/fig18_rf_feature_importance.png" width="100%" alt="Feature importance">
    </td>
  </tr>
</table>

All 18 figures (`fig01` … `fig18`) are in `outputs/figures/`, including the correlation heatmap, ROC curves, error and metric comparisons and the threshold analysis.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── build_report.py                 # builds the PDF report from outputs/
├── notebooks/
│   └── DecodeLabs_Project_2_Fraud_Detection.ipynb
├── data/                           # creditcard.csv (not committed)
├── models/
│   └── fraud_detection_pipeline.joblib
├── outputs/
│   ├── figures/                    # fig01 … fig18 (300-dpi PNG)
│   └── results/                    # CSV / JSON result tables
└── reports/
    └── DecodeLabs_Project_2_Fraud_Detection_Report.pdf
```

### Output files (`outputs/results/` and `models/`)
| File | Content |
|---|---|
| `class_distribution.csv` | Class counts and percentages |
| `train_test_split_summary.csv` | Rows, fraud counts and fraud % per split |
| `smote_class_distribution.csv` | Training class counts before / after SMOTE |
| `best_hyperparameters.json` | Best parameters and CV scores for both models |
| `test_metrics_threshold_0.5.csv` | Test metrics at the default threshold |
| `baseline_vs_tuned_metrics.csv` | Untuned vs tuned models at 0.5 |
| `threshold_comparison.csv` | Default vs selected threshold |
| `final_model_comparison.csv` | Final comparison table (used in the PDF) |
| `rf_top10_feature_importance.csv` | Top 10 Random Forest features |
| `fraud_detection_pipeline.joblib` | Saved bundle: pipeline, threshold, model name, feature names |

---

## How to Run

### Option A: Google Colab
1. Upload the notebook to Colab.
2. Run `import kagglehub; kagglehub.login()` and enter your Kaggle credentials, or upload `creditcard.csv` to `/content/data/` and set `DOWNLOAD_FROM_KAGGLE = False`.
3. **Runtime → Run all.** The Random Forest tuning cell takes the longest.
4. Colab files are lost when the runtime resets, so zip and download the outputs:
   ```python
   !zip -r outputs.zip outputs models
   from google.colab import files; files.download("outputs.zip")
   ```

### Option B: Local
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/DecodeLabs_Project_2_Fraud_Detection.ipynb
```
Place `creditcard.csv` in `data/` (or let the notebook download it), then run all cells.

### Build the PDF report
```bash
python build_report.py
```
The report is written to `reports/DecodeLabs_Project_2_Fraud_Detection_Report.pdf`. Close the PDF before re-running, because Windows locks open files.

### Use the saved model
```python
import joblib
bundle = joblib.load("models/fraud_detection_pipeline.joblib")
proba = bundle["pipeline"].predict_proba(new_transactions[bundle["feature_names"]])[:, 1]
is_fraud = (proba >= bundle["threshold"]).astype(int)
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Data:** Pandas, NumPy, SciPy
- **Modelling:** scikit-learn (`Pipeline`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `GridSearchCV`, `RandomizedSearchCV`), imbalanced-learn (`SMOTE`, `imblearn.pipeline.Pipeline`), joblib
- **Visualization:** Matplotlib, Seaborn
- **Data access:** kagglehub
- **Reporting:** ReportLab, Pillow

---

## Design Decisions

- **No accuracy:** with 0.17 % fraud it is misleading; selection uses PR-AUC, recall, precision and F1.
- **SMOTE only in the pipeline:** the notebook's SMOTE demonstration is clearly marked as illustration and never feeds a model.
- **Scaling inside the pipeline:** statistics come from training data only.
- **Duplicates kept:** the original dataset is preserved and the 1,081 duplicates are reported, with a switch (`DROP_DUPLICATES`) to remove them.
- **Thresholds from training data:** chosen on out-of-fold predictions, never on test labels.
- **Tuning on a subsample:** a speed trade-off for Random Forest; the winning parameters are refitted on all training data.
- **Not just the highest ROC-AUC:** the final choice weighs PR-AUC, false positives, false negatives and threshold stability.
- **Anonymised features:** `V1–V28` are never given invented meanings.

---

## Limitations & Next Steps

- Only about two days of transactions, a single random split and only 98 test frauds, so metrics have wide uncertainty.
- SMOTE creates synthetic points that may not reflect real fraud behaviour; concept drift over time is not modelled.
- The Logistic Regression threshold sits at 1.0 and is fragile; tuning the Random Forest on a subsample did not beat the untuned baseline on the test set.
- No monetary cost model was used to weigh false positives against false negatives.
- Possible extensions: gradient boosting (XGBoost / LightGBM), class weights and cost-sensitive learning, probability calibration, repeated or time-based cross-validation, a larger Random Forest search, SHAP explanations and drift monitoring.

---

## Author

**Hira Nawaz**
- GitHub: [@HiraNawaz2415](https://github.com/HiraNawaz2415)

*Built during the DecodeLabs Industrial Training Kit, Batch 2026.*
