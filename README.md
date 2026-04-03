# Predicting Term Deposit Subscription — Logistic Regression

## Overview

A bank collects demographic and behavioural data about its customers during telemarketing campaigns. The goal of this project is to use **Logistic Regression** to classify whether a given customer will subscribe to a term deposit (`yes`) or not (`no`).

## About the Dataset

The dataset originates from the **UCI Bank Marketing Data Set** and contains **45,211 records** with **17 columns** (16 input attributes + 1 binary target).

| Attribute | Type | Description |
|-----------|------|-------------|
| age | Numeric | Customer age |
| job | Categorical | Occupation type |
| marital | Categorical | Marital status |
| education | Categorical | Highest education level |
| default | Binary | Whether credit is in default |
| balance | Numeric | Average yearly account balance (EUR) |
| housing | Binary | Whether the customer has a housing loan |
| loan | Binary | Whether the customer has a personal loan |
| contact | Categorical | How the customer was contacted |
| day | Numeric | Day of last contact |
| month | Categorical | Month of last contact |
| duration | Numeric | Duration of last call (seconds) |
| campaign | Numeric | How many times the customer was contacted in this campaign |
| pdays | Numeric | Days since last contact in a prior campaign (-1 = never contacted) |
| previous | Numeric | How many times the customer was contacted before this campaign |
| poutcome | Categorical | Result of the previous campaign |
| **y** | **Binary** | **Did the customer subscribe? (yes / no)** |

## Approach

### Step 1 — Data Exploration

Loaded and inspected the dataset for missing values, duplicates, and data types. Examined distributions of each feature, both numeric (histograms with mean/median markers) and categorical (count plots). Analysed how each feature relates to the target through stacked bar charts, box plots, and a correlation heatmap.

### Step 2 — Preprocessing

- Converted the binary target (`y`) and binary categorical columns (`default`, `housing`, `loan`) into 0/1 integers.
- Applied `LabelEncoder` to multi-level categorical columns (`job`, `marital`, `education`, `contact`, `month`, `poutcome`).
- Split the data 80/20 using stratified sampling to maintain class proportions.
- Standardised all features to zero mean and unit variance with `StandardScaler`.

### Step 3 — Model Training

Trained two Logistic Regression variants using scikit-learn's `lbfgs` solver with L2 regularisation (C = 1.0):

1. **Standard model** — default uniform class weights.
2. **Balanced model** — `class_weight='balanced'`, which up-weights the minority class during training to counter the ~88 / 12 imbalance.

### Step 4 — Evaluation

Assessed both models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Visualised the confusion matrix and ROC curve. Validated robustness through 5-fold stratified cross-validation.

## Findings

1. **Severe class imbalance** — roughly 88% of customers did not subscribe, so raw accuracy alone is misleading.
2. **Most influential predictor** — `duration` (length of the last marketing call) has by far the strongest positive weight.
3. **Campaign history matters** — customers who had a successful outcome in a prior campaign (`poutcome = success`) are far more likely to subscribe again.
4. **Balance and demographics** — higher average balance, being retired or a student, being single, and having tertiary education all increase subscription odds.
5. **Contact channel** — cellular outperforms telephone and unknown as a communication channel.
6. **Standard vs Balanced model** — the balanced variant sacrifices a small amount of accuracy and precision but gains substantially in recall, meaning it catches more true subscribers. This trade-off is worthwhile in a banking context where missing a willing subscriber carries a higher opportunity cost than a false alarm.
7. **Stable generalisation** — cross-validation scores show low variance across folds, indicating the model is not over-fitting.

## Project Layout

```
.
├── bank-data/
│   └── bank-full.csv                         # Raw dataset
├── bank_marketing_logistic_regression.py      # Analysis script
├── requirements.txt                           # Dependencies
├── README.md                                  # This document
└── figures/                                   # Auto-generated plots (after running the script)
```

## Running the Code

```bash
pip install -r requirements.txt
python bank_marketing_logistic_regression.py
```

Figures are saved automatically in the `figures/` directory.

## Tech Stack

- Python 3.8+
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
