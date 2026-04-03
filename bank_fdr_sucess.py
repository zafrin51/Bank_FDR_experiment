"""
Predicting Term Deposit Subscription using Logistic Regression
--------------------------------------------------------------
This script analyses the Bank Marketing dataset to build a classification
model that identifies customers likely to subscribe to a term deposit.
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid", palette="muted")

FIGURE_DIR = "figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

SEED = 42
PALETTE = {"no": "#c0392b", "yes": "#27ae60"}


# ======================== HELPER FUNCTIONS ================================= #

def show_section(title):
    border = "*" * 60
    print(f"\n{border}\n  {title}\n{border}")


def save_fig(name):
    path = os.path.join(FIGURE_DIR, name)
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()


def print_metrics(tag, acc, prec, rec, f1s, auc):
    print(f"\n  >> {tag}")
    print(f"     Accuracy   = {acc:.4f}")
    print(f"     Precision  = {prec:.4f}")
    print(f"     Recall     = {rec:.4f}")
    print(f"     F1         = {f1s:.4f}")
    print(f"     ROC-AUC    = {auc:.4f}")


# ======================== STEP 1 — DATA LOADING ============================ #

show_section("STEP 1 — Loading the Bank Marketing Dataset")

bank_df = pd.read_csv("bank-data/bank-full.csv", sep=";")

n_rows, n_cols = bank_df.shape
print(f"  Rows    : {n_rows}")
print(f"  Columns : {n_cols}")

print("\n  >> Sample records")
print(bank_df.head(8).to_string())

print("\n  >> Column types")
print(bank_df.dtypes.to_string())

print("\n  >> Numerical summary")
print(bank_df.describe().round(2).to_string())

print("\n  >> Categorical summary")
print(bank_df.describe(include="object").to_string())

null_count = bank_df.isnull().sum().sum()
dup_count = bank_df.duplicated().sum()
print(f"\n  Null entries : {null_count}")
print(f"  Duplicates   : {dup_count}")

print("\n  >> Unique value counts")
for c in bank_df.columns:
    print(f"     {c:15s} -> {bank_df[c].nunique()}")


# ======================== STEP 2 — EDA ===================================== #

show_section("STEP 2 — Exploratory Data Analysis")

num_features = bank_df.select_dtypes(include="number").columns.tolist()
cat_features = [c for c in bank_df.select_dtypes(include="object").columns if c != "y"]

print(f"  Numeric features     : {num_features}")
print(f"  Categorical features : {cat_features}")

# ---- 2a. Target split ----
subscribe_counts = bank_df["y"].value_counts()
pct_no  = (bank_df["y"] == "no").mean() * 100
pct_yes = (bank_df["y"] == "yes").mean() * 100

fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(13, 5))

ax_bar.bar(subscribe_counts.index, subscribe_counts.values,
           color=[PALETTE["no"], PALETTE["yes"]], edgecolor="black", width=0.5)
ax_bar.set_title("Deposit Subscription — Counts", fontweight="bold")
ax_bar.set_ylabel("Number of Customers")
for idx, val in enumerate(subscribe_counts.values):
    ax_bar.text(idx, val + 300, f"{val:,}", ha="center", fontsize=11, fontweight="bold")

ax_pie.pie(subscribe_counts.values, labels=["Not Subscribed", "Subscribed"],
           autopct="%1.1f%%", startangle=140, explode=(0.04, 0.04),
           colors=[PALETTE["no"], PALETTE["yes"]],
           textprops={"fontsize": 12, "fontweight": "bold"})
ax_pie.set_title("Deposit Subscription — Proportion", fontweight="bold")

plt.tight_layout()
save_fig("01_target_split.png")
print(f"\n  Subscription rate  -> No: {pct_no:.1f}%  |  Yes: {pct_yes:.1f}%")

# ---- 2b. Histograms for numeric features ----
fig, axs = plt.subplots(3, 3, figsize=(17, 14))
for k, feat in enumerate(num_features):
    r, c = divmod(k, 3)
    ax = axs[r][c]
    ax.hist(bank_df[feat], bins=35, color="#2471a3", edgecolor="white", alpha=0.75)
    avg_val = bank_df[feat].mean()
    med_val = bank_df[feat].median()
    ax.axvline(avg_val, color="#e74c3c", ls="--", label=f"Mean {avg_val:.1f}")
    ax.axvline(med_val, color="#f39c12", ls="-.", label=f"Median {med_val:.1f}")
    ax.set_title(feat, fontweight="bold")
    ax.legend(fontsize=8)

for k in range(len(num_features), 9):
    r, c = divmod(k, 3)
    axs[r][c].axis("off")

fig.suptitle("Numeric Feature Distributions", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
save_fig("02_numeric_histograms.png")

# ---- 2c. Categorical bar charts ----
fig, axs = plt.subplots(3, 3, figsize=(19, 15))
for k, feat in enumerate(cat_features):
    r, c = divmod(k, 3)
    ax = axs[r][c]
    ranked = bank_df[feat].value_counts().index
    sns.countplot(data=bank_df, x=feat, order=ranked, ax=ax,
                  palette="pastel", edgecolor="black")
    ax.set_title(feat, fontweight="bold")
    ax.tick_params(axis="x", rotation=40)
    ax.set_xlabel("")

for k in range(len(cat_features), 9):
    r, c = divmod(k, 3)
    axs[r][c].axis("off")

fig.suptitle("Categorical Feature Distributions", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
save_fig("03_categorical_bars.png")

# ---- 2d. Subscription proportion by category ----
fig, axs = plt.subplots(3, 3, figsize=(19, 15))
for k, feat in enumerate(cat_features):
    r, c = divmod(k, 3)
    ax = axs[r][c]
    cross = pd.crosstab(bank_df[feat], bank_df["y"], normalize="index") * 100
    cross.plot(kind="bar", stacked=True, ax=ax,
               color=[PALETTE["no"], PALETTE["yes"]], edgecolor="black")
    ax.set_title(f"Subscription % by {feat}", fontweight="bold")
    ax.set_ylabel("%")
    ax.legend(title="Subscribed", labels=["No", "Yes"], fontsize=8)
    ax.tick_params(axis="x", rotation=40)
    ax.set_xlabel("")

for k in range(len(cat_features), 9):
    r, c = divmod(k, 3)
    axs[r][c].axis("off")

fig.suptitle("Subscription Proportion across Categories",
             fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
save_fig("04_subscription_by_category.png")

# ---- 2e. Box plots — numeric vs target ----
fig, axs = plt.subplots(3, 3, figsize=(17, 14))
for k, feat in enumerate(num_features):
    r, c = divmod(k, 3)
    ax = axs[r][c]
    sns.boxplot(data=bank_df, x="y", y=feat, ax=ax,
                palette=[PALETTE["no"], PALETTE["yes"]])
    ax.set_title(f"{feat} by Subscription", fontweight="bold")
    ax.set_xlabel("")

for k in range(len(num_features), 9):
    r, c = divmod(k, 3)
    axs[r][c].axis("off")

fig.suptitle("Numeric Features vs Target", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
save_fig("05_boxplots_vs_target.png")

# ---- 2f. Correlation analysis ----
temp = bank_df.copy()
temp["subscribed"] = (temp["y"] == "yes").astype(int)
corr = temp[num_features + ["subscribed"]].corr()

plt.figure(figsize=(11, 8))
tri_mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=tri_mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.8, cbar_kws={"shrink": 0.75})
plt.title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
save_fig("06_correlation_matrix.png")

print("\n  >> Correlation with subscription outcome:")
target_corr = corr["subscribed"].drop("subscribed").sort_values(ascending=False)
for feat_name, corr_val in target_corr.items():
    print(f"     {feat_name:15s}  {corr_val:+.4f}")

# ---- 2g. Age histogram split ----
fig, (ax_no, ax_yes) = plt.subplots(1, 2, figsize=(15, 5))
for subset_label, colour, ax in [("no", PALETTE["no"], ax_no),
                                  ("yes", PALETTE["yes"], ax_yes)]:
    data = bank_df.loc[bank_df["y"] == subset_label, "age"]
    ax.hist(data, bins=28, color=colour, edgecolor="black", alpha=0.85)
    ax.axvline(data.mean(), color="black", ls="--",
               label=f"Avg age: {data.mean():.1f}")
    ax.set_title(f"Age — {'Subscribed' if subset_label == 'yes' else 'Not Subscribed'}",
                 fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.tight_layout()
save_fig("07_age_split.png")

# ---- EDA takeaways ----
show_section("EDA — Key Takeaways")
takeaways = [
    f"Dataset is imbalanced: {pct_no:.1f}% negative vs {pct_yes:.1f}% positive.",
    "Call duration has the highest positive association with subscription.",
    "Previous campaign success (poutcome=success) is a strong signal.",
    "Higher account balance slightly favours subscription.",
    "Retired and student segments convert at higher rates.",
    "Single customers and those with tertiary education convert more.",
    "Cellular contact outperforms telephone and unknown channels.",
    "No null values detected; some categorical entries are 'unknown'.",
    "Number of campaign contacts is mildly negatively correlated.",
    "Prior contact count (previous) shows positive correlation.",
]
for i, t in enumerate(takeaways, 1):
    print(f"  {i:2d}. {t}")


# ======================== STEP 3 — PREPROCESSING =========================== #

show_section("STEP 3 — Data Preprocessing")

processed = bank_df.copy()

# Target: yes/no -> 1/0
processed["y"] = processed["y"].map({"yes": 1, "no": 0})
print("  Target mapped  : yes->1, no->0")

# Binary columns
for col_name in ["default", "housing", "loan"]:
    processed[col_name] = processed[col_name].map({"yes": 1, "no": 0})
print("  Binary columns mapped : default, housing, loan")

# Multi-category encoding
cat_to_encode = ["job", "marital", "education", "contact", "month", "poutcome"]
encoders = {}
for col_name in cat_to_encode:
    enc = LabelEncoder()
    processed[col_name] = enc.fit_transform(processed[col_name])
    encoders[col_name] = enc
    mapping = dict(zip(enc.classes_, enc.transform(enc.classes_)))
    print(f"  Encoded {col_name:12s} : {mapping}")

# Separate features and label
features = processed.drop("y", axis=1)
label = processed["y"]
print(f"\n  Features shape : {features.shape}")
print(f"  Label shape    : {label.shape}")

# Split
feat_train, feat_test, lbl_train, lbl_test = train_test_split(
    features, label, test_size=0.20, random_state=SEED, stratify=label
)
print(f"\n  Train samples : {len(feat_train)} ({len(feat_train)/len(features)*100:.0f}%)")
print(f"  Test  samples : {len(feat_test)} ({len(feat_test)/len(features)*100:.0f}%)")

# Scale
normaliser = StandardScaler()
feat_train_s = pd.DataFrame(
    normaliser.fit_transform(feat_train),
    columns=feat_train.columns, index=feat_train.index
)
feat_test_s = pd.DataFrame(
    normaliser.transform(feat_test),
    columns=feat_test.columns, index=feat_test.index
)
print("  Features standardised with zero-mean unit-variance scaling.")


# ======================== STEP 4 — LOGISTIC REGRESSION ===================== #

show_section("STEP 4 — Training Logistic Regression")

clf = LogisticRegression(
    solver="lbfgs", C=1.0, max_iter=1000, random_state=SEED
)
clf.fit(feat_train_s, lbl_train)

print(f"  Solver      : {clf.solver}")
print(f"  C (inverse) : {clf.C}")
print(f"  Iterations  : converged in {clf.n_iter_[0]}")

# Coefficients
weights = pd.DataFrame({
    "feature": features.columns,
    "weight": clf.coef_[0],
}).assign(abs_weight=lambda d: d["weight"].abs()).sort_values("abs_weight", ascending=False)

print(f"\n  Intercept : {clf.intercept_[0]:.4f}")
print("\n  Feature weights (descending |weight|):")
for _, wr in weights.iterrows():
    sign = "+" if wr["weight"] > 0 else "-"
    print(f"    [{sign}] {wr['feature']:15s} {wr['weight']:+.4f}")

plt.figure(figsize=(11, 7))
bar_clr = ["#27ae60" if w > 0 else "#c0392b" for w in weights["weight"]]
plt.barh(weights["feature"], weights["weight"], color=bar_clr, edgecolor="black")
plt.axvline(0, color="black", lw=0.9)
plt.gca().invert_yaxis()
plt.xlabel("Weight")
plt.title("Feature Weights in Logistic Regression", fontweight="bold", fontsize=13)
plt.tight_layout()
save_fig("08_feature_weights.png")


# ======================== STEP 5 — EVALUATION ============================== #

show_section("STEP 5 — Evaluating the Standard Model")

pred = clf.predict(feat_test_s)
prob = clf.predict_proba(feat_test_s)[:, 1]

acc  = accuracy_score(lbl_test, pred)
prec = precision_score(lbl_test, pred)
rec  = recall_score(lbl_test, pred)
f1s  = f1_score(lbl_test, pred)
auc  = roc_auc_score(lbl_test, prob)

print_metrics("Standard Logistic Regression", acc, prec, rec, f1s, auc)

print("\n  >> Detailed report")
print(classification_report(lbl_test, pred, target_names=["No", "Yes"]))

# Confusion matrix
cm = confusion_matrix(lbl_test, pred)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax1,
            xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
            linewidths=1.5, annot_kws={"size": 15})
ax1.set_title("Confusion Matrix — Counts", fontweight="bold")
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")

cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Oranges", ax=ax2,
            xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
            linewidths=1.5, annot_kws={"size": 15})
ax2.set_title("Confusion Matrix — Row %", fontweight="bold")
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

plt.tight_layout()
save_fig("09_confusion_matrix.png")

tn, fp, fn, tp = cm.ravel()
print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"  Specificity = {tn / (tn + fp):.4f}")
print(f"  Sensitivity = {tp / (tp + fn):.4f}")

# ROC
fpr_vals, tpr_vals, thresh_vals = roc_curve(lbl_test, prob)
best_idx = np.argmax(tpr_vals - fpr_vals)
best_thresh = thresh_vals[best_idx]

plt.figure(figsize=(8, 6))
plt.plot(fpr_vals, tpr_vals, color="#2c3e50", lw=2.5,
         label=f"LR  AUC={auc:.4f}")
plt.plot([0, 1], [0, 1], color="grey", ls="--", label="Baseline (0.5)")
plt.fill_between(fpr_vals, tpr_vals, alpha=0.12, color="#2c3e50")
plt.scatter(fpr_vals[best_idx], tpr_vals[best_idx],
            color="red", s=110, zorder=5,
            label=f"Best thresh={best_thresh:.3f}")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve", fontweight="bold", fontsize=13)
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
save_fig("10_roc_curve.png")

print(f"\n  Best threshold : {best_thresh:.4f}")
print(f"  TPR at best    : {tpr_vals[best_idx]:.4f}")
print(f"  FPR at best    : {fpr_vals[best_idx]:.4f}")

# Cross-validation
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_accuracy = cross_val_score(clf, feat_train_s, lbl_train, cv=kfold, scoring="accuracy")
cv_f1       = cross_val_score(clf, feat_train_s, lbl_train, cv=kfold, scoring="f1")
cv_auc      = cross_val_score(clf, feat_train_s, lbl_train, cv=kfold, scoring="roc_auc")

print("\n  >> 5-fold stratified CV")
print(f"     Accuracy : {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})")
print(f"     F1       : {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
print(f"     AUC      : {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")

fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for ax, (vals, metric, clr) in zip(axs, [
    (cv_accuracy, "Accuracy", "#2980b9"),
    (cv_f1,       "F1-Score", "#d35400"),
    (cv_auc,      "AUC",      "#27ae60"),
]):
    ax.bar(range(1, 6), vals, color=clr, edgecolor="black", alpha=0.85)
    ax.axhline(vals.mean(), color="red", ls="--", lw=1.8,
               label=f"Avg {vals.mean():.4f}")
    ax.set_title(f"CV — {metric}", fontweight="bold")
    ax.set_xlabel("Fold")
    ax.set_ylabel(metric)
    ax.set_ylim(vals.min() - 0.02, vals.max() + 0.02)
    ax.legend(fontsize=9)

plt.tight_layout()
save_fig("11_cross_validation.png")


# ======================== STEP 6 — BALANCED MODEL ========================== #

show_section("STEP 6 — Balanced Logistic Regression (addressing class imbalance)")

clf_bal = LogisticRegression(
    solver="lbfgs", C=1.0, max_iter=1000,
    class_weight="balanced", random_state=SEED
)
clf_bal.fit(feat_train_s, lbl_train)

pred_bal = clf_bal.predict(feat_test_s)
prob_bal = clf_bal.predict_proba(feat_test_s)[:, 1]

acc_b  = accuracy_score(lbl_test, pred_bal)
prec_b = precision_score(lbl_test, pred_bal)
rec_b  = recall_score(lbl_test, pred_bal)
f1_b   = f1_score(lbl_test, pred_bal)
auc_b  = roc_auc_score(lbl_test, prob_bal)

print_metrics("Balanced Logistic Regression", acc_b, prec_b, rec_b, f1_b, auc_b)

print("\n  >> Detailed report")
print(classification_report(lbl_test, pred_bal, target_names=["No", "Yes"]))


# ======================== STEP 7 — SIDE-BY-SIDE COMPARISON ================= #

show_section("STEP 7 — Comparing Both Models")

results = pd.DataFrame({
    "Metric":       ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    "Standard":     [acc, prec, rec, f1s, auc],
    "Balanced":     [acc_b, prec_b, rec_b, f1_b, auc_b],
})
results["Delta"] = results["Balanced"] - results["Standard"]
print(results.to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 5))
x_pos = np.arange(len(results))
w = 0.32
b1 = ax.bar(x_pos - w / 2, results["Standard"], w,
            label="Standard", color="#2471a3", edgecolor="black")
b2 = ax.bar(x_pos + w / 2, results["Balanced"], w,
            label="Balanced", color="#d4ac0d", edgecolor="black")
ax.set_xticks(x_pos)
ax.set_xticklabels(results["Metric"])
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.set_title("Model Comparison", fontweight="bold", fontsize=13)
ax.legend()
for group in (b1, b2):
    for bar in group:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)

plt.tight_layout()
save_fig("12_model_comparison.png")


# ======================== STEP 8 — CONCLUSION ============================== #

show_section("STEP 8 — Summary & Conclusion")

print(f"""
  Dataset
    Samples        : {n_rows}
    Input features : 16  (7 numeric, 9 categorical)
    Target         : term deposit subscription (yes/no)
    Imbalance      : {pct_no:.1f}% No / {pct_yes:.1f}% Yes

  Standard Logistic Regression
    Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}
    F1={f1s:.4f}  AUC={auc:.4f}

  Balanced Logistic Regression
    Accuracy={acc_b:.4f}  Precision={prec_b:.4f}  Recall={rec_b:.4f}
    F1={f1_b:.4f}  AUC={auc_b:.4f}

  Insights
    - Heavy class imbalance (~88% negative) skews naive accuracy.
    - Call duration is the single most influential predictor.
    - Previous campaign success strongly signals future subscription.
    - Balanced weighting trades some precision for much better recall,
      which is desirable when the cost of missing a subscriber is high.
    - Cross-validation shows consistent generalisation across folds.
    - Retired & student segments, single status, tertiary education,
      and cellular contact are associated with higher conversion.

  Actionable Suggestions
    - Deploy the balanced variant to minimise missed subscribers.
    - Invest in longer, higher-quality marketing calls.
    - Prioritise customers who responded positively in earlier campaigns.
    - Focus outreach on retired and student demographics.
    - Favour cellular over other contact channels.
""")

print("*" * 60)
print(f"  Done. All figures saved to ./{FIGURE_DIR}/")
print("*" * 60)
