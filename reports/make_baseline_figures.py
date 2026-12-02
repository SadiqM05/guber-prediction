"""Reproduces the baseline pipeline from notebooks/03_model_training.ipynb (same split seeds, same
models) and saves the figures and tables used in the midterm report's Baseline Solution section.

Run from the repo root:  python reports/make_baseline_figures.py
Outputs go to reports/figures/ and reports/baseline_metrics.csv
"""
# Flow of this script:
#   1. Train both models with and without Avg VTAT and score them on validation data.
#   2. Use validation F1 to choose a threshold for the random forest with VTAT.
#   3. Score both with-VTAT models on the test set and save the metrics table.
#   4. Draw the three report figures.
#
# These are the original baseline results. notebooks/04_eval.ipynb later shows that
# Avg VTAT is a proxy for the label, so the with-VTAT scores are not a usable result.
import os, sys
# Add the repo root to the import path so "src.preproc" can be found.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
# Agg draws straight to files, so no display is needed. Set it before importing pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             accuracy_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, PrecisionRecallDisplay)

# Shared project code: prepare_data filters the rows and builds X and y;
# create_preprocessor builds the imputing, scaling and encoding steps for each model.
from src.preproc import prepare_data, create_preprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)

FEATURES = ["Vehicle Type", "Pickup Location", "Drop Location", "Hour", "DayOfWeek", "Month", "Avg VTAT"]
# Avg VTAT is last in FEATURES, so this slice removes only that column.
NO_VTAT = FEATURES[:-1]

df = pd.read_csv(os.path.join(ROOT, "data", "uberData.csv"))


def split(X, y):
    """Split the data into stratified training, validation and test sets (70/15/15).

    Args:
        X: Feature DataFrame.
        y: Binary target Series for the same rows.

    Returns:
        (X_tr, X_va, X_te, y_tr, y_va, y_te), where tr, va and te mean training,
        validation and test.
    """
    # identical to the notebook: 70 / 15 / 15, stratified, seed 42
    # Set aside 30%, then split it in half. Stratifying keeps the cancellation rate equal.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def models(features):
    """Build the two unfitted baseline pipelines.

    Each pipeline gets its own preprocessor, which is fitted along with its model.

    Args:
        features: Names of the columns the preprocessor should use.

    Returns:
        Dict mapping each model's display name to its unfitted Pipeline.
    """
    # Only about 10% of rides are cancellations. class_weight="balanced" gives them
    # more weight in training so the models don't mostly learn the majority class.
    return {
        "Logistic regression": Pipeline([("preprocessor", create_preprocessor(features)),
                                         ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced",
                                                                           random_state=42))]),
        "Random forest": Pipeline([("preprocessor", create_preprocessor(features)),
                                   ("classifier", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                                         random_state=42, n_jobs=-1))]),
    }


def metrics(y, proba, thr):
    """Calculate the evaluation metrics for one set of predictions.

    Accuracy, precision, recall and F1 depend on the threshold. ROC-AUC and
    average precision (AP) use the probabilities directly, so they do not.

    Args:
        y: True labels (0 = completed, 1 = cancelled by customer).
        proba: Predicted probability of cancellation for each row.
        thr: Rows with a probability at or above this value are predicted cancelled.

    Returns:
        Dict mapping each metric name to its score.
    """
    # zero_division=0 below gives a score of 0 when a metric is undefined (e.g. no positive predictions).
    pred = (proba >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, proba), "AP": average_precision_score(y, proba)}


# ---- Train both models on both feature sets, then score them on validation data -----------------
# `rows` collects the metrics table. `fitted` keeps each trained pipeline with its validation and
# test data, so later sections can use them without retraining.
rows = []
fitted = {}
for label, feats in [("with VTAT", FEATURES), ("no VTAT", NO_VTAT)]:
    X, y = prepare_data(df, features=feats)
    # Row order, target and seed are the same for both feature sets, so both use the same rows
    # in each split. Score differences come from the features, not from a different split.
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y)
    for name, pipe in models(feats).items():
        pipe.fit(X_tr, y_tr)
        fitted[(label, name)] = (pipe, X_va, X_te, y_va, y_te)
        rows.append({"Features": label, "Model": name, "Set": "validation", "Threshold": 0.5,
                     # Column 1 of predict_proba is the probability of class 1 (cancelled).
                     **metrics(y_va, pipe.predict_proba(X_va)[:, 1], 0.5)})
        print("fitted", label, name)

# Threshold sweep on validation for the selected model (random forest with VTAT), as in the notebook
# The random forest is hard-coded here; the notebook selects it by its higher validation AP.
# This line also switches X_va and X_te back to the with-VTAT data, because the loop above
# ended on the no-VTAT version.
rf, X_va, X_te, y_va, y_te = fitted[("with VTAT", "Random forest")]
rf_va = rf.predict_proba(X_va)[:, 1]
# np.arange leaves out its end value, so stopping at 0.96 includes 0.95. The sweep uses the
# unrounded thresholds but stores rounded ones, and the test evaluation uses the rounded value.
sweep = pd.DataFrame([{"Threshold": round(t, 2),
                       "Precision": precision_score(y_va, (rf_va >= t).astype(int), zero_division=0),
                       "Recall": recall_score(y_va, (rf_va >= t).astype(int), zero_division=0),
                       "F1": f1_score(y_va, (rf_va >= t).astype(int), zero_division=0)}
                      for t in np.arange(0.05, 0.96, 0.05)])
# If several thresholds tie for the best F1, idxmax picks the first (lowest) one.
best_thr = float(sweep.loc[sweep["F1"].idxmax(), "Threshold"])
print("selected threshold:", best_thr)

# Final test evaluation at the selected threshold
# The threshold was chosen on validation data, so the test set played no part in choosing it.
rf_te = rf.predict_proba(X_te)[:, 1]
rows.append({"Features": "with VTAT", "Model": "Random forest", "Set": "test", "Threshold": best_thr,
             **metrics(y_te, rf_te, best_thr)})
# Logistic regression is included for comparison at the default threshold of 0.5. Its threshold
# wasn't tuned, so only the threshold-free metrics (ROC-AUC and AP) compare the models directly.
lr, *_ = fitted[("with VTAT", "Logistic regression")]
lr_te = lr.predict_proba(X_te)[:, 1]
rows.append({"Features": "with VTAT", "Model": "Logistic regression", "Set": "test", "Threshold": 0.5,
             **metrics(y_te, lr_te, 0.5)})

table = pd.DataFrame(rows)
table.round(3).to_csv(os.path.join(ROOT, "reports", "baseline_metrics.csv"), index=False)
print(table.round(3).to_string(index=False))
# Rows are actual classes and columns are predicted classes, both ordered [completed, cancelled].
cm = confusion_matrix(y_te, (rf_te >= best_thr).astype(int))
print("test confusion matrix (RF @ %.2f):\n%s" % (best_thr, cm))

# ---- Figure 1: validation PR curves + threshold sweep -------------------------------------------
# Left: precision-recall curves for all four models (solid = with VTAT, dotted = without).
# Right: how the random forest's precision, recall and F1 change with the threshold.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for (label, name), (pipe, Xv, _, yv, _) in fitted.items():
    style = "-" if label == "with VTAT" else ":"
    PrecisionRecallDisplay.from_predictions(yv, pipe.predict_proba(Xv)[:, 1], ax=axes[0],
                                            name=f"{name}, {label}", linestyle=style)
# The share of cancelled rides is the precision expected from random guessing.
axes[0].axhline(y_va.mean(), color="gray", lw=0.8, ls="--")
axes[0].set_title("Validation precision-recall"); axes[0].legend(fontsize=7, loc="upper right")
axes[1].plot(sweep["Threshold"], sweep["Precision"], marker="o", ms=3, label="Precision")
axes[1].plot(sweep["Threshold"], sweep["Recall"], marker="o", ms=3, label="Recall")
axes[1].plot(sweep["Threshold"], sweep["F1"], marker="o", ms=3, label="F1")
axes[1].axvline(best_thr, color="gray", ls="--", lw=0.8, label="selected %.2f" % best_thr)
axes[1].set_xlabel("Decision threshold"); axes[1].set_title("Random forest: validation sweep"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_baseline_pr_threshold.png"), dpi=200); plt.close()

# ---- Figure 2: test confusion matrices, LR @0.5 and RF @ selected ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
ConfusionMatrixDisplay(confusion_matrix(y_te, (lr_te >= 0.5).astype(int)),
                       display_labels=["Completed", "Cancelled"]).plot(ax=axes[0], colorbar=False, values_format="d")
axes[0].set_title("Logistic regression (threshold 0.50)")
ConfusionMatrixDisplay(cm, display_labels=["Completed", "Cancelled"]).plot(ax=axes[1], colorbar=False, values_format="d")
axes[1].set_title("Random forest (threshold %.2f)" % best_thr)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_baseline_confusion_test.png"), dpi=200); plt.close()

# ---- Figure 3: what the models rely on ----------------------------------------------------------
# Left: random forest importance for each original feature. Right: logistic regression
# coefficients for the numeric features. Both models use VTAT.
#
# Encoded names look like "numeric__Hour" or "categorical__Vehicle Type_Auto". Both models'
# preprocessors were fitted on the same rows, so these names also match the lr coefficients.
names = rf.named_steps["preprocessor"].get_feature_names_out()
def origin(n):
    """Find the original column that an encoded feature came from.

    Args:
        n: Encoded feature name, such as "categorical__Vehicle Type_Auto".

    Returns:
        The original column name ("Vehicle Type" in this example).
    """
    # Drop the "numeric__" or "categorical__" prefix. Numeric names need no further changes.
    body = n.split("__", 1)[1]
    for c in ["Vehicle Type", "Pickup Location", "Drop Location"]:
        if body.startswith(c + "_"):
            return c
    return body
# One-hot encoding splits a categorical feature into many columns, so add their importances
# together. This type of importance can favor features with many possible values (such as
# locations) and doesn't show whether a feature helps on new data.
imp = pd.Series(rf.named_steps["classifier"].feature_importances_, index=names).groupby(origin).sum().sort_values()
coef = pd.Series(lr.named_steps["classifier"].coef_[0], index=names)
# Numeric inputs are standardized, so each coefficient is the change in the log-odds of
# cancellation for a one standard deviation increase. Red bars raise the odds; blue bars don't.
coef_num = coef[[n for n in names if n.startswith("numeric__")]].rename(lambda n: n.split("__")[1])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].barh(imp.index, imp.values, color="#4C72B0"); axes[0].set_title("Random forest: importance")
axes[1].barh(coef_num.index, coef_num.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in coef_num.values])
axes[1].axvline(0, color="k", lw=0.6); axes[1].set_title("Logistic regression: numeric coefficients")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_baseline_importance.png"), dpi=200); plt.close()
print("importance:\n", imp.round(3).to_string()); print("numeric coefs:\n", coef_num.round(3).to_string())
print("done")
