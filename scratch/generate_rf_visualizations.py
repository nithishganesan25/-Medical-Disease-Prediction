"""
Diabetes Prediction and Risk Analysis System - Enhanced RF Visualizations
Generates all required visualization outputs for the tuned Random Forest model.
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc,
    roc_auc_score, average_precision_score,
    confusion_matrix, f1_score, precision_score,
    recall_score, balanced_accuracy_score, accuracy_score
)

# ── Color palette ──────────────────────────────────────────────────────────────
C_BLUE   = "#1f77b4"
C_ORANGE = "#ff7f0e"
C_GREEN  = "#2ca02c"

# ── Output directory ──────────────────────────────────────────────────────────
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "visualizations")
os.makedirs(OUT_DIR, exist_ok=True)

SAVE_KW = dict(dpi=150, bbox_inches="tight")

generated = []
errors = []

# ── 1. Load dataset & preprocess ─────────────────────────────────────────────
print("Loading dataset...")
df1 = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset", "diabetes_dataset2_cleaned.csv"))

X1 = df1.drop("diabetes", axis=1)
y1 = df1["diabetes"]

X1 = pd.get_dummies(X1, columns=["gender"], dtype=int)
X1 = pd.get_dummies(X1, columns=["smoking_history"], dtype=int)

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1
)
print(f"Train: {X1_train.shape}, Test: {X1_test.shape}")

# ── 2. Load models ────────────────────────────────────────────────────────────
print("Loading models...")
tuned_rf = joblib.load(os.path.join(PROJECT_ROOT, "models", "tuned_random_forest.pkl"))
tuned_dt = joblib.load(os.path.join(PROJECT_ROOT, "models", "tuned_decision_tree.pkl"))
tuned_lr = joblib.load(os.path.join(PROJECT_ROOT, "models", "tuned_logistic_regression.pkl"))

rf_threshold = getattr(tuned_rf, "selected_threshold_", 0.75)
dt_threshold = getattr(tuned_dt, "selected_threshold_", 0.80)
lr_threshold = getattr(tuned_lr, "selected_threshold_", 0.80)

# Probabilities on test set
rf_probs  = tuned_rf.predict_proba(X1_test)[:, 1]
dt_probs  = tuned_dt.predict_proba(X1_test)[:, 1]
lr_probs  = tuned_lr.predict_proba(X1_test)[:, 1]

# ── Helper: save figure ───────────────────────────────────────────────────────
def save_fig(filename):
    path = os.path.join(OUT_DIR, filename)
    plt.savefig(path, **SAVE_KW)
    plt.close()
    generated.append(filename)
    print(f"  ✓ Saved {filename}")
    return path


# ── (a) Precision-Recall Curve ────────────────────────────────────────────────
print("\n[a] Precision-Recall Curve...")
try:
    precision_arr, recall_arr, _ = precision_recall_curve(y1_test, rf_probs)
    pr_auc = average_precision_score(y1_test, rf_probs)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_arr, precision_arr, color=C_BLUE, lw=2,
            label=f"Random Forest (AUC = {pr_auc:.4f})")
    ax.axhline(y1_test.mean(), color="gray", linestyle="--", lw=1.2,
               label=f"No-Skill baseline ({y1_test.mean():.3f})")

    # Mark selected threshold operating point
    rf_pred_opt = (rf_probs >= rf_threshold).astype(int)
    op_prec = precision_score(y1_test, rf_pred_opt, zero_division=0)
    op_rec  = recall_score(y1_test, rf_pred_opt, zero_division=0)
    ax.scatter([op_rec], [op_prec], color=C_ORANGE, zorder=5, s=100,
               label=f"Operating point (t={rf_threshold})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — Tuned Random Forest", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    save_fig("precision_recall_curve.png")
except Exception as e:
    errors.append(f"precision_recall_curve: {e}")
    print(f"  ✗ {e}")


# ── (b) ROC Curve ─────────────────────────────────────────────────────────────
print("\n[b] ROC Curve...")
try:
    fpr, tpr, _ = roc_curve(y1_test, rf_probs)
    roc_auc_val = roc_auc_score(y1_test, rf_probs)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color=C_BLUE, lw=2,
            label=f"Random Forest (AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random classifier")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Tuned Random Forest", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    save_fig("roc_curve.png")
except Exception as e:
    errors.append(f"roc_curve: {e}")
    print(f"  ✗ {e}")


# ── (c) Threshold Comparison Chart ───────────────────────────────────────────
print("\n[c] Threshold Comparison Chart...")
try:
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80]
    t_prec, t_rec, t_f1 = [], [], []

    for t in thresholds:
        preds = (rf_probs >= t).astype(int)
        t_prec.append(precision_score(y1_test, preds, zero_division=0))
        t_rec.append(recall_score(y1_test, preds, zero_division=0))
        t_f1.append(f1_score(y1_test, preds, zero_division=0))

    x = np.arange(len(thresholds))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    bars_p = ax.bar(x - w, t_prec, w, label="Precision", color=C_BLUE,  alpha=0.85)
    bars_r = ax.bar(x,     t_rec,  w, label="Recall",    color=C_ORANGE, alpha=0.85)
    bars_f = ax.bar(x + w, t_f1,   w, label="F1-Score",  color=C_GREEN,  alpha=0.85)

    # Highlight selected threshold bar
    sel_idx = thresholds.index(0.75)
    for bar in [bars_p[sel_idx], bars_r[sel_idx], bars_f[sel_idx]]:
        bar.set_edgecolor("black")
        bar.set_linewidth(2)

    # Value labels
    for bars in [bars_p, bars_r, bars_f]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in thresholds], fontsize=11)
    ax.set_xlabel("Probability Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("RF Precision / Recall / F1 at Various Thresholds\n(★ = selected threshold 0.75)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.axvline(x=sel_idx, color="red", linestyle=":", lw=1.5, alpha=0.5)
    plt.tight_layout()
    save_fig("threshold_comparison_chart.png")
except Exception as e:
    errors.append(f"threshold_comparison_chart: {e}")
    print(f"  ✗ {e}")


# ── (d) Confusion Matrix @ 0.50 ──────────────────────────────────────────────
print("\n[d] Confusion Matrix @ 0.50...")
try:
    rf_pred_050 = (rf_probs >= 0.50).astype(int)
    cm_050 = confusion_matrix(y1_test, rf_pred_050)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_050, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_050[i, j]), ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if cm_050[i, j] > cm_050.max() / 2 else "black")

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: 0", "Pred: 1"], fontsize=11)
    ax.set_yticklabels(["True: 0", "True: 1"], fontsize=11)
    acc_050 = accuracy_score(y1_test, rf_pred_050)
    f1_050  = f1_score(y1_test, rf_pred_050, zero_division=0)
    ax.set_title(f"Confusion Matrix — RF @ Threshold 0.50\nAcc={acc_050:.2%}  F1={f1_050:.4f}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig("confusion_matrix_rf_050.png")
except Exception as e:
    errors.append(f"confusion_matrix_rf_050: {e}")
    print(f"  ✗ {e}")


# ── (e) Confusion Matrix @ 0.75 ──────────────────────────────────────────────
print("\n[e] Confusion Matrix @ 0.75...")
try:
    rf_pred_075 = (rf_probs >= 0.75).astype(int)
    cm_075 = confusion_matrix(y1_test, rf_pred_075)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_075, interpolation="nearest", cmap="Oranges")
    plt.colorbar(im, ax=ax)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_075[i, j]), ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if cm_075[i, j] > cm_075.max() / 2 else "black")

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: 0", "Pred: 1"], fontsize=11)
    ax.set_yticklabels(["True: 0", "True: 1"], fontsize=11)
    acc_075 = accuracy_score(y1_test, rf_pred_075)
    f1_075  = f1_score(y1_test, rf_pred_075, zero_division=0)
    ax.set_title(f"Confusion Matrix — RF @ Threshold 0.75 (Selected)\nAcc={acc_075:.2%}  F1={f1_075:.4f}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig("confusion_matrix_rf_075.png")
except Exception as e:
    errors.append(f"confusion_matrix_rf_075: {e}")
    print(f"  ✗ {e}")


# ── (f) Cross-Validation F1 Scores ───────────────────────────────────────────
print("\n[f] Cross-Validation F1 Scores...")
try:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    from sklearn.metrics import make_scorer
    f1_scorer = make_scorer(f1_score, zero_division=0)

    models_cv = {
        "Random Forest":       tuned_rf,
        "Decision Tree":       tuned_dt,
        "Logistic Regression": tuned_lr,
    }
    colors_cv = [C_BLUE, C_ORANGE, C_GREEN]

    cv_means, cv_stds, cv_all = [], [], []
    for name, model in models_cv.items():
        scores = cross_val_score(model, X1_train, y1_train, cv=cv,
                                 scoring=f1_scorer, n_jobs=-1)
        cv_means.append(scores.mean())
        cv_stds.append(scores.std())
        cv_all.append(scores)
        print(f"  {name}: mean={scores.mean():.4f} ± {scores.std():.4f}")

    x = np.arange(len(models_cv))
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(x, cv_means, yerr=cv_stds, capsize=6,
                  color=colors_cv, alpha=0.85, edgecolor="black", linewidth=0.8,
                  error_kw=dict(elinewidth=2, ecolor="black"))

    # Scatter individual fold scores
    for i, scores in enumerate(cv_all):
        ax.scatter([i] * len(scores), scores, color="white", edgecolors="black",
                   zorder=5, s=50, linewidth=1.2)

    for bar, mean in zip(bars, cv_means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.005,
                f"{mean:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(list(models_cv.keys()), fontsize=12)
    ax.set_ylabel("F1-Score (5-Fold CV)", fontsize=12)
    ax.set_title("5-Fold Cross-Validation F1 Scores\n(error bars = ±1 std, dots = individual folds)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig("cross_validation_scores.png")
except Exception as e:
    errors.append(f"cross_validation_scores: {e}")
    print(f"  ✗ {e}")
    import traceback; traceback.print_exc()


# ── (g) Model Metrics Comparison ─────────────────────────────────────────────
print("\n[g] Model Metrics Comparison...")
try:
    model_names = ["Random Forest\n(t=0.75)", "Decision Tree\n(t=0.80)", "Logistic Reg.\n(t=0.80)"]
    thresholds_map = [rf_threshold, dt_threshold, lr_threshold]
    probs_map      = [rf_probs, dt_probs, lr_probs]

    metrics_dict = {
        "Precision":          [],
        "Recall":             [],
        "F1-Score":           [],
        "Balanced Accuracy":  [],
    }

    for probs, thresh in zip(probs_map, thresholds_map):
        preds = (probs >= thresh).astype(int)
        metrics_dict["Precision"].append(precision_score(y1_test, preds, zero_division=0))
        metrics_dict["Recall"].append(recall_score(y1_test, preds, zero_division=0))
        metrics_dict["F1-Score"].append(f1_score(y1_test, preds, zero_division=0))
        metrics_dict["Balanced Accuracy"].append(balanced_accuracy_score(y1_test, preds))

    metric_labels = list(metrics_dict.keys())
    n_models = len(model_names)
    n_metrics = len(metric_labels)
    x = np.arange(n_metrics)
    w = 0.22

    offsets = np.linspace(-(n_models - 1) / 2 * w, (n_models - 1) / 2 * w, n_models)
    model_colors = [C_BLUE, C_ORANGE, C_GREEN]

    fig, ax = plt.subplots(figsize=(11, 7))
    for i, (name, color, offset) in enumerate(zip(model_names, model_colors, offsets)):
        values = [metrics_dict[m][i] for m in metric_labels]
        bars = ax.bar(x + offset, values, w, label=name, color=color, alpha=0.85,
                      edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Tuned Model Metrics Comparison — Dataset 2\n(at each model's selected optimal threshold)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig("model_metrics_comparison.png")
except Exception as e:
    errors.append(f"model_metrics_comparison: {e}")
    print(f"  ✗ {e}")


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("VISUALIZATION SUMMARY")
print("=" * 60)
print(f"Successfully generated: {len(generated)}")
for g in generated:
    print(f"  ✓ {g}")

if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors:
        print(f"  ✗ {e}")

# ── Collect test metrics for JSON export ─────────────────────────────────────
rf_pred_050_final = (rf_probs >= 0.50).astype(int)
rf_pred_075_final = (rf_probs >= 0.75).astype(int)

metrics_summary = {
    "model": "Tuned Random Forest",
    "best_params": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced"
    },
    "selected_threshold": rf_threshold,
    "roc_auc": round(roc_auc_score(y1_test, rf_probs), 6),
    "pr_auc": round(average_precision_score(y1_test, rf_probs), 6),
    "test_metrics_at_0.50": {
        "accuracy":          round(accuracy_score(y1_test, rf_pred_050_final), 6),
        "precision":         round(precision_score(y1_test, rf_pred_050_final, zero_division=0), 6),
        "recall":            round(recall_score(y1_test, rf_pred_050_final, zero_division=0), 6),
        "f1_score":          round(f1_score(y1_test, rf_pred_050_final, zero_division=0), 6),
        "balanced_accuracy": round(balanced_accuracy_score(y1_test, rf_pred_050_final), 6),
    },
    "test_metrics_at_0.75": {
        "accuracy":          round(accuracy_score(y1_test, rf_pred_075_final), 6),
        "precision":         round(precision_score(y1_test, rf_pred_075_final, zero_division=0), 6),
        "recall":            round(recall_score(y1_test, rf_pred_075_final, zero_division=0), 6),
        "f1_score":          round(f1_score(y1_test, rf_pred_075_final, zero_division=0), 6),
        "balanced_accuracy": round(balanced_accuracy_score(y1_test, rf_pred_075_final), 6),
    },
    "visualizations_generated": generated,
    "errors": errors
}

summary_path = os.path.join(PROJECT_ROOT, "scratch", "rf_metrics_summary.json")
with open(summary_path, "w") as f:
    json.dump(metrics_summary, f, indent=2)
print(f"\n✓ Metrics summary saved to: {summary_path}")

# Print key metrics
print("\n── RF Test Metrics @ 0.50 ──")
for k, v in metrics_summary["test_metrics_at_0.50"].items():
    print(f"  {k:22s}: {v:.4f}  ({v*100:.2f}%)")

print("\n── RF Test Metrics @ 0.75 ──")
for k, v in metrics_summary["test_metrics_at_0.75"].items():
    print(f"  {k:22s}: {v:.4f}  ({v*100:.2f}%)")

print(f"\n  ROC-AUC : {metrics_summary['roc_auc']:.4f}")
print(f"  PR-AUC  : {metrics_summary['pr_auc']:.4f}")
