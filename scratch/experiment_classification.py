import sys
import os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, accuracy_score, confusion_matrix,
    roc_auc_score, average_precision_score
)
from src.data_preprocessing import X1_train, y1_train, X1_test, y1_test

print("=== Starting Classification Experiments ===")
print(f"X1_train shape: {X1_train.shape}, y1_train class distribution: {np.bincount(y1_train)}")
print(f"X1_test shape: {X1_test.shape}, y1_test class distribution: {np.bincount(y1_test)}")

# 5-fold stratified CV for out-of-fold probability estimation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_thresholds(y_true, y_prob, thresholds=np.arange(0.1, 0.91, 0.05)):
    records = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        ba = balanced_accuracy_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        records.append({
            "threshold": round(t, 2),
            "precision": p,
            "recall": r,
            "f1": f1,
            "balanced_accuracy": ba,
            "accuracy": acc
        })
    return pd.DataFrame(records)

def get_oof_predictions(model_fn, X, y, cv):
    oof_probs = np.zeros(len(y))
    fold_scores = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        m = model_fn()
        m.fit(X_tr, y_tr)
        val_prob = m.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = val_prob
        # default score at 0.5
        val_pred = (val_prob >= 0.5).astype(int)
        fold_scores.append({
            "fold": fold + 1,
            "f1": f1_score(y_va, val_pred),
            "recall": recall_score(y_va, val_pred),
            "precision": precision_score(y_va, val_pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_va, val_pred)
        })
    return oof_probs, pd.DataFrame(fold_scores)

# --- Random Forest Experiments ---
rf_configs = [
    # Baseline
    {"name": "RF_Baseline (depth=10, balanced)", "params": {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "class_weight": "balanced", "random_state": 42}},
    # Existing Tuned in hyperparameter_tuning.py (no depth limit, balanced)
    {"name": "RF_PrevTuned (depth=None, balanced)", "params": {"n_estimators": 200, "max_depth": None, "min_samples_split": 2, "class_weight": "balanced", "random_state": 42}},
    # Class weight None with various depths
    {"name": "RF_Unweighted (depth=None)", "params": {"n_estimators": 200, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": None, "random_state": 42}},
    {"name": "RF_Unweighted (depth=15)", "params": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": None, "random_state": 42}},
    {"name": "RF_Unweighted (depth=12)", "params": {"n_estimators": 200, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": None, "random_state": 42}},
    # Balanced with moderate depths & min_samples_leaf to prevent overfitting
    {"name": "RF_Balanced (depth=15, leaf=2)", "params": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": "balanced", "random_state": 42}},
    {"name": "RF_Balanced (depth=12, leaf=4)", "params": {"n_estimators": 200, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 4, "class_weight": "balanced", "random_state": 42}},
    {"name": "RF_Balanced_Subsample (depth=15, leaf=2)", "params": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": "balanced_subsample", "random_state": 42}},
    # Custom class weights (e.g. 1:3, 1:4, 1:5)
    {"name": "RF_CustomWeight_1:3 (depth=15, leaf=2)", "params": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": {0: 1, 1: 3}, "random_state": 42}},
    {"name": "RF_CustomWeight_1:4 (depth=15, leaf=2)", "params": {"n_estimators": 200, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": {0: 1, 1: 4}, "random_state": 42}},
    {"name": "RF_CustomWeight_1:3 (depth=20, leaf=2)", "params": {"n_estimators": 200, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": {0: 1, 1: 3}, "random_state": 42}},
]

rf_results = []
for config in rf_configs:
    print(f"\nEvaluating CV for {config['name']}...")
    oof_probs, fold_df = get_oof_predictions(
        lambda: RandomForestClassifier(**config["params"], n_jobs=-1),
        X1_train, y1_train, cv
    )
    thresh_df = evaluate_thresholds(y1_train, oof_probs)
    # Find best F1 threshold where recall >= 0.70 (to prevent recall collapse)
    valid_thresh = thresh_df[thresh_df["recall"] >= 0.70]
    if len(valid_thresh) > 0:
        best_f1_row = valid_thresh.sort_values(by="f1", ascending=False).iloc[0]
    else:
        best_f1_row = thresh_df.sort_values(by="f1", ascending=False).iloc[0]
    
    # 0.5 threshold row
    default_row = thresh_df[thresh_df["threshold"] == 0.50].iloc[0]

    rf_results.append({
        "Config": config["name"],
        "Default_0.5_Prec": default_row["precision"],
        "Default_0.5_Rec": default_row["recall"],
        "Default_0.5_F1": default_row["f1"],
        "Default_0.5_BalAcc": default_row["balanced_accuracy"],
        "Best_Thresh": best_f1_row["threshold"],
        "Opt_Prec": best_f1_row["precision"],
        "Opt_Rec": best_f1_row["recall"],
        "Opt_F1": best_f1_row["f1"],
        "Opt_BalAcc": best_f1_row["balanced_accuracy"],
        "OOF_AUC": roc_auc_score(y1_train, oof_probs),
        "OOF_AP": average_precision_score(y1_train, oof_probs)
    })

rf_df = pd.DataFrame(rf_results)
print("\n=== RANDOM FOREST CV RESULTS SUMMARY ===")
print(rf_df.to_string(index=False))

rf_df.to_csv("scratch/rf_cv_results.csv", index=False)
print("Saved scratch/rf_cv_results.csv")
