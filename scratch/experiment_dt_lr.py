import sys
import os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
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

print("=== Starting DT & LR Experiments ===", flush=True)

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
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        m = model_fn()
        m.fit(X_tr, y_tr)
        val_prob = m.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = val_prob
    return oof_probs

# 1. Logistic Regression configs
lr_configs = [
    {"name": "LR_Baseline_Tuned (C=0.01, balanced)", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=42))])},
    {"name": "LR_C=0.1_balanced", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))])},
    {"name": "LR_C=1.0_balanced", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42))])},
    {"name": "LR_C=1.0_unweighted", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight=None, max_iter=1000, random_state=42))])},
    {"name": "LR_C=1.0_weight_1:3", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight={0: 1, 1: 3}, max_iter=1000, random_state=42))])},
    {"name": "LR_C=1.0_weight_1:4", "fn": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight={0: 1, 1: 4}, max_iter=1000, random_state=42))])},
]

lr_results = []
for config in lr_configs:
    print(f"Running CV for {config['name']}...", flush=True)
    oof_probs = get_oof_predictions(config["fn"], X1_train, y1_train, cv)
    thresh_df = evaluate_thresholds(y1_train, oof_probs)
    
    # default 0.50
    default_row = thresh_df[thresh_df["threshold"] == 0.50].iloc[0]
    
    # best F1 with recall >= 0.70
    valid_thresh = thresh_df[thresh_df["recall"] >= 0.70]
    best_row = valid_thresh.sort_values(by="f1", ascending=False).iloc[0] if len(valid_thresh) > 0 else thresh_df.sort_values(by="f1", ascending=False).iloc[0]
    
    lr_results.append({
        "Model": config["name"],
        "Default_0.5_Prec": default_row["precision"],
        "Default_0.5_Rec": default_row["recall"],
        "Default_0.5_F1": default_row["f1"],
        "Default_0.5_BalAcc": default_row["balanced_accuracy"],
        "Best_Thresh": best_row["threshold"],
        "Opt_Prec": best_row["precision"],
        "Opt_Rec": best_row["recall"],
        "Opt_F1": best_row["f1"],
        "Opt_BalAcc": best_row["balanced_accuracy"],
        "OOF_AUC": roc_auc_score(y1_train, oof_probs),
        "OOF_AP": average_precision_score(y1_train, oof_probs)
    })

print("\n=== LOGISTIC REGRESSION CV RESULTS ===", flush=True)
lr_df = pd.DataFrame(lr_results)
print(lr_df.to_string(index=False), flush=True)
lr_df.to_csv("scratch/lr_cv_results.csv", index=False)

# 2. Decision Tree configs
dt_configs = [
    {"name": "DT_Baseline_Tuned (depth=10, balanced)", "params": {"max_depth": 10, "class_weight": "balanced", "random_state": 42}},
    {"name": "DT_depth=8_balanced", "params": {"max_depth": 8, "class_weight": "balanced", "random_state": 42}},
    {"name": "DT_depth=6_balanced", "params": {"max_depth": 6, "class_weight": "balanced", "random_state": 42}},
    {"name": "DT_depth=8_minleaf=20_balanced", "params": {"max_depth": 8, "min_samples_leaf": 20, "class_weight": "balanced", "random_state": 42}},
    {"name": "DT_depth=8_unweighted", "params": {"max_depth": 8, "class_weight": None, "random_state": 42}},
    {"name": "DT_depth=6_unweighted", "params": {"max_depth": 6, "class_weight": None, "random_state": 42}},
    {"name": "DT_depth=8_weight_1:3", "params": {"max_depth": 8, "class_weight": {0: 1, 1: 3}, "random_state": 42}},
    {"name": "DT_depth=8_weight_1:4", "params": {"max_depth": 8, "class_weight": {0: 1, 1: 4}, "random_state": 42}},
]

dt_results = []
for config in dt_configs:
    print(f"Running CV for {config['name']}...", flush=True)
    oof_probs = get_oof_predictions(lambda: DecisionTreeClassifier(**config["params"]), X1_train, y1_train, cv)
    thresh_df = evaluate_thresholds(y1_train, oof_probs)
    
    default_row = thresh_df[thresh_df["threshold"] == 0.50].iloc[0]
    valid_thresh = thresh_df[thresh_df["recall"] >= 0.70]
    best_row = valid_thresh.sort_values(by="f1", ascending=False).iloc[0] if len(valid_thresh) > 0 else thresh_df.sort_values(by="f1", ascending=False).iloc[0]
    
    dt_results.append({
        "Model": config["name"],
        "Default_0.5_Prec": default_row["precision"],
        "Default_0.5_Rec": default_row["recall"],
        "Default_0.5_F1": default_row["f1"],
        "Default_0.5_BalAcc": default_row["balanced_accuracy"],
        "Best_Thresh": best_row["threshold"],
        "Opt_Prec": best_row["precision"],
        "Opt_Rec": best_row["recall"],
        "Opt_F1": best_row["f1"],
        "Opt_BalAcc": best_row["balanced_accuracy"],
        "OOF_AUC": roc_auc_score(y1_train, oof_probs),
        "OOF_AP": average_precision_score(y1_train, oof_probs)
    })

print("\n=== DECISION TREE CV RESULTS ===", flush=True)
dt_df = pd.DataFrame(dt_results)
print(dt_df.to_string(index=False), flush=True)
dt_df.to_csv("scratch/dt_cv_results.csv", index=False)

print("\nAll DT & LR CV experiments completed successfully!", flush=True)

