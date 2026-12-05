import sys
import os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.data_preprocessing import X1_train, y1_train, X1_test, y1_test

print("=== Evaluating Models on Untouched Test Set ===", flush=True)

# Metrics function
def calc_metrics(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    res = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }
    if y_prob is not None:
        res["ROC_AUC"] = roc_auc_score(y_true, y_prob)
        res["PR_AUC"] = average_precision_score(y_true, y_prob)
    return res

results = []

# --- 1. EXISTING SAVED MODELS ---
saved_rf = joblib.load("models/tuned_random_forest.pkl")
saved_dt = joblib.load("models/tuned_decision_tree.pkl")
saved_lr = joblib.load("models/tuned_logistic_regression.pkl")

# Baseline RF from model_training.py (depth=10, balanced)
base_rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, class_weight="balanced", random_state=42)
base_rf.fit(X1_train, y1_train)

# Existing Baseline RF @ 0.50
prob_base_rf = base_rf.predict_proba(X1_test)[:, 1]
pred_base_rf_05 = (prob_base_rf >= 0.50).astype(int)
m = calc_metrics(y1_test, pred_base_rf_05, prob_base_rf)
results.append({"Model": "RF Baseline (depth=10, balanced)", "Threshold": 0.50, "Status": "Baseline", **m})

# Baseline RF @ CV-selected threshold (0.60, 0.70, 0.75, 0.80)
for t in [0.60, 0.70, 0.75, 0.80]:
    pred = (prob_base_rf >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_base_rf)
    results.append({"Model": "RF Baseline (depth=10, balanced)", "Threshold": t, "Status": f"Baseline @ {t}", **m})

# Saved Tuned RF (depth=None, balanced) @ 0.50
prob_saved_rf = saved_rf.predict_proba(X1_test)[:, 1]
pred_saved_rf_05 = (prob_saved_rf >= 0.50).astype(int)
m = calc_metrics(y1_test, pred_saved_rf_05, prob_saved_rf)
results.append({"Model": "RF Existing Tuned (depth=None, balanced)", "Threshold": 0.50, "Status": "Existing Tuned", **m})

# Saved Tuned RF @ CV-selected threshold 0.65
pred_saved_rf_opt = (prob_saved_rf >= 0.65).astype(int)
m = calc_metrics(y1_test, pred_saved_rf_opt, prob_saved_rf)
results.append({"Model": "RF Existing Tuned (depth=None, balanced)", "Threshold": 0.65, "Status": "Existing Tuned @ 0.65", **m})

# --- CANDIDATE IMPROVED RANDOM FORESTS ---
# Candidate 1: RF_Balanced (depth=15, min_samples_leaf=2, min_samples_split=5)
rf_cand1 = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
rf_cand1.fit(X1_train, y1_train)
prob_cand1 = rf_cand1.predict_proba(X1_test)[:, 1]

pred_c1_05 = (prob_cand1 >= 0.50).astype(int)
m = calc_metrics(y1_test, pred_c1_05, prob_cand1)
results.append({"Model": "RF Improved Candidate 1 (depth=15, leaf=2, balanced)", "Threshold": 0.50, "Status": "Candidate", **m})

for t in [0.65, 0.70, 0.75]:
    pred = (prob_cand1 >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_cand1)
    results.append({"Model": "RF Improved Candidate 1 (depth=15, leaf=2, balanced)", "Threshold": t, "Status": f"Candidate @ {t}", **m})

# Candidate 2: RF_CustomWeight (depth=15, leaf=2, class_weight={0: 1, 1: 4})
rf_cand2 = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, class_weight={0: 1, 1: 4}, random_state=42, n_jobs=-1)
rf_cand2.fit(X1_train, y1_train)
prob_cand2 = rf_cand2.predict_proba(X1_test)[:, 1]

pred_c2_05 = (prob_cand2 >= 0.50).astype(int)
m = calc_metrics(y1_test, pred_c2_05, prob_cand2)
results.append({"Model": "RF Improved Candidate 2 (depth=15, leaf=2, weight=1:4)", "Threshold": 0.50, "Status": "Candidate", **m})

for t in [0.55, 0.60]:
    pred = (prob_cand2 >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_cand2)
    results.append({"Model": "RF Improved Candidate 2 (depth=15, leaf=2, weight=1:4)", "Threshold": t, "Status": f"Candidate @ {t}", **m})

# Candidate 3: RF_CustomWeight (depth=15, leaf=2, class_weight={0: 1, 1: 3})
rf_cand3 = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, class_weight={0: 1, 1: 3}, random_state=42, n_jobs=-1)
rf_cand3.fit(X1_train, y1_train)
prob_cand3 = rf_cand3.predict_proba(X1_test)[:, 1]

pred_c3_05 = (prob_cand3 >= 0.50).astype(int)
m = calc_metrics(y1_test, pred_c3_05, prob_cand3)
results.append({"Model": "RF Improved Candidate 3 (depth=15, leaf=2, weight=1:3)", "Threshold": 0.50, "Status": "Candidate", **m})

# --- DECISION TREE EVALUATION ---
prob_saved_dt = saved_dt.predict_proba(X1_test)[:, 1]
pred_saved_dt_05 = saved_dt.predict(X1_test)
m = calc_metrics(y1_test, pred_saved_dt_05, prob_saved_dt)
results.append({"Model": "DT Existing Tuned (depth=10, balanced)", "Threshold": 0.50, "Status": "Existing Tuned", **m})

for t in [0.70, 0.75, 0.80, 0.85]:
    pred = (prob_saved_dt >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_saved_dt)
    results.append({"Model": "DT Existing Tuned (depth=10, balanced)", "Threshold": t, "Status": f"Existing Tuned @ {t}", **m})

# DT Candidate: depth=8, weight=1:4
dt_cand = DecisionTreeClassifier(max_depth=8, class_weight={0: 1, 1: 4}, random_state=42)
dt_cand.fit(X1_train, y1_train)
prob_dt_cand = dt_cand.predict_proba(X1_test)[:, 1]
for t in [0.50, 0.65, 0.70]:
    pred = (prob_dt_cand >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_dt_cand)
    results.append({"Model": "DT Improved Candidate (depth=8, weight=1:4)", "Threshold": t, "Status": f"Candidate @ {t}", **m})

# --- LOGISTIC REGRESSION EVALUATION ---
prob_saved_lr = saved_lr.predict_proba(X1_test)[:, 1]
pred_saved_lr_05 = saved_lr.predict(X1_test)
m = calc_metrics(y1_test, pred_saved_lr_05, prob_saved_lr)
results.append({"Model": "LR Existing Tuned (C=0.01, balanced)", "Threshold": 0.50, "Status": "Existing Tuned", **m})

for t in [0.70, 0.75, 0.80]:
    pred = (prob_saved_lr >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_saved_lr)
    results.append({"Model": "LR Existing Tuned (C=0.01, balanced)", "Threshold": t, "Status": f"Existing Tuned @ {t}", **m})

# LR Candidate: C=1.0, weight=1:3
lr_cand = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight={0: 1, 1: 3}, max_iter=1000, random_state=42))])
lr_cand.fit(X1_train, y1_train)
prob_lr_cand = lr_cand.predict_proba(X1_test)[:, 1]
for t in [0.50, 0.55, 0.60]:
    pred = (prob_lr_cand >= t).astype(int)
    m = calc_metrics(y1_test, pred, prob_lr_cand)
    results.append({"Model": "LR Improved Candidate (C=1.0, weight=1:3)", "Threshold": t, "Status": f"Candidate @ {t}", **m})

res_df = pd.DataFrame(results)
print("\n=== TEST SET EVALUATION RESULTS ===", flush=True)
print(res_df.to_string(index=False), flush=True)
res_df.to_csv("scratch/test_evaluation_results.csv", index=False)
print("\nSaved scratch/test_evaluation_results.csv", flush=True)

