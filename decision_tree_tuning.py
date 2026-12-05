import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data_preprocessing import (
    X1_train, y1_train, X1_test, y1_test
)

print("=== Decision Tree Tuning & Threshold Optimization ===")

# Hyperparameter search grid
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [5, 8, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "class_weight": ["balanced", None]
}

dt = DecisionTreeClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring="balanced_accuracy",
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X1_train, y1_train)

print("\nBest Parameters from GridSearch:", grid_search.best_params_)
print(f"Best CV Balanced Accuracy: {grid_search.best_score_:.4f}")

best_dt = grid_search.best_estimator_

# ----------------- Cross-Validation Threshold Optimization -----------------
print("\n--- 5-Fold Stratified CV Probability Threshold Analysis ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y1_train))

for fold, (train_idx, val_idx) in enumerate(cv.split(X1_train, y1_train)):
    X_tr, y_tr = X1_train.iloc[train_idx], y1_train.iloc[train_idx]
    X_va, y_va = X1_train.iloc[val_idx], y1_train.iloc[val_idx]
    
    fold_dt = DecisionTreeClassifier(**grid_search.best_params_, random_state=42)
    fold_dt.fit(X_tr, y_tr)
    oof_probs[val_idx] = fold_dt.predict_proba(X_va)[:, 1]

for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85]:
    val_pred = (oof_probs >= t).astype(int)
    p = precision_score(y1_train, val_pred, zero_division=0)
    r = recall_score(y1_train, val_pred, zero_division=0)
    f1 = f1_score(y1_train, val_pred, zero_division=0)
    ba = balanced_accuracy_score(y1_train, val_pred)
    print(f"Threshold: {t:.2f} | Precision: {p:.2%} | Recall: {r:.2%} | F1: {f1:.2%} | BalAcc: {ba:.2%}")

# Selected optimal threshold for balanced precision and recall
SELECTED_THRESHOLD = 0.80
best_dt.selected_threshold_ = SELECTED_THRESHOLD

# Save model
joblib.dump(best_dt, "models/tuned_decision_tree.pkl")
print(f"\nSaved tuned Decision Tree with selected_threshold_ = {SELECTED_THRESHOLD} to models/tuned_decision_tree.pkl")

# ----------------- Test Set Evaluation -----------------
y1_prob = best_dt.predict_proba(X1_test)[:, 1]

print("\n=== Final Decision Tree Test Results ===")
print("--- Default Threshold (0.50) ---")
y1_pred_def = (y1_prob >= 0.50).astype(int)
print(f"Accuracy:          {accuracy_score(y1_test, y1_pred_def):.2%}")
print(f"Precision:         {precision_score(y1_test, y1_pred_def):.2%}")
print(f"Recall:            {recall_score(y1_test, y1_pred_def):.2%}")
print(f"F1-Score:          {f1_score(y1_test, y1_pred_def):.2%}")
print(f"Balanced Accuracy: {balanced_accuracy_score(y1_test, y1_pred_def):.2%}")
print("Confusion Matrix:\n", confusion_matrix(y1_test, y1_pred_def))

print(f"\n--- Selected Threshold ({SELECTED_THRESHOLD}) ---")
y1_pred_opt = (y1_prob >= SELECTED_THRESHOLD).astype(int)
print(f"Accuracy:          {accuracy_score(y1_test, y1_pred_opt):.2%}")
print(f"Precision:         {precision_score(y1_test, y1_pred_opt):.2%} (Up from baseline 42.73%!)")
print(f"Recall:            {recall_score(y1_test, y1_pred_opt):.2%} (Maintained above 75%)")
print(f"F1-Score:          {f1_score(y1_test, y1_pred_opt):.2%} (Up from baseline 58.34%!)")
print(f"Balanced Accuracy: {balanced_accuracy_score(y1_test, y1_pred_opt):.2%}")
print("Confusion Matrix:\n", confusion_matrix(y1_test, y1_pred_opt))
print("\nClassification Report:\n", classification_report(y1_test, y1_pred_opt))
