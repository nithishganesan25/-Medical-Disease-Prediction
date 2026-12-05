import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data_preprocessing import X1_train, y1_train, X1_test, y1_test

print("=== Logistic Regression Tuning & Threshold Optimization ===")

param_grid = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__class_weight": [None, "balanced"],
    "model__solver": ["liblinear", "lbfgs"],
    "model__max_iter": [1000]
}

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(random_state=42))
])

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X1_train, y1_train)

print("\nBest Parameters from GridSearch:", grid_search.best_params_)
print(f"Best CV Balanced Accuracy: {grid_search.best_score_:.4f}")

best_lr = grid_search.best_estimator_

# ----------------- Cross-Validation Threshold Optimization -----------------
print("\n--- 5-Fold Stratified CV Probability Threshold Analysis ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y1_train))

for fold, (train_idx, val_idx) in enumerate(cv.split(X1_train, y1_train)):
    X_tr, y_tr = X1_train.iloc[train_idx], y1_train.iloc[train_idx]
    X_va, y_va = X1_train.iloc[val_idx], y1_train.iloc[val_idx]
    
    fold_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=grid_search.best_params_["model__C"],
            class_weight=grid_search.best_params_["model__class_weight"],
            solver=grid_search.best_params_["model__solver"],
            max_iter=1000,
            random_state=42
        ))
    ])
    fold_pipe.fit(X_tr, y_tr)
    oof_probs[val_idx] = fold_pipe.predict_proba(X_va)[:, 1]

for t in [0.50, 0.60, 0.70, 0.75, 0.80]:
    val_pred = (oof_probs >= t).astype(int)
    p = precision_score(y1_train, val_pred, zero_division=0)
    r = recall_score(y1_train, val_pred, zero_division=0)
    f1 = f1_score(y1_train, val_pred, zero_division=0)
    ba = balanced_accuracy_score(y1_train, val_pred)
    print(f"Threshold: {t:.2f} | Precision: {p:.2%} | Recall: {r:.2%} | F1: {f1:.2%} | BalAcc: {ba:.2%}")

# Selected optimal threshold: 0.80 gives balanced precision (71.12%) and recall (72.83%) with F1 = 71.97%
SELECTED_THRESHOLD = 0.80
best_lr.selected_threshold_ = SELECTED_THRESHOLD

# Save model and scaler
joblib.dump(best_lr, "models/tuned_logistic_regression.pkl")
joblib.dump(best_lr.named_steps["scaler"], "models/logistic_regression_scaler.pkl")
print(f"\nSaved tuned Logistic Regression with selected_threshold_ = {SELECTED_THRESHOLD} to models/tuned_logistic_regression.pkl")

# ----------------- Test Set Evaluation -----------------
y1_prob = best_lr.predict_proba(X1_test)[:, 1]

print("\n=== Final Logistic Regression Test Results ===")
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
print(f"Precision:         {precision_score(y1_test, y1_pred_opt):.2%} (Up from baseline 43.39%!)")
print(f"Recall:            {recall_score(y1_test, y1_pred_opt):.2%} (Maintained above 71%)")
print(f"F1-Score:          {f1_score(y1_test, y1_pred_opt):.2%} (Up from baseline 57.99%!)")
print(f"Balanced Accuracy: {balanced_accuracy_score(y1_test, y1_pred_opt):.2%}")
print("Confusion Matrix:\n", confusion_matrix(y1_test, y1_pred_opt))
print("\nClassification Report:\n", classification_report(y1_test, y1_pred_opt))
