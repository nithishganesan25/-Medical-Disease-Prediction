import pandas as pd
from sklearn.metrics import confusion_matrix
from src.model_training import (
    accuracy, precision, recall, f1, balanced_accuracy,
    dt_accuracy, dt_precision, dt_recall, dt_f1, dt_balanced_accuracy,
    rf_accuracy, rf_precision, rf_recall, rf_f1, rf_balanced_accuracy
)
from src.model_training import (
    accuracy1, precision1, recall1, f1_1, balanced_accuracy1,
    dt_accuracy1, dt_precision1, dt_recall1, dt_f1_1,
    dt_balanced_accuracy1,
    rf_accuracy1, rf_precision1, rf_recall1, rf_f1_1,
    rf_balanced_accuracy1
)
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

from src.data_preprocessing import (
    X1_test, y1_test
)

# Load tuned Dataset 2 models
tuned_lr = joblib.load("models/tuned_logistic_regression.pkl")
tuned_dt = joblib.load("models/tuned_decision_tree.pkl")
tuned_rf = joblib.load("models/tuned_random_forest.pkl")

# Model Comparison — Dataset 1
comparison_data1 = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        accuracy,
        dt_accuracy,
        rf_accuracy
    ],
    "Precision": [
        precision,
        dt_precision,
        rf_precision
    ],
    "Recall": [
        recall,
        dt_recall,
        rf_recall
    ],
    "F1-Score": [
        f1,
        dt_f1,
        rf_f1
    ],
    "Balanced Accuracy": [
        balanced_accuracy,
        dt_balanced_accuracy,
        rf_balanced_accuracy
    ]
}

comparison_df1 = pd.DataFrame(comparison_data1)

print("\n--- Dataset 1 Model Comparison ---")
print(comparison_df1)

# Model Comparison — Dataset 2
# Retrieve selected probability thresholds (optimized on training cross-validation data only)
rf_threshold = getattr(tuned_rf, "selected_threshold_", 0.75)
dt_threshold = getattr(tuned_dt, "selected_threshold_", 0.80)
lr_threshold = getattr(tuned_lr, "selected_threshold_", 0.80)

# Predictions using the verified optimal thresholds
tuned_rf_prob = tuned_rf.predict_proba(X1_test)[:, 1]
tuned_rf_pred = (tuned_rf_prob >= rf_threshold).astype(int)

tuned_dt_prob = tuned_dt.predict_proba(X1_test)[:, 1]
tuned_dt_pred = (tuned_dt_prob >= dt_threshold).astype(int)

tuned_lr_prob = tuned_lr.predict_proba(X1_test)[:, 1]
tuned_lr_pred = (tuned_lr_prob >= lr_threshold).astype(int)

# Default 0.50 threshold predictions for baseline comparison
tuned_rf_pred_default = (tuned_rf_prob >= 0.50).astype(int)
tuned_dt_pred_default = (tuned_dt_prob >= 0.50).astype(int)
tuned_lr_pred_default = (tuned_lr_prob >= 0.50).astype(int)

comparison_data2 = {
    "Model": [
        "Tuned Random Forest",
        "Tuned Decision Tree",
        "Tuned Logistic Regression"
    ],
    "Accuracy": [
        accuracy_score(y1_test, tuned_rf_pred),
        accuracy_score(y1_test, tuned_dt_pred),
        accuracy_score(y1_test, tuned_lr_pred)
    ],
    "Precision": [
        precision_score(y1_test, tuned_rf_pred, zero_division=0),
        precision_score(y1_test, tuned_dt_pred, zero_division=0),
        precision_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "Recall": [
        recall_score(y1_test, tuned_rf_pred, zero_division=0),
        recall_score(y1_test, tuned_dt_pred, zero_division=0),
        recall_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "F1-Score": [
        f1_score(y1_test, tuned_rf_pred, zero_division=0),
        f1_score(y1_test, tuned_dt_pred, zero_division=0),
        f1_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "Balanced Accuracy": [
        balanced_accuracy_score(y1_test, tuned_rf_pred),
        balanced_accuracy_score(y1_test, tuned_dt_pred),
        balanced_accuracy_score(y1_test, tuned_lr_pred)
    ]
}

comparison_df2 = pd.DataFrame(comparison_data2)
comparison_df2 = comparison_df2.sort_values(
    by="F1-Score",
    ascending=False
)

print("\n--- Tuned Dataset 2 Model Comparison (Selected Optimal Thresholds) ---")
print(comparison_df2.to_string(index=False))

# Side-by-side threshold comparison table (Default 0.50 vs Selected Threshold)
threshold_comparison_data = {
    "Model": [
        "Random Forest @ 0.50",
        f"Random Forest @ {rf_threshold} (Selected)",
        "Decision Tree @ 0.50",
        f"Decision Tree @ {dt_threshold} (Selected)",
        "Logistic Regression @ 0.50",
        f"Logistic Regression @ {lr_threshold} (Selected)"
    ],
    "Accuracy": [
        accuracy_score(y1_test, tuned_rf_pred_default),
        accuracy_score(y1_test, tuned_rf_pred),
        accuracy_score(y1_test, tuned_dt_pred_default),
        accuracy_score(y1_test, tuned_dt_pred),
        accuracy_score(y1_test, tuned_lr_pred_default),
        accuracy_score(y1_test, tuned_lr_pred)
    ],
    "Precision": [
        precision_score(y1_test, tuned_rf_pred_default, zero_division=0),
        precision_score(y1_test, tuned_rf_pred, zero_division=0),
        precision_score(y1_test, tuned_dt_pred_default, zero_division=0),
        precision_score(y1_test, tuned_dt_pred, zero_division=0),
        precision_score(y1_test, tuned_lr_pred_default, zero_division=0),
        precision_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "Recall": [
        recall_score(y1_test, tuned_rf_pred_default, zero_division=0),
        recall_score(y1_test, tuned_rf_pred, zero_division=0),
        recall_score(y1_test, tuned_dt_pred_default, zero_division=0),
        recall_score(y1_test, tuned_dt_pred, zero_division=0),
        recall_score(y1_test, tuned_lr_pred_default, zero_division=0),
        recall_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "F1-Score": [
        f1_score(y1_test, tuned_rf_pred_default, zero_division=0),
        f1_score(y1_test, tuned_rf_pred, zero_division=0),
        f1_score(y1_test, tuned_dt_pred_default, zero_division=0),
        f1_score(y1_test, tuned_dt_pred, zero_division=0),
        f1_score(y1_test, tuned_lr_pred_default, zero_division=0),
        f1_score(y1_test, tuned_lr_pred, zero_division=0)
    ],
    "Balanced Accuracy": [
        balanced_accuracy_score(y1_test, tuned_rf_pred_default),
        balanced_accuracy_score(y1_test, tuned_rf_pred),
        balanced_accuracy_score(y1_test, tuned_dt_pred_default),
        balanced_accuracy_score(y1_test, tuned_dt_pred),
        balanced_accuracy_score(y1_test, tuned_lr_pred_default),
        balanced_accuracy_score(y1_test, tuned_lr_pred)
    ]
}
threshold_comparison_df = pd.DataFrame(threshold_comparison_data)

print("\n--- Threshold Comparison: Default 0.50 vs Selected Threshold ---")
print(threshold_comparison_df.to_string(index=False))

# -------- Final Confusion Matrices: Dataset 2 --------
print("\n--- Final Confusion Matrices: Dataset 2 (Selected Thresholds) ---")

print(f"\nTuned Random Forest (Threshold = {rf_threshold}):")
print(confusion_matrix(y1_test, tuned_rf_pred))

print(f"\nTuned Decision Tree (Threshold = {dt_threshold}):")
print(confusion_matrix(y1_test, tuned_dt_pred))

print(f"\nTuned Logistic Regression (Threshold = {lr_threshold}):")
print(confusion_matrix(y1_test, tuned_lr_pred))
