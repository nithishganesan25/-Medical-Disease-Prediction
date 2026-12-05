import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model_comparison import comparison_df1, comparison_df2
import pandas as pd
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix
from src.data_preprocessing import (
    X1_train, y1_train, X1_test, y1_test
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import roc_curve, roc_auc_score

#-----------Dataset1------------
accuracy_df1 = comparison_df1[["Model", "Accuracy"]]
balanced_df1 = comparison_df1[["Model", "Balanced Accuracy"]]

metrics_df1 = comparison_df1[
    ["Model", "Precision", "Recall", "F1-Score"]
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    accuracy_df1["Model"],
    accuracy_df1["Accuracy"]
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2%}",
        ha="center",
        va="bottom"
    )

plt.title("Dataset 1 - Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset1_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))

bars = plt.bar(
    balanced_df1["Model"],
    balanced_df1["Balanced Accuracy"]
)
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2%}",
        ha="center",
        va="bottom"
    )

plt.title("Dataset 1 - Balanced Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Balanced Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset1_balanced_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()

metrics_df1.plot(
    x="Model",
    y=["Precision", "Recall", "F1-Score"],
    kind="bar",
    figsize=(10, 6)
)
plt.title("Dataset 1 - Precision, Recall and F1-Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset1_metrics.png", dpi=300, bbox_inches="tight")
plt.show()

#---------------Dataset2----------------

accuracy_df2 = comparison_df2[["Model", "Accuracy"]]
balanced_df2 = comparison_df2[["Model", "Balanced Accuracy"]]
metrics_df2 = comparison_df2[
    ["Model", "Precision", "Recall", "F1-Score"]
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    accuracy_df2["Model"],
    accuracy_df2["Accuracy"]
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2%}",
        ha="center",
        va="bottom"
    )

plt.title("Dataset 2 - Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset2_accuracy.png", dpi=300, bbox_inches="tight")
plt.savefig("outputs/visualizations/dataset2_accuracy.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 5))

bars = plt.bar(
    balanced_df2["Model"],
    balanced_df2["Balanced Accuracy"]
)
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2%}",
        ha="center",
        va="bottom"
    )
plt.title("Dataset 2 - Balanced Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Balanced Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset2_balanced_accuracy.png", dpi=300, bbox_inches="tight")
plt.savefig("outputs/visualizations/dataset2_balanced_accuracy.png", dpi=300, bbox_inches="tight")
plt.close()

metrics_df2.plot(
    x="Model",
    y=["Precision", "Recall", "F1-Score"],
    kind="bar",
    figsize=(10, 6)
)
plt.title("Dataset 2 - Precision, Recall and F1-Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("dataset2_metrics.png", dpi=300, bbox_inches="tight")
plt.savefig("outputs/visualizations/dataset2_metrics.png", dpi=300, bbox_inches="tight")
plt.close()

# -------- Dataset 2: Confusion Matrix Heatmaps --------

tuned_lr = joblib.load("models/tuned_logistic_regression.pkl")
tuned_dt = joblib.load("models/tuned_decision_tree.pkl")
tuned_rf = joblib.load("models/tuned_random_forest.pkl")

# Use verified optimal probability thresholds
rf_threshold = getattr(tuned_rf, "selected_threshold_", 0.75)
dt_threshold = getattr(tuned_dt, "selected_threshold_", 0.80)
lr_threshold = getattr(tuned_lr, "selected_threshold_", 0.80)

print("\nRandom Forest Probability Output (first 5 samples):")
print(tuned_rf.predict_proba(X1_test[:5]))

predictions = {
    "Tuned Logistic Regression": (tuned_lr.predict_proba(X1_test)[:, 1] >= lr_threshold).astype(int),
    "Tuned Decision Tree": (tuned_dt.predict_proba(X1_test)[:, 1] >= dt_threshold).astype(int),
    "Tuned Random Forest": (tuned_rf.predict_proba(X1_test)[:, 1] >= rf_threshold).astype(int)
}

for model_name, y_pred in predictions.items():
    cm = confusion_matrix(y1_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"]
    )

    plt.title(f"Dataset 2 - {model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        f"dataset2_{filename}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
        f"outputs/visualizations/dataset2_{filename}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()



# -------- Dataset 2: Error Analysis --------

from sklearn.metrics import confusion_matrix

print("\n-------- ML Error Analysis --------")

for model_name, y_pred in predictions.items():

    tn, fp, fn, tp = confusion_matrix(
        y1_test, y_pred
    ).ravel()

    print(f"\n{model_name}")
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

# -------- Correlation Heatmaps --------

# Load the cleaned datasets
df_corr1 = pd.read_csv(
    "dataset/diabetes_dataset1_cleaned.csv"
)

df_corr2 = pd.read_csv(
    "dataset/diabetes_dataset2_cleaned.csv"
)

# Encode Dataset 1
df_corr1["class"] = df_corr1["class"].map(
    {"Positive": 1, "Negative": 0}
)

df_corr1 = pd.get_dummies(
    df_corr1,
    columns=["Gender"],
    dtype=int
)

# Convert Yes/No columns to numeric values
for column in df_corr1.columns:
    if df_corr1[column].dtype == "object":
        df_corr1[column] = df_corr1[column].map(
            {"Yes": 1, "No": 0}
        ).fillna(df_corr1[column])

# Encode Dataset 2
df_corr2 = pd.get_dummies(
    df_corr2,
    columns=["gender", "smoking_history"],
    dtype=int
)

# Dataset 1 heatmap
plt.figure(figsize=(14, 10))

sns.heatmap(
    df_corr1.corr(numeric_only=True),
    cmap="coolwarm",
    center=0
)

plt.title("Dataset 1 - Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("dataset1_correlation_heatmap.png", dpi=300)
plt.show()

# Dataset 2 heatmap
plt.figure(figsize=(14, 10))

sns.heatmap(
    df_corr2.corr(numeric_only=True),
    cmap="coolwarm",
    center=0
)

plt.title("Dataset 2 - Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("dataset2_correlation_heatmap.png", dpi=300)
plt.show()

# -------- Cross-Validation Comparison --------

cv_models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

cv_scores = [0.884757, 0.901988, 0.905183]

plt.figure(figsize=(8, 5))

bars = plt.bar(cv_models, cv_scores)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2%}",
        ha="center",
        va="bottom"
    )

plt.title("Dataset 2 - Cross-Validation Balanced Accuracy")
plt.xlabel("Tuned Machine Learning Models")
plt.ylabel("Cross-Validation Balanced Accuracy")

plt.ylim(0.80, 1.0)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "dataset2_cross_validation_balanced_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -------- Five-Fold Cross-Validation --------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Logistic Regression": tuned_lr,
    "Decision Tree": tuned_dt,
    "Random Forest": tuned_rf
}


# -------- Overfitting Testing: Training vs Test --------

from sklearn.metrics import balanced_accuracy_score

overfitting_results = []

for model_name, model in models.items():

    # Training predictions
    train_predictions = model.predict(X1_train)

    # Test predictions
    test_predictions = model.predict(X1_test)

    # Balanced accuracy
    train_balanced_accuracy = balanced_accuracy_score(
        y1_train, train_predictions
    )

    test_balanced_accuracy = balanced_accuracy_score(
        y1_test, test_predictions
    )

    difference = (
        train_balanced_accuracy - test_balanced_accuracy
    )

    overfitting_results.append({
        "Model": model_name,
        "Training Balanced Accuracy": train_balanced_accuracy,
        "Test Balanced Accuracy": test_balanced_accuracy,
        "Difference": difference
    })

overfitting_df = pd.DataFrame(overfitting_results)

print("\n-------- Overfitting Testing Results --------")
print(overfitting_df.to_string(index=False))


# -------- Overfitting Comparison Visualization --------

overfitting_df.plot(
    x="Model",
    y=[
        "Training Balanced Accuracy",
        "Test Balanced Accuracy"
    ],
    kind="bar",
    figsize=(10, 6)
)

plt.title("Dataset 2 - Training vs Test Balanced Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Balanced Accuracy")

plt.ylim(0.80, 1.0)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "dataset2_overfitting_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

cv_results = {}

for model_name, model in models.items():
    scores = cross_val_score(
        model,
        X1_train,
        y1_train,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1
    )

    cv_results[model_name] = scores

    print(f"\n{model_name}")
    print("Fold scores:", scores.round(4))
    print(f"Mean balanced accuracy: {scores.mean():.4%}")
    print(f"Standard deviation: {scores.std():.4f}")

# Visualize fold-to-fold variation
plt.figure(figsize=(9, 5))

plt.boxplot(
    list(cv_results.values()),
    tick_labels=list(cv_results.keys())
)

plt.title("Dataset 2 - Five-Fold CV Stability")
plt.xlabel("Tuned Models")
plt.ylabel("Balanced Accuracy")
plt.ylim(0.75, 1.0)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "dataset2_five_fold_cv_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

y_prob = tuned_rf.predict_proba(X1_test)[:, 1]

precision_vals, recall_vals, thresholds_vals = precision_recall_curve(y1_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(recall_vals, precision_vals, color="#2b5c8f", lw=2, label="Random Forest PR Curve")

# Highlight selected threshold point
idx_opt = np.argmin(np.abs(thresholds_vals - rf_threshold))
plt.scatter(
    [recall_vals[idx_opt]], [precision_vals[idx_opt]],
    color="crimson", s=90, zorder=5,
    label=f"Selected Threshold ({rf_threshold:.2f}): Precision={precision_vals[idx_opt]:.1%}, Recall={recall_vals[idx_opt]:.1%}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Random Forest Precision-Recall Curve (AP = {average_precision_score(y1_test, y_prob):.4f})")
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("random_forest_precision_recall_curve.png", dpi=300)
plt.savefig("outputs/visualizations/random_forest_precision_recall_curve.png", dpi=300)
plt.close()

print("Average Precision Score:", average_precision_score(y1_test, y_prob))

#---------------------ROC curve------------------------

fpr, tpr, roc_thresholds = roc_curve(y1_test, y_prob)
roc_auc = roc_auc_score(y1_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="#2b5c8f", lw=2, label=f"Random Forest (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

# Highlight selected threshold point on ROC
idx_roc = np.argmin(np.abs(roc_thresholds - rf_threshold))
plt.scatter(
    [fpr[idx_roc]], [tpr[idx_roc]],
    color="crimson", s=90, zorder=5,
    label=f"Selected Threshold ({rf_threshold:.2f}): TPR={tpr[idx_roc]:.1%}, FPR={fpr[idx_roc]:.1%}"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("random_forest_roc_curve.png", dpi=300)
plt.savefig("outputs/visualizations/random_forest_roc_curve.png", dpi=300)
plt.close()

print("Random Forest ROC-AUC Score:", roc_auc)

