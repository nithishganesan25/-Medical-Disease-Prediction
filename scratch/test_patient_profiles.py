import sys
import os
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.data_preprocessing import X1_train, y1_train

test_inputs = pd.DataFrame([
    {
        "Test Case": "Test 1 - Lower Risk",
        "age": 25.0, "bmi": 22.5, "HbA1c_level": 5.2, "blood_glucose_level": 95,
        "hypertension": 0, "heart_disease": 0,
        "gender_Female": 1, "gender_Male": 0, "gender_Other": 0,
        "smoking_history_No Info": 0, "smoking_history_current": 0, "smoking_history_ever": 0,
        "smoking_history_former": 0, "smoking_history_never": 1, "smoking_history_not current": 0
    },
    {
        "Test Case": "Test 2 - Higher Risk",
        "age": 55.0, "bmi": 32.0, "HbA1c_level": 8.0, "blood_glucose_level": 220,
        "hypertension": 1, "heart_disease": 1,
        "gender_Female": 0, "gender_Male": 1, "gender_Other": 0,
        "smoking_history_No Info": 0, "smoking_history_current": 0, "smoking_history_ever": 0,
        "smoking_history_former": 1, "smoking_history_never": 0, "smoking_history_not current": 0
    },
    {
        "Test Case": "Test 3 - Younger Patient",
        "age": 18.5, "bmi": 19.0, "HbA1c_level": 5.0, "blood_glucose_level": 85,
        "hypertension": 0, "heart_disease": 0,
        "gender_Female": 0, "gender_Male": 0, "gender_Other": 1,
        "smoking_history_No Info": 1, "smoking_history_current": 0, "smoking_history_ever": 0,
        "smoking_history_former": 0, "smoking_history_never": 0, "smoking_history_not current": 0
    },
    {
        "Test Case": "Test 4 - Mixed Risk",
        "age": 42.5, "bmi": 28.5, "HbA1c_level": 6.2, "blood_glucose_level": 145,
        "hypertension": 1, "heart_disease": 0,
        "gender_Female": 1, "gender_Male": 0, "gender_Other": 0,
        "smoking_history_No Info": 0, "smoking_history_current": 1, "smoking_history_ever": 0,
        "smoking_history_former": 0, "smoking_history_never": 0, "smoking_history_not current": 0
    },
    {
        "Test Case": "Test 5 - Older Patient",
        "age": 68.0, "bmi": 26.0, "HbA1c_level": 7.2, "blood_glucose_level": 180,
        "hypertension": 0, "heart_disease": 1,
        "gender_Female": 0, "gender_Male": 1, "gender_Other": 0,
        "smoking_history_No Info": 0, "smoking_history_current": 0, "smoking_history_ever": 1,
        "smoking_history_former": 0, "smoking_history_never": 0, "smoking_history_not current": 0
    }
])

cols = [
    "age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level",
    "gender_Female", "gender_Male", "gender_Other",
    "smoking_history_No Info", "smoking_history_current", "smoking_history_ever",
    "smoking_history_former", "smoking_history_never", "smoking_history_not current"
]

print("Training candidate models...")
rf_cand = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2,
    class_weight="balanced", random_state=42, n_jobs=-1
).fit(X1_train, y1_train)
rf_thresh = 0.75

dt_cand = DecisionTreeClassifier(
    max_depth=8, class_weight="balanced", random_state=42
).fit(X1_train, y1_train)
dt_thresh = 0.80

lr_cand = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=42))
]).fit(X1_train, y1_train)
lr_thresh = 0.80

print("\n=== Sample Patient Profiles Prediction ===")
for _, row in test_inputs.iterrows():
    pdata = pd.DataFrame([row[cols].to_dict()])
    rf_prob = rf_cand.predict_proba(pdata)[0][1] * 100
    rf_pred = "Positive" if rf_prob >= (rf_thresh * 100) else "Negative"
    
    dt_prob = dt_cand.predict_proba(pdata)[0][1] * 100
    dt_pred = "Positive" if dt_prob >= (dt_thresh * 100) else "Negative"
    
    lr_prob = lr_cand.predict_proba(pdata)[0][1] * 100
    lr_pred = "Positive" if lr_prob >= (lr_thresh * 100) else "Negative"
    
    print(f"\n{row['Test Case']}:")
    print(f"  Random Forest (thresh {rf_thresh}): {rf_pred} ({rf_prob:.2f}%)")
    print(f"  Decision Tree (thresh {dt_thresh}): {dt_pred} ({dt_prob:.2f}%)")
    print(f"  Logistic Reg  (thresh {lr_thresh}): {lr_pred} ({lr_prob:.2f}%)")
