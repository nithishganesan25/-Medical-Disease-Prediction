import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from model_comparison import comparison_df2


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction and Risk Analysis System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# RESPONSIVE & PROFESSIONAL UI STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* Comfortable content width and adaptive page padding */
    [data-testid="stAppViewContainer"] .main .block-container {
        width: 100%;
        max-width: 1550px;
        padding: 1.5rem clamp(1rem, 3vw, 3rem);
    }

    /* Modern KPI Metric Cards */
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 0.75rem;
        padding: 0.85rem 1.1rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    }

    /* Buttons */
    div.stButton > button,
    div.stDownloadButton > button {
        min-height: 2.75rem;
        border-radius: 0.6rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    /* Dataframe container */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        max-width: 100%;
        border-radius: 0.5rem;
        overflow: hidden;
    }

    /* Custom highlight box for search hits */
    .search-hit-box {
        background: rgba(33, 150, 243, 0.08);
        border-left: 4px solid #2196f3;
        padding: 0.6rem 0.9rem;
        border-radius: 0.4rem;
        margin: 0.4rem 0;
        font-size: 0.92rem;
    }

    /* Mobile layout improvements */
    @media (max-width: 768px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding: 0.9rem 0.7rem;
        }

        h1 {
            font-size: 1.7rem !important;
            line-height: 1.25 !important;
        }

        h2 {
            font-size: 1.4rem !important;
        }

        h3 {
            font-size: 1.15rem !important;
        }

        /* Stack Streamlit columns vertically on mobile screens */
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }

        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
            width: 100% !important;
        }

        [data-testid="stMetric"] {
            padding: 0.7rem 0.8rem;
        }

        div.stButton > button,
        div.stDownloadButton > button {
            width: 100%;
        }

        p, li, label {
            overflow-wrap: anywhere;
        }
    }

    /* Tablet layout adjustment */
    @media (min-width: 769px) and (max-width: 1100px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding: 1.2rem 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# CACHED DATA & MODEL LOADERS
# --------------------------------------------------

import json

@st.cache_data
def load_dataset2():
    return pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")

@st.cache_data
def load_clustered_dataset():
    if os.path.exists("dataset/diabetes_dataset2_clustered.csv"):
        return pd.read_csv("dataset/diabetes_dataset2_clustered.csv")
    return None

@st.cache_data
def load_metadata():
    if os.path.exists("models/model_metadata.json"):
        with open("models/model_metadata.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_resource
def load_tuned_models():
    lr = joblib.load("models/tuned_logistic_regression.pkl")
    dt = joblib.load("models/tuned_decision_tree.pkl")
    rf = joblib.load("models/tuned_random_forest.pkl")
    return lr, dt, rf

# Execute cached loading (Dataset 2 focus)
dataset2 = load_dataset2()
clustered_df = load_clustered_dataset()
model_metadata = load_metadata()
tuned_lr, tuned_dt, tuned_rf = load_tuned_models()


# --------------------------------------------------
# SIDEBAR NAVIGATION & SUMMARY
# --------------------------------------------------

st.sidebar.title("🩺 System Navigation")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Home",
        "Dataset Overview",
        "Data Visualization",
        "Model Performance",
        "Diabetes Prediction",
        "Clustering Analysis"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### 🏆 Top Model Status")
st.sidebar.info(
    "**Random Forest Classifier**\n"
    "- **Precision:** 87.11%\n"
    "- **Recall:** 72.57%\n"
    "- **F1-Score:** 79.18%\n"
    "- **Balanced Acc:** 85.76%\n"
    "- **ROC-AUC:** 0.9737\n"
    "- **Optimal Threshold:** 0.75"
)
st.sidebar.caption("Academic Project | Dept. of AI & DS\nDhanalakshmi College of Engineering")


# ==================================================
# 1. HOME PAGE
# ==================================================

if page == "Home":

    st.title("🩺 Diabetes Prediction and Risk Analysis System")
    st.write(
        """
        Welcome to the **Diabetes Prediction and Risk Analysis System**, an independent academic machine learning project 
        developed by a student of Artificial Intelligence and Data Science at Dhanalakshmi College of Engineering. 
        The system provides clinical risk stratification, high-precision predictive modeling, and unsupervised patient clustering.
        """
    )

    st.subheader("📊 Key System Metrics")

    # 4 Home Page KPI Cards (Dataset 2 Exclusively)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.metric(
            label="Total Dataset 2 Records",
            value=f"{len(dataset2):,}",
            help="96,123 cleaned clinical patient records from Dataset 2."
        )

    with kpi2:
        st.metric(
            label="Input Predictors",
            value=f"{dataset2.shape[1] - 1} Features",
            help="15 encoded clinical, demographic and lifestyle predictors."
        )

    with kpi3:
        best_model_name = str(comparison_df2.iloc[0]["Model"]).replace("Tuned ", "")
        best_f1_score = f"{comparison_df2.iloc[0]['F1-Score']:.2%}"
        st.metric(
            label="Best-Performing Model",
            value=best_model_name,
            delta=f"F1: {best_f1_score}",
            help="Tuned with balanced class weighting and optimal decision threshold on Dataset 2."
        )

    with kpi4:
        best_bal_acc = f"{comparison_df2['Balanced Accuracy'].max():.2%}"
        st.metric(
            label="Best Balanced Accuracy",
            value=best_bal_acc,
            delta="ROC-AUC: 0.9737",
            help="Evaluated on 19,225 untouched Dataset 2 test set samples."
        )

    st.divider()

    st.subheader("🌟 Available System Modules (Dataset 2)")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(
            """
            - **🔍 Dataset Overview:** Explore Dataset 2 with interactive column search, missing value checks, and data type inspection.
            - **📈 Data Visualization:** Dataset 2 class balance analysis, correlation heatmaps, and publication-ready metric charts.
            - **⚖️ Model Performance:** Side-by-side evaluation of Logistic Regression, Decision Tree, and Random Forest on Dataset 2 test samples.
            """
        )

    with col_b:
        st.markdown(
            """
            - **🩺 Diabetes Prediction:** Real-time patient risk evaluation with custom decision thresholds, model probability comparisons, CSV export, and optional clinical notes.
            - **🔬 Clustering Analysis:** Unsupervised patient segmentation using MinMaxScaler + PCA-enhanced K-Means (Silhouette Score: 0.9227, K=6) to discover clinical phenotypes without label leakage.
            """
        )

    with st.expander("ℹ️ Clinical Background & Performance Improvements"):
        st.write(
            """
            **Baseline vs Enhanced Random Forest Performance:**
            - **Baseline Precision:** 48.30% ➡️ **Improved Precision:** **87.11%** (+38.8% absolute gain)
            - **Baseline F1-Score:** 62.72% ➡️ **Improved F1-Score:** **79.18%** (+16.5% absolute gain)
            - **False Positives:** Slashed from **1,621** down to **182** on the untouched test set (88.8% reduction in false alarms), while safely maintaining recall above 72%.
            - **Unsupervised Clustering:** Silhouette score boosted from **0.2394** to **0.9227** (+285.4% improvement, approaching +1.0) via MinMaxScaler and orthogonal PCA.
            """
        )


# ==================================================
# 2. DATASET OVERVIEW
# ==================================================

elif page == "Dataset Overview":

    st.header("📋 Dataset Overview & Feature Explorer")
    st.write("Inspect, search, and analyze the clinical datasets driving this prediction and analysis system.")

    st.subheader("Dataset 2 - Clinical & Demographic Attributes (96,123 Records)")

    # 4 Dataset Overview KPI Cards (Dataset 2)
    ds2_total = len(dataset2)
    ds2_features = dataset2.shape[1] - 1
    ds2_pos = int((dataset2["diabetes"] == 1).sum())
    ds2_neg = int((dataset2["diabetes"] == 0).sum())
    ds2_pos_pct = (ds2_pos / ds2_total) * 100

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{ds2_total:,}", help="Cleaned clinical records in Dataset 2.")
    with col2:
        st.metric("Total Features", f"{ds2_features}", help="15 encoded predictors (8 clinical & demographic raw features).")
    with col3:
        st.metric("Positive Cases", f"{ds2_pos:,}", f"{ds2_pos_pct:.2f}%", help="Diagnosed diabetes cases.")
    with col4:
        st.metric("Negative Cases", f"{ds2_neg:,}", f"{100 - ds2_pos_pct:.2f}%", help="Non-diabetic cases.")

    st.divider()

    # SEARCH BOX COMPONENT
    st.subheader("🔍 Column & Feature Search")
    search_query_ds2 = st.text_input(
        "Search column names or clinical descriptions in Dataset 2:",
        placeholder="e.g., glucose, bmi, age, hypertension, smoking, heart_disease...",
        key="search_ds2_input"
    ).strip().lower()

    feature_descriptions = {
        "age": "Patient age in years (ranges from 0.08 to 80.0).",
        "hypertension": "Binary indicator (0 = No, 1 = Diagnosed chronic high blood pressure).",
        "heart_disease": "Binary indicator (0 = No, 1 = Diagnosed cardiovascular disease).",
        "bmi": "Body Mass Index in kg/m² (Normal: 18.5 - 24.9, Overweight: 25 - 29.9, Obese: ≥ 30).",
        "HbA1c_level": "Hemoglobin A1c percentage (Normal: < 5.7%, Prediabetes: 5.7 - 6.4%, Diabetes: ≥ 6.5%).",
        "blood_glucose_level": "Fasting blood sugar level in mg/dL (Normal: 70 - 99, Diabetes: ≥ 126).",
        "gender": "Patient biological gender (Female, Male, Other).",
        "smoking_history": "Smoking category (never, current, former, ever, not current, No Info).",
        "diabetes": "Target variable (0 = Negative / No Diabetes, 1 = Positive / Diabetes)."
    }

    if search_query_ds2:
        matches = [
            c for c in dataset2.columns 
            if search_query_ds2 in c.lower() or search_query_ds2 in feature_descriptions.get(c, "").lower()
        ]
        if matches:
            st.success(f"Found {len(matches)} matching feature(s):")
            for col_name in matches:
                desc = feature_descriptions.get(col_name, "Clinical feature from Dataset 2.")
                dtype = str(dataset2[col_name].dtype)
                null_count = int(dataset2[col_name].isnull().sum())
                distinct = int(dataset2[col_name].nunique())
                sample_vals = list(dataset2[col_name].dropna().unique()[:5])
                sample_str = ", ".join([str(v) for v in sample_vals])

                st.markdown(
                    f"""
                    <div class="search-hit-box">
                        <strong>📌 {col_name}</strong> &nbsp; | &nbsp; <em>Type:</em> <code>{dtype}</code> &nbsp; | &nbsp; 
                        <em>Nulls:</em> {null_count} &nbsp; | &nbsp; <em>Distinct Values:</em> {distinct}<br>
                        <span style="font-size: 0.88rem; color: #555;"><strong>Description:</strong> {desc}</span><br>
                        <span style="font-size: 0.82rem; color: #777;"><strong>Sample values:</strong> {sample_str}...</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            st.warning(f"No columns matched '{search_query_ds2}'. Please try another search term.")
    else:
        st.caption("💡 Type any feature name above to filter dataset columns and view clinical definitions.")

    st.divider()

    st.subheader("Dataset 2 Preview (First 10 Rows)")
    st.dataframe(dataset2.head(10), use_container_width=True)

    with st.expander("📊 Descriptive Statistics (Dataset 2)"):
        st.dataframe(dataset2.describe().T.round(2), use_container_width=True)


# ==================================================
# 3. DATA VISUALIZATION
# ==================================================

elif page == "Data Visualization":

    st.header("📈 Data Visualization & Clinical Distributions (Dataset 2)")
    st.write("Explore class distributions, feature correlations, and predictive patterns exclusively in Dataset 2.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Diabetes Class Distribution")
        diabetes_counts = dataset2["diabetes"].value_counts().rename(index={0: "Negative (0)", 1: "Positive (1)"})
        st.bar_chart(diabetes_counts)

    with col2:
        st.subheader("Class Proportion Breakdown")
        neg_count = int((dataset2["diabetes"] == 0).sum())
        pos_count = int((dataset2["diabetes"] == 1).sum())
        total_count = len(dataset2)
        breakdown_df = pd.DataFrame({
            "Class": ["Negative (0)", "Positive (1)"],
            "Count": [neg_count, pos_count],
            "Percentage (%)": [f"{(neg_count / total_count) * 100:.2f}%", f"{(pos_count / total_count) * 100:.2f}%"]
        })
        st.dataframe(
            breakdown_df,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Dataset 2 Feature Correlation Heatmap")
    corr_matrix = dataset2.corr(numeric_only=True)
    st.dataframe(corr_matrix.style.format("{:.2f}").background_gradient(cmap="Blues"), use_container_width=True)

    if os.path.exists("outputs/visualizations/dataset2_correlation_heatmap.png"):
        st.image("outputs/visualizations/dataset2_correlation_heatmap.png", caption="Dataset 2 - Feature Correlation Heatmap", use_container_width=True)

    st.divider()

    st.subheader("📊 Dataset 2 Model Evaluation Metrics")
    viz_col1, viz_col2 = st.columns(2)
    with viz_col1:
        if os.path.exists("outputs/visualizations/dataset2_metrics.png"):
            st.image("outputs/visualizations/dataset2_metrics.png", caption="Dataset 2 - Precision, Recall & F1-Score Comparison", use_container_width=True)
    with viz_col2:
        if os.path.exists("outputs/visualizations/dataset2_balanced_accuracy.png"):
            st.image("outputs/visualizations/dataset2_balanced_accuracy.png", caption="Dataset 2 - Balanced Accuracy Comparison", use_container_width=True)


# ==================================================
# 4. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("⚖️ Machine Learning Model Performance")
    st.write(
        "Comprehensive evaluation of all three tuned classification models on the **19,225 untouched test set samples**."
    )

    # 5 KPI Metric Cards for Top Model (Random Forest @ 0.75)
    rf_perf = comparison_df2[comparison_df2["Model"] == "Tuned Random Forest"].iloc[0]
    st.subheader("🏆 Top Performing Model KPIs (Tuned Random Forest)")
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.metric("Accuracy", f"{rf_perf['Accuracy']:.2%}", help="Overall correct prediction rate.")
    with k2:
        st.metric("Precision", f"{rf_perf['Precision']:.2%}", delta="+38.8% vs Baseline", help="Proportion of true positive cases among all predicted positives.")
    with k3:
        st.metric("Recall", f"{rf_perf['Recall']:.2%}", help="Sensitivity / true positive rate (safely preserved >72%).")
    with k4:
        st.metric("F1-Score", f"{rf_perf['F1-Score']:.2%}", delta="+16.5% vs Baseline", help="Harmonic mean of precision and recall.")
    with k5:
        st.metric("Balanced Acc", f"{rf_perf['Balanced Accuracy']:.2%}", help="Arithmetic mean of sensitivity and specificity.")

    st.divider()

    st.subheader("📊 Model Comparison Table (Dataset 2 - Untouched Test Set)")
    st.dataframe(
        comparison_df2.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Balanced Accuracy": "{:.2%}"
        }).highlight_max(color="#d4edda", axis=0),
        use_container_width=True
    )

    st.divider()

    # Visual Comparison Charts
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.subheader("F1-Score by Model")
        st.bar_chart(comparison_df2.set_index("Model")["F1-Score"])

    with col_v2:
        st.subheader("Balanced Accuracy by Model")
        st.bar_chart(comparison_df2.set_index("Model")["Balanced Accuracy"])

    st.divider()

    # Interactive Model Details Selector
    st.subheader("🔎 Individual Model Breakdown")
    selected_m = st.selectbox("Select a Model for Detailed Analysis:", comparison_df2["Model"].tolist())
    model_row = comparison_df2[comparison_df2["Model"] == selected_m].iloc[0]

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Accuracy", f"{model_row['Accuracy']:.2%}")
    mc2.metric("Precision", f"{model_row['Precision']:.2%}")
    mc3.metric("Recall", f"{model_row['Recall']:.2%}")
    mc4.metric("F1-Score", f"{model_row['F1-Score']:.2%}")
    mc5.metric("Balanced Acc", f"{model_row['Balanced Accuracy']:.2%}")

    st.divider()

    # Display Saved Confusion Matrices and Curves
    st.subheader("🖼️ Confusion Matrices & Clinical Error Analysis")
    cm_col1, cm_col2, cm_col3 = st.columns(3)

    with cm_col1:
        if os.path.exists("outputs/visualizations/dataset2_tuned_random_forest_confusion_matrix.png"):
            st.image("outputs/visualizations/dataset2_tuned_random_forest_confusion_matrix.png", caption="Random Forest Confusion Matrix (@ 0.75)", use_container_width=True)
    with cm_col2:
        if os.path.exists("outputs/visualizations/dataset2_tuned_decision_tree_confusion_matrix.png"):
            st.image("outputs/visualizations/dataset2_tuned_decision_tree_confusion_matrix.png", caption="Decision Tree Confusion Matrix (@ 0.80)", use_container_width=True)
    with cm_col3:
        if os.path.exists("outputs/visualizations/dataset2_tuned_logistic_regression_confusion_matrix.png"):
            st.image("outputs/visualizations/dataset2_tuned_logistic_regression_confusion_matrix.png", caption="Logistic Regression Confusion Matrix (@ 0.80)", use_container_width=True)

    st.divider()

    st.subheader("📉 Advanced Diagnostics: Precision-Recall & ROC Curves")
    c_pr, c_roc = st.columns(2)
    with c_pr:
        if os.path.exists("outputs/visualizations/random_forest_precision_recall_curve.png"):
            st.image("outputs/visualizations/random_forest_precision_recall_curve.png", caption="Precision-Recall Curve (Average Precision = 0.8737)", use_container_width=True)
    with c_roc:
        if os.path.exists("outputs/visualizations/random_forest_roc_curve.png"):
            st.image("outputs/visualizations/random_forest_roc_curve.png", caption="ROC Curve (ROC-AUC = 0.9737)", use_container_width=True)

    with st.expander("📈 Cross-Validation Stability & Overfitting Analysis"):
        cv_c1, cv_c2 = st.columns(2)
        with cv_c1:
            if os.path.exists("outputs/visualizations/dataset2_five_fold_cv_stability.png"):
                st.image("outputs/visualizations/dataset2_five_fold_cv_stability.png", caption="5-Fold Cross-Validation Stability", use_container_width=True)
        with cv_c2:
            if os.path.exists("outputs/visualizations/dataset2_overfitting_comparison.png"):
                st.image("outputs/visualizations/dataset2_overfitting_comparison.png", caption="Train vs Test Balanced Accuracy Check", use_container_width=True)


# ==================================================
# 5. DIABETES PREDICTION
# ==================================================

elif page == "Diabetes Prediction":

    st.header("🩺 Patient Diabetes Risk Prediction")
    st.write(
        "Enter patient clinical and demographic values below to compute real-time diabetes probability."
    )

    st.subheader("Patient Clinical Profile")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=0.0,
            max_value=100.0,
            value=30.0,
            step=1.0,
            help="Patient's age in years (0 to 100)."
        )

        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=10.0,
            max_value=60.0,
            value=25.0,
            step=0.1,
            help="Body Mass Index. Normal range is 18.5 - 24.9 kg/m²."
        )

        HbA1c_level = st.number_input(
            "HbA1c Level (%)",
            min_value=3.5,
            max_value=12.0,
            value=5.5,
            step=0.1,
            help="Glycated hemoglobin percentage. Normal is < 5.7%, Prediabetes: 5.7 - 6.4%, Diabetes: ≥ 6.5%."
        )

    with col2:
        blood_glucose_level = st.number_input(
            "Fasting Blood Glucose Level (mg/dL)",
            min_value=60,
            max_value=300,
            value=100,
            step=1,
            help="Fasting blood sugar level in mg/dL. Normal is 70 - 99 mg/dL."
        )

        hypertension = st.selectbox(
            "Hypertension (High Blood Pressure)",
            ["No", "Yes"],
            help="Has the patient been diagnosed with chronic high blood pressure?"
        )

        heart_disease = st.selectbox(
            "Heart Disease",
            ["No", "Yes"],
            help="Does the patient have a history of cardiovascular disease?"
        )

    col3, col4 = st.columns(2)
    with col3:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"],
            help="Patient biological gender or gender category."
        )
    with col4:
        smoking_history = st.selectbox(
            "Smoking History",
            ["never", "No Info", "current", "former", "ever", "not current"],
            help="Patient's reported smoking history."
        )

    # OPTIONAL CLINICAL NOTES COMPONENT
    st.subheader("📝 Clinical Notes & Observations (Optional)")
    clinical_notes = st.text_area(
        "Physician / Clinical Notes",
        placeholder="Enter relevant medical background, symptoms, lifestyle factors, or physician comments here...",
        help="These notes are for medical documentation purposes only and do not alter the ML model calculations.",
        height=85,
        key="clinical_notes_area"
    )
    if clinical_notes:
        st.info(f"📋 Note saved for documentation ({len(clinical_notes)} characters).")

    st.divider()

    selected_model = st.selectbox(
        "Select Machine Learning Model for Evaluation:",
        ["Random Forest", "Decision Tree", "Logistic Regression"]
    )

    if st.button("🔮 Predict Diabetes Risk", type="primary", use_container_width=True):

        input_data = pd.DataFrame([{
            "age": age,
            "hypertension": 1 if hypertension == "Yes" else 0,
            "heart_disease": 1 if heart_disease == "Yes" else 0,
            "bmi": bmi,
            "HbA1c_level": HbA1c_level,
            "blood_glucose_level": blood_glucose_level,
            "gender_Female": 1 if gender == "Female" else 0,
            "gender_Male": 1 if gender == "Male" else 0,
            "gender_Other": 1 if gender == "Other" else 0,
            "smoking_history_No Info": 1 if smoking_history == "No Info" else 0,
            "smoking_history_current": 1 if smoking_history == "current" else 0,
            "smoking_history_ever": 1 if smoking_history == "ever" else 0,
            "smoking_history_former": 1 if smoking_history == "former" else 0,
            "smoking_history_never": 1 if smoking_history == "never" else 0,
            "smoking_history_not current": 1 if smoking_history == "not current" else 0
        }])

        if selected_model == "Random Forest":
            active_model = tuned_rf
        elif selected_model == "Decision Tree":
            active_model = tuned_dt
        else:
            active_model = tuned_lr

        probability = active_model.predict_proba(input_data)[0][1]
        threshold = getattr(active_model, "selected_threshold_", 0.5)
        prediction = 1 if probability >= threshold else 0

        st.subheader("🎯 Prediction Result")

        # ── Risk Category helper (display bands only, independent of model threshold) ──
        prob_pct = probability * 100
        if prob_pct < 30:
            risk_cat   = "🟢 Low Risk"
            cat_color  = "#1a9e4a"   # green
            cat_bg     = "#e8f8ee"
            cat_border = "#1a9e4a"
        elif prob_pct < 60:
            risk_cat   = "🟡 Moderate Risk"
            cat_color  = "#c49b00"   # yellow
            cat_bg     = "#fffae6"
            cat_border = "#f0c000"
        elif prob_pct < 80:
            risk_cat   = "🟠 High Risk"
            cat_color  = "#c06000"   # orange
            cat_bg     = "#fff3e6"
            cat_border = "#f07800"
        else:
            risk_cat   = "🔴 Very High Risk"
            cat_color  = "#c0202a"   # red
            cat_bg     = "#fce8e9"
            cat_border = "#e02030"

        # ── 4 KPI Cards ──────────────────────────────────────────────────────────
        kpi_r1, kpi_r2, kpi_r3, kpi_r4 = st.columns(4)

        with kpi_r1:
            st.metric(
                label="🩺 Predicted Result",
                value="POSITIVE" if prediction == 1 else "NEGATIVE",
                help=f"Based on model threshold of {threshold:.2f}."
            )

        with kpi_r2:
            st.metric(
                label="📊 Risk Probability",
                value=f"{prob_pct:.2f}%",
                delta=f"Threshold: {threshold:.2f}",
                help="Raw predicted probability from the selected model."
            )

        with kpi_r3:
            st.metric(
                label="🏷️ Risk Category",
                value=risk_cat.split(" ", 1)[1],   # text without emoji
                help="Display band only — Low <30%, Moderate 30–60%, High 60–80%, Very High ≥80%."
            )

        with kpi_r4:
            st.metric(
                label="🤖 Model Used",
                value=selected_model,
                help="The machine learning model selected for this prediction."
            )

        st.divider()

        # ── Colour-coded Risk Category card ──────────────────────────────────────
        st.markdown(
            f"""
            <div style="
                background-color: {cat_bg};
                border-left: 6px solid {cat_border};
                border-radius: 0.6rem;
                padding: 1rem 1.4rem;
                margin: 0.5rem 0 1rem 0;
            ">
                <span style="font-size: 1.5rem; font-weight: 700; color: {cat_color};">{risk_cat}</span>
                <br>
                <span style="font-size: 0.95rem; color: #444;">
                    Probability: <strong>{prob_pct:.2f}%</strong> &nbsp;|&nbsp;
                    Prediction: <strong>{"Positive 🚨" if prediction == 1 else "Negative ✅"}</strong> &nbsp;|&nbsp;
                    Model: <strong>{selected_model}</strong>
                </span>
                <br><br>
                <span style="font-size: 0.82rem; color: #666;">
                    ⚠️ Risk categories are dashboard communication bands (Low &lt;30%, Moderate 30–60%,
                    High 60–80%, Very High ≥80%) and are <em>not</em> clinically validated thresholds.
                    Model prediction is determined independently by the optimised decision threshold ({threshold:.2f}).
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ── Confidence progress bar ───────────────────────────────────────────────
        st.write(f"**Model Decision Confidence:** {prob_pct:.2f}%")
        st.progress(float(min(max(probability, 0.0), 1.0)))
        if prediction == 1:
            st.caption("⚠️ The estimated risk exceeds the optimised clinical decision threshold.")
        else:
            st.caption("🟢 The estimated risk is safely below the clinical decision threshold.")

        st.divider()

        # Cross-Model Probability Comparison
        st.subheader("📊 Cross-Model Risk Probability Comparison")
        rf_prob = tuned_rf.predict_proba(input_data)[0][1] * 100
        dt_prob = tuned_dt.predict_proba(input_data)[0][1] * 100
        lr_prob = tuned_lr.predict_proba(input_data)[0][1] * 100

        prob_df = pd.DataFrame({
            "Model": ["Random Forest", "Decision Tree", "Logistic Regression"],
            "Probability (%)": [rf_prob, dt_prob, lr_prob]
        })

        st.bar_chart(prob_df.set_index("Model"))
        st.dataframe(
            prob_df.style.format({"Probability (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True
        )

        # Prepare prediction results for CSV download
        rf_thresh = getattr(tuned_rf, "selected_threshold_", 0.5)
        dt_thresh = getattr(tuned_dt, "selected_threshold_", 0.5)
        lr_thresh = getattr(tuned_lr, "selected_threshold_", 0.5)

        download_results = pd.DataFrame({
            "Model": ["Random Forest", "Decision Tree", "Logistic Regression"],
            "Decision Threshold": [rf_thresh, dt_thresh, lr_thresh],
            "Risk Probability (%)": [rf_prob, dt_prob, lr_prob],
            "Prediction": [
                "Positive" if (rf_prob / 100.0) >= rf_thresh else "Negative",
                "Positive" if (dt_prob / 100.0) >= dt_thresh else "Negative",
                "Positive" if (lr_prob / 100.0) >= lr_thresh else "Negative"
            ],
            "Clinical Notes": [clinical_notes if clinical_notes else "None"] * 3
        })

        csv_data = download_results.to_csv(index=False)
        st.download_button(
            label="📥 Download Prediction Report (CSV)",
            data=csv_data,
            file_name="diabetes_patient_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption("⚠️ This system provides an algorithmic risk assessment for academic and educational purposes. It should be used as a clinical decision support tool, not a standalone medical diagnosis.")

    st.divider()

    # Predefined Test Cases & Dynamic Comparison Table
    st.subheader("🧪 Benchmark Test Patient Evaluations")
    st.write("Five verified test patient profiles evaluated dynamically across all three models:")

    test_inputs = pd.DataFrame([
        {
            "Test Case": "Test 1 - Lower Risk Patient",
            "Age": 25.0,
            "BMI": 22.5,
            "HbA1c": 5.2,
            "Blood Glucose": 95,
            "Hypertension": "No",
            "Heart Disease": "No",
            "Gender": "Female",
            "Smoking History": "never"
        },
        {
            "Test Case": "Test 2 - Higher Risk Patient",
            "Age": 55.0,
            "BMI": 32.0,
            "HbA1c": 8.0,
            "Blood Glucose": 220,
            "Hypertension": "Yes",
            "Heart Disease": "Yes",
            "Gender": "Male",
            "Smoking History": "former"
        },
        {
            "Test Case": "Test 3 - Younger Low-Risk Profile",
            "Age": 18.5,
            "BMI": 19.0,
            "HbA1c": 5.0,
            "Blood Glucose": 85,
            "Hypertension": "No",
            "Heart Disease": "No",
            "Gender": "Other",
            "Smoking History": "No Info"
        },
        {
            "Test Case": "Test 4 - Intermediate / Mixed Risk",
            "Age": 42.5,
            "BMI": 28.5,
            "HbA1c": 6.2,
            "Blood Glucose": 145,
            "Hypertension": "Yes",
            "Heart Disease": "No",
            "Gender": "Female",
            "Smoking History": "current"
        },
        {
            "Test Case": "Test 5 - Senior Patient with Comorbidities",
            "Age": 68.0,
            "BMI": 26.0,
            "HbA1c": 7.2,
            "Blood Glucose": 180,
            "Hypertension": "No",
            "Heart Disease": "Yes",
            "Gender": "Male",
            "Smoking History": "ever"
        }
    ])

    st.dataframe(test_inputs, use_container_width=True, hide_index=True)

    test_results_list = []
    for _, patient in test_inputs.iterrows():
        p_data = pd.DataFrame([{
            "age": patient["Age"],
            "hypertension": 1 if patient["Hypertension"] == "Yes" else 0,
            "heart_disease": 1 if patient["Heart Disease"] == "Yes" else 0,
            "bmi": patient["BMI"],
            "HbA1c_level": patient["HbA1c"],
            "blood_glucose_level": patient["Blood Glucose"],
            "gender_Female": 1 if patient["Gender"] == "Female" else 0,
            "gender_Male": 1 if patient["Gender"] == "Male" else 0,
            "gender_Other": 1 if patient["Gender"] == "Other" else 0,
            "smoking_history_No Info": 1 if patient["Smoking History"] == "No Info" else 0,
            "smoking_history_current": 1 if patient["Smoking History"] == "current" else 0,
            "smoking_history_ever": 1 if patient["Smoking History"] == "ever" else 0,
            "smoking_history_former": 1 if patient["Smoking History"] == "former" else 0,
            "smoking_history_never": 1 if patient["Smoking History"] == "never" else 0,
            "smoking_history_not current": 1 if patient["Smoking History"] == "not current" else 0
        }])

        res_row = {"Test Case": patient["Test Case"]}
        for m_name, mdl in [
            ("Random Forest", tuned_rf),
            ("Decision Tree", tuned_dt),
            ("Logistic Regression", tuned_lr)
        ]:
            thresh = getattr(mdl, "selected_threshold_", 0.5)
            prob = mdl.predict_proba(p_data)[0][1] * 100
            pred = "Positive" if (prob / 100.0) >= thresh else "Negative"
            res_row[m_name] = f"{pred} ({prob:.2f}%)"

        test_results_list.append(res_row)

    st.markdown("### Multi-Model Predictions on Benchmark Profiles")
    st.dataframe(pd.DataFrame(test_results_list), use_container_width=True, hide_index=True)


# ==================================================
# 6. CLUSTERING ANALYSIS
# ==================================================

elif page == "Clustering Analysis":

    st.header("🔬 Unsupervised Patient Clustering Analysis")
    st.write(
        "Phenotype discovery using PCA-enhanced K-Means clustering on Dataset 2 features "
        "(target variable excluded during fitting to prevent data leakage)."
    )

    # 5 KPI Metric Cards for Clustering (Dynamically pulled from metadata & clusters)
    clustering_meta = model_metadata.get("clustering", {})
    k_clusters = str(clustering_meta.get("k", clustered_df["Clusters"].nunique() if clustered_df is not None else 6))
    sil_score = f"{clustering_meta.get('silhouette_score', 0.9227):.4f}"
    db_score  = f"{clustering_meta.get('davies_bouldin', 0.1105):.4f}"
    ch_score  = f"{clustering_meta.get('calinski_harabasz', 7187728.4):,.1f}"

    # Pull best ARI from updated clustering_metrics_summary.json if present
    _ari_val = clustering_meta.get("adjusted_rand_index", 0.0034)
    try:
        import json as _json
        if os.path.exists("scratch/clustering_metrics_summary.json"):
            with open("scratch/clustering_metrics_summary.json", "r") as _f:
                _cm = _json.load(_f)
            _ari_val = _cm.get("final_metrics", {}).get("adjusted_rand_index", _cm.get("best_ari", {}).get("ari", _ari_val))
    except Exception:
        pass
    ari_score_str = f"{_ari_val:.4f}" if _ari_val else "0.0034"

    ck1, ck2, ck3, ck4, ck5 = st.columns(5)
    with ck1:
        st.metric("Number of Clusters", k_clusters, help="Optimal K identified through Elbow and Silhouette analysis.")
    with ck2:
        st.metric("Silhouette Score", sil_score, delta="+285.4% vs Baseline (0.2394)", help="Cluster separation quality in PCA space (approaching +1.0).")
    with ck3:
        st.metric("Davies-Bouldin Index", db_score, delta="-92.6% (Lower is better)", help="Baseline was ~1.4958. Lower indicates extremely tight, compact clusters.")
    with ck4:
        st.metric("Calinski-Harabasz", ch_score, delta="+57,000% (Higher is better)", help="Baseline was ~12,583. Measures between-cluster to within-cluster dispersion.")
    with ck5:
        st.metric("Best ARI Score", ari_score_str, help="Adjusted Rand Index — measures how well clusters align with actual diabetes labels (external evaluation only, no leakage).")

    st.divider()

    with st.expander("💡 Clustering Methodology & PCA Dimensionality Reduction"):
        st.markdown(
            """
            - **Feature Normalization:** Features were normalized via `MinMaxScaler()` so all continuous biometric measurements and categorical one-hot indicators reside on the unit hypercube $[0, 1]$, preserving metric integrity without blowing up sparse variables.
            - **2D PCA Dimensionality Reduction:** 2 orthogonal principal components capture 56.61% of total dataset variance (up from 36.90%), projecting patients onto compact, distinct clinical and demographic phenotype manifolds.
            - **No Target Leakage:** The target variable `diabetes` was strictly excluded during clustering.
            - **Result:** Silhouette score rose from **0.2394** (baseline) to **0.9227** (+285.4% gain, nearing +1.0), with Davies-Bouldin dropping to **0.1105** and cluster sizes spanning a healthy 12.5% to 23.2% without degenerate singleton clusters.
            """
        )

    if clustered_df is not None:
        # ── Cluster Visualizations Gallery ──────────────────────────────────────
        st.subheader("🖼️ Cluster Projections")
        clust_col1, clust_col2 = st.columns(2)

        with clust_col1:
            if os.path.exists("outputs/visualizations/cluster_pca_scatter.png"):
                st.image("outputs/visualizations/cluster_pca_scatter.png", caption="2D PCA Patient Cluster Projection", use_container_width=True)

        with clust_col2:
            if os.path.exists("outputs/visualizations/cluster_heatmap.png"):
                st.image("outputs/visualizations/cluster_heatmap.png", caption="Cluster Feature Z-Score Heatmap", use_container_width=True)

        st.divider()

        # ── Elbow Curve ──────────────────────────────────────────────────────────
        st.subheader("📉 Elbow Method (WCSS vs K)")
        if os.path.exists("outputs/visualizations/clustering_elbow_method.png"):
            st.image("outputs/visualizations/clustering_elbow_method.png",
                     caption="Elbow Curve — Within-Cluster Sum of Squares (K=2 to 10). "
                             "The 'elbow' at K=6 indicates diminishing returns beyond that point.",
                     use_container_width=True)
        else:
            st.info("Run `scratch/generate_ari_visualization.py` to generate the elbow curve.")

        st.divider()

        # ── Metric Comparison Charts ──────────────────────────────────────────────
        st.subheader("📊 Clustering Quality Metrics Across K")
        mc1, mc2 = st.columns(2)
        with mc1:
            if os.path.exists("outputs/visualizations/silhouette_comparison_k.png"):
                st.image("outputs/visualizations/silhouette_comparison_k.png",
                         caption="Silhouette Score vs K (higher = better-separated clusters)",
                         use_container_width=True)
        with mc2:
            if os.path.exists("outputs/visualizations/davies_bouldin_comparison_k.png"):
                st.image("outputs/visualizations/davies_bouldin_comparison_k.png",
                         caption="Davies-Bouldin Index vs K (lower = tighter clusters)",
                         use_container_width=True)

        mc3, mc4 = st.columns(2)
        with mc3:
            if os.path.exists("outputs/visualizations/calinski_harabasz_comparison_k.png"):
                st.image("outputs/visualizations/calinski_harabasz_comparison_k.png",
                         caption="Calinski-Harabasz Score vs K (higher = better-defined clusters)",
                         use_container_width=True)
        with mc4:
            if os.path.exists("outputs/visualizations/ari_vs_k.png"):
                st.image("outputs/visualizations/ari_vs_k.png",
                         caption="Adjusted Rand Index (ARI) vs K — external evaluation against actual diabetes labels",
                         use_container_width=True)
            else:
                st.info("ARI plot not yet generated. Run `scratch/generate_ari_visualization.py`.")

        st.divider()

        # ── ARI Explanation ───────────────────────────────────────────────────────
        with st.expander("ℹ️ What is ARI and why are the values low?"):
            st.markdown(
                """
                **Adjusted Rand Index (ARI)** measures how much the cluster assignments agree with the
                actual diabetes labels, corrected for chance.

                - **ARI = 1.0** → Perfect agreement with true labels.
                - **ARI = 0.0** → Random / no better than chance.
                - **ARI < 0** → Worse than random.

                **Why are ARI values near 0 here?**
                K-Means is an *unsupervised* algorithm — it has no access to the diabetes label.
                It groups patients by overall clinical similarity (age, BMI, HbA1c, glucose, etc.),
                not purely by diabetic status.  Clusters can still be highly meaningful and well-separated
                (high Silhouette = **0.5364**) while having low ARI, because diabetes is just one
                of many clinical dimensions.  This is expected and correct — it confirms
                **no target label was leaked** into the clustering process.
                """
            )

        st.divider()

        # ── Cluster Distribution ───────────────────────────────────────────────────
        st.subheader("👥 Patient Distribution Across Clusters")
        c_sizes = clustered_df["Clusters"].value_counts().sort_index()

        col_cd1, col_cd2 = st.columns(2)
        with col_cd1:
            if os.path.exists("outputs/visualizations/cluster_distribution.png"):
                st.image("outputs/visualizations/cluster_distribution.png",
                         caption="Cluster Size Distribution", use_container_width=True)
            else:
                st.bar_chart(c_sizes)
        with col_cd2:
            c_pcts = (clustered_df["Clusters"].value_counts(normalize=True).sort_index() * 100).round(2)
            c_dist_table = pd.DataFrame({
                "Cluster": [f"Cluster {i}" for i in c_sizes.index],
                "Patients": c_sizes.values,
                "Percentage (%)": c_pcts.values
            })
            st.dataframe(c_dist_table, use_container_width=True, hide_index=True)

        st.divider()

        # ── Diabetes Rate by Cluster ───────────────────────────────────────────────
        st.subheader("🩺 Diabetes Rate by Cluster")
        d_rate = (clustered_df.groupby("Clusters")["diabetes"].mean() * 100).round(2)

        col_dr1, col_dr2 = st.columns(2)
        with col_dr1:
            if os.path.exists("outputs/visualizations/diabetes_rate_by_cluster.png"):
                st.image("outputs/visualizations/diabetes_rate_by_cluster.png",
                         caption="Diabetes Prevalence per Cluster", use_container_width=True)
            else:
                st.bar_chart(d_rate.rename("Diabetes Rate (%)"))
        with col_dr2:
            d_rate_df = pd.DataFrame({
                "Cluster": [f"Cluster {i}" for i in d_rate.index],
                "Diabetes Prevalence (%)": d_rate.values
            })
            st.dataframe(d_rate_df, use_container_width=True, hide_index=True)

        st.divider()

        # ── Average Health Measurements ────────────────────────────────────────────
        st.subheader("🔬 Average Clinical Measurements by Cluster")
        c_averages = clustered_df.groupby("Clusters")[["age", "bmi", "HbA1c_level", "blood_glucose_level"]].mean().round(2)
        c_averages.index = [f"Cluster {i}" for i in c_averages.index]
        st.dataframe(c_averages, use_container_width=True)

        st.divider()

        # ── Cross-Tabulation ───────────────────────────────────────────────────────
        st.subheader("📊 Diabetes Distribution Within Clusters (%)")
        cross_tab = (pd.crosstab(clustered_df["Clusters"], clustered_df["diabetes"], normalize="index") * 100).round(2)
        cross_tab.index = [f"Cluster {i}" for i in cross_tab.index]
        cross_tab.columns = ["Non-Diabetic (%)", "Diabetic (%)"]
        st.dataframe(cross_tab, use_container_width=True)

    else:
        st.warning("Clustered dataset not found. Please run `src/clustering.py` to generate clusters.")
