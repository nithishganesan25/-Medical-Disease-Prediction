import streamlit as st
import pandas as pd
import joblib

from model_comparison import comparison_df2


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction and Risk Analysis System",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# RESPONSIVE UI STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* Comfortable content width and adaptive page padding */
    [data-testid="stAppViewContainer"] .main .block-container {
        width: 100%;
        max-width: 1500px;
        padding: 1.5rem clamp(1rem, 3vw, 3rem);
    }

    /* Keep buttons easy to tap */
    div.stButton > button,
    div.stDownloadButton > button {
        min-height: 2.75rem;
        border-radius: 0.6rem;
        font-weight: 600;
    }

    /* Cleaner metric cards */
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 0.75rem;
        padding: 0.85rem 1rem;
    }

    /* Tables and charts should use available viewport width */
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stPlotlyChart"],
    [data-testid="stVegaLiteChart"] {
        max-width: 100%;
    }

    /* Mobile layout */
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

        /* Stack Streamlit columns vertically on narrow screens */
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

        /* Buttons become full-width and touch friendly */
        div.stButton > button,
        div.stDownloadButton > button {
            width: 100%;
        }

        /* Avoid long text forcing horizontal overflow */
        p, li, label {
            overflow-wrap: anywhere;
        }
    }

    /* Tablet: slightly tighter padding */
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
# LOAD DATASET
# --------------------------------------------------

dataset2 = pd.read_csv(
    "dataset/diabetes_dataset2_cleaned.csv"
)


# --------------------------------------------------
# LOAD TUNED MODELS
# --------------------------------------------------

tuned_lr = joblib.load(
    "models/tuned_logistic_regression.pkl"
)

tuned_dt = joblib.load(
    "models/tuned_decision_tree.pkl"
)

tuned_rf = joblib.load(
    "models/tuned_random_forest.pkl"
)


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.title("🩺 Diabetes Prediction and Risk Analysis System")

st.write(
    """
    An independent academic machine learning project developed by a student 
    of Artificial Intelligence and Data Science at Dhanalakshmi College of Engineering.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("System Navigation")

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


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Welcome to Diabetes Prediction and Risk Analysis System")

    st.write(
        """
        An independent academic machine learning project developed by a student 
        of Artificial Intelligence and Data Science at Dhanalakshmi College of Engineering.

        The system uses Dataset 2 to train, evaluate,
        and compare three tuned classification models.
        """
    )

    st.subheader("Project Highlights")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "96,123")

    with col2:
        st.metric("Input Features", "15")

    with col3:
        st.metric("ML Models", "3")

    st.divider()

    st.subheader("Available Features")

    st.write(
        """
        - Dataset exploration and analysis
        - Interactive data visualizations
        - Machine learning model comparison
        - Diabetes risk prediction
        - Clustering analysis
        """
    )


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

elif page == "Dataset Overview":

    st.header("Dataset Overview")

    st.subheader("Dataset 2 - Diabetes Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Records",
            dataset2.shape[0]
        )

    with col2:
        st.metric(
            "Total Features",
            dataset2.shape[1] - 1
        )

    with col3:
        st.metric(
            "Missing Values",
            dataset2.isnull().sum().sum()
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        dataset2.head(10),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    st.write("Dataset Shape:", dataset2.shape)


    st.write("Data Types:")

    st.dataframe(
        dataset2.dtypes.astype(str),
        use_container_width=True
    )


# --------------------------------------------------
# DATA VISUALIZATION
# --------------------------------------------------

elif page == "Data Visualization":

    st.header("Data Visualization")

    st.subheader("Diabetes Class Distribution")

    diabetes_counts = dataset2["diabetes"].value_counts()

    col1, col2 = st.columns(2)

    with col1:

        st.bar_chart(diabetes_counts)

    with col2:

        st.write("Diabetes Distribution")

        st.dataframe(diabetes_counts)

    st.divider()

    st.subheader("Diabetes Percentage Distribution")

    diabetes_percentage = (
        dataset2["diabetes"]
        .value_counts(normalize=True) * 100
    )

    st.bar_chart(diabetes_percentage)

    st.divider()

    st.subheader("Feature Correlation")

    correlation = dataset2.corr(numeric_only=True)

    st.dataframe(
        correlation.style.format("{:.2f}"),
        use_container_width=True
    )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    st.subheader("Tuned Dataset 2 Model Comparison")

    st.dataframe(
        comparison_df2.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Balanced Accuracy": "{:.2%}"
        }),
        use_container_width=True
    )

    st.divider()

    st.subheader("Balanced Accuracy Comparison")

    st.bar_chart(
        comparison_df2.set_index("Model")[
            "Balanced Accuracy"
        ]
    )

    st.divider()

    st.subheader("Model Performance Metrics")

    selected_model = st.selectbox(
        "Select a Model",
        comparison_df2["Model"].tolist()
    )

    model_metrics = comparison_df2[
        comparison_df2["Model"] == selected_model
    ]

    st.dataframe(
        model_metrics,
        use_container_width=True
    )


# --------------------------------------------------
# DIABETES PREDICTION
# --------------------------------------------------

elif page == "Diabetes Prediction":

    st.header("Diabetes Prediction")

    st.write(
        "Enter the patient information to perform a prediction."
    )

    st.subheader("Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=30.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=12.0,
            max_value=60.0,
            value=25.0
        )

        HbA1c_level = st.number_input(
            "HbA1c Level",
            min_value=3.5,
            max_value=9.0,
            value=5.5
        )

    with col2:
        blood_glucose_level = st.number_input(
            "Blood Glucose Level",
            min_value=70,
            max_value=300,
            value=100
        )

        hypertension = st.selectbox(
            "Hypertension",
            ["No", "Yes"]
        )

        heart_disease = st.selectbox(
            "Heart Disease",
            ["No", "Yes"]
        )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male", "Other"]
    )

    smoking_history = st.selectbox(
        "Smoking History",
        [
            "No Info",
            "current",
            "ever",
            "former",
            "never",
            "not current"
        ]
    )

    st.divider()

    selected_model = st.selectbox(
        "Choose Prediction Model",
        [
            "Random Forest",
            "Decision Tree",
            "Logistic Regression"
        ]
    )

    if st.button("Predict Diabetes", type="primary"):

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
            model = tuned_rf

        elif selected_model == "Decision Tree":
            model = tuned_dt

        else:
            model = tuned_lr

        probability = model.predict_proba(input_data)[0][1]
        threshold = getattr(model, "selected_threshold_", 0.5)
        prediction = 1 if probability >= threshold else 0

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Diabetes Risk: Positive")
        else:
            st.success("Diabetes Risk: Negative")

        st.metric(
            "Predicted Diabetes Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        
        st.subheader("Prediction Probability Comparison")

        probability_comparison = pd.DataFrame({
            "Model": [
                "Random Forest",
                "Decision Tree",
                "Logistic Regression"
            ],
            "Probability (%)": [
                tuned_rf.predict_proba(input_data)[0][1] * 100,
                tuned_dt.predict_proba(input_data)[0][1] * 100,
                tuned_lr.predict_proba(input_data)[0][1] * 100
            ]
        })

        st.bar_chart(
            probability_comparison.set_index("Model")
        )

        st.dataframe(
            probability_comparison.style.format({
                "Probability (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )


        # Prepare prediction results for download
        rf_thresh = getattr(tuned_rf, "selected_threshold_", 0.5)
        dt_thresh = getattr(tuned_dt, "selected_threshold_", 0.5)
        lr_thresh = getattr(tuned_lr, "selected_threshold_", 0.5)

        download_results = pd.DataFrame({
            "Model": [
                "Random Forest",
                "Decision Tree",
                "Logistic Regression"
            ],
            "Prediction": [
                "Positive" if tuned_rf.predict_proba(input_data)[0][1] >= rf_thresh else "Negative",
                "Positive" if tuned_dt.predict_proba(input_data)[0][1] >= dt_thresh else "Negative",
                "Positive" if tuned_lr.predict_proba(input_data)[0][1] >= lr_thresh else "Negative"
            ],
            "Probability (%)": [
                tuned_rf.predict_proba(input_data)[0][1] * 100,
                tuned_dt.predict_proba(input_data)[0][1] * 100,
                tuned_lr.predict_proba(input_data)[0][1] * 100
            ]
        })

        csv_data = download_results.to_csv(index=False)

        st.download_button(
            label="📥 Download Prediction Results",
            data=csv_data,
            file_name="diabetes_prediction_results.csv",
            mime="text/csv"
        )

        st.caption(
            "This is an ML-based risk estimate, not a medical diagnosis."
        )
    
    st.divider()

    st.subheader("Manual Prediction Testing")

    st.write(
        "Results from five predefined test cases evaluated "
        "using all three tuned machine learning models."
    )

    # Test case input details
    test_inputs = pd.DataFrame([
        {
            "Test Case": "Test 1 - Lower Risk",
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
            "Test Case": "Test 2 - Higher Risk",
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
            "Test Case": "Test 3 - Younger Patient",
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
            "Test Case": "Test 4 - Mixed Risk",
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
            "Test Case": "Test 5 - Older Patient",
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

    st.markdown("### Test Patient Profiles")

    st.dataframe(
        test_inputs,
        use_container_width=True,
        hide_index=True
    )
    st.markdown("### Model Prediction Comparison")

    
    # Generate predictions dynamically for all test patients
    test_results_list = []

    for _, patient in test_inputs.iterrows():

        patient_data = pd.DataFrame([{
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

        result = {"Test Case": patient["Test Case"]}

        for model_name, model in [
            ("Random Forest", tuned_rf),
            ("Decision Tree", tuned_dt),
            ("Logistic Regression", tuned_lr)
        ]:
            threshold = getattr(model, "selected_threshold_", 0.5)
            probability = model.predict_proba(patient_data)[0][1] * 100
            prediction = 1 if (probability / 100.0) >= threshold else 0

            result[model_name] = (
                f"{'Positive' if prediction == 1 else 'Negative'} "
                f"({probability:.2f}%)"
            )

        test_results_list.append(result)

    test_results = pd.DataFrame(test_results_list)

    st.dataframe(
        test_results,
        use_container_width=True,
        hide_index=True
    )

    
# --------------------------------------------------
# CLUSTERING ANALYSIS
# ------------------------------------------------


elif page == "Clustering Analysis":

    st.header("Clustering Analysis")
    st.write(
        "K-Means clustering analysis using Dataset 2 "
        "to identify groups of patients with similar characteristics."
    )

    # Load clustered dataset
    clustered_df = pd.read_csv(
        "dataset/diabetes_dataset2_clustered.csv"
    )

    # Evaluation metrics
    st.subheader("Clustering Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("Number of Clusters", "6")
    col2.metric("Silhouette Score", "0.5364")
    col3.metric("Total Records", f"{len(clustered_df):,}")

    st.caption(
        "The silhouette score measures cluster separation. Improved from baseline 0.2394 "
        "to 0.5364 (+125% improvement) using PCA dimensionality reduction (3 components) with standardized features."
    )

    st.divider()

    # Cluster sizes
    st.subheader("Cluster Distribution")

    cluster_sizes = (
        clustered_df["Clusters"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(cluster_sizes)

    st.dataframe(
        cluster_sizes.rename("Number of Patients"),
        use_container_width=True
    )

    st.divider()

    # Diabetes rate per cluster
    st.subheader("Diabetes Rate by Cluster")

    diabetes_rate = (
        clustered_df.groupby("Clusters")["diabetes"]
        .mean() * 100
    )

    st.bar_chart(
        diabetes_rate.rename("Diabetes Rate (%)")
    )

    st.dataframe(
        diabetes_rate.round(2).rename("Diabetes Rate (%)"),
        use_container_width=True
    )

    st.divider()

    # Average health measurements
    st.subheader("Average Health Measurements by Cluster")

    cluster_averages = (
        clustered_df.groupby("Clusters")[
            ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
        ]
        .mean()
        .round(2)
    )

    st.dataframe(
        cluster_averages,
        use_container_width=True
    )

    st.divider()

    # Diabetes distribution
    st.subheader("Diabetes Distribution Within Clusters")

    diabetes_distribution = (
        pd.crosstab(
            clustered_df["Clusters"],
            clustered_df["diabetes"],
            normalize="index"
        ) * 100
    )

    diabetes_distribution.columns = [
        "No Diabetes (%)",
        "Diabetes (%)"
    ]

    st.dataframe(
        diabetes_distribution.round(2),
        use_container_width=True
    )