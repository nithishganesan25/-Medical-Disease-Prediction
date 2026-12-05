import os
import pandas as pd

_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_raw1 = os.path.join(_base_dir, "dataset", "diabetes_risk_prediction_dataset.csv")
_raw2 = os.path.join(_base_dir, "dataset", "diabetes_prediction_dataset.csv")

df = pd.read_csv(_raw1 if os.path.exists(_raw1) else "dataset/diabetes_risk_prediction_dataset.csv")
df1 = pd.read_csv(_raw2 if os.path.exists(_raw2) else "dataset/diabetes_prediction_dataset.csv")

#-------------Data Inspection---------

print("Dataset 1")
print("Original df shape:", df.shape)
print("Missing values in df:", df.isnull().sum())
print("Duplicated values in df:", df.duplicated().sum())
print("Target variable distribution in df:\n", df['class'].value_counts())

print("\nDataset 2")
print("Original df1 shape:", df1.shape) 
print("Missing values in df1:", df1.isnull().sum())
print("Duplicated values in df1:", df1.duplicated().sum())
print("Target variable distribution in df1:\n", df1['diabetes'].value_counts())

#-------------Removing Duplicates----------------

df_cleaned = df.drop_duplicates()
df1_cleaned = df1.drop_duplicates()

print("\nCleaned Datasets")
print("Cleaned df shape:", df_cleaned.shape)
print("df_cleaned duplicated values:", df_cleaned.duplicated().sum())
print("Cleaned df1 shape:", df1_cleaned.shape)
print("df1_cleaned duplicated values:", df1_cleaned.duplicated().sum())

#-------------Data Validation---------------------

print(df_cleaned.dtypes)
for column in df_cleaned.columns:
    print(f"Column: {column}, Data Type: {df_cleaned[column].dtype}")

print(df1_cleaned.dtypes)
for column in df1_cleaned.columns:
    print(f"Column: {column}, Data Type: {df1_cleaned[column].dtype}")

#-------------Numerical Data Analysis---------------------

print("Age below 0: ", (df_cleaned['Age'] < 0).sum())
print("Age below 0 in df1_cleaned: ", (df1_cleaned['age'] < 0).sum())
print("Bmi at or below 0 in df1_cleaned: ", (df1_cleaned['bmi'] <= 0).sum())
print("HbA1c_level at or below 0 in df1_cleaned: ", (df1_cleaned['HbA1c_level'] <= 0).sum())
print("Blood_glucose_level at or below 0 in df1_cleaned: ", (df1_cleaned['blood_glucose_level'] <= 0).sum())

for column in ["hypertension", "heart_disease", "diabetes"]:
    print(column, ":", sorted(df1_cleaned[column].unique()))

#---------------Check Categorical Data---------------------
print("Dataset 1 Categorical Data:")
categorical_columns_df = [
    "Gender",
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "Genital thrush",
    "visual blurring",
    "Itching",
    "Irritability",
    "delayed healing",
    "partial paresis",
    "muscle stiffness",
    "Alopecia",
    "Obesity",
    "class"
]
for column in categorical_columns_df:
    print(f"Column: {column}, Unique Values: {df_cleaned[column].unique()}")

print("\nDataset 2 Categorical Data:")
categorical_columns_df1 = [
    "gender",
    "smoking_history"
]
for column in categorical_columns_df1:
    print(f"Column: {column}, Unique Values: {df1_cleaned[column].unique()}")

print("Dataset 1: ", df_cleaned.shape)
print("Dataset 2: ", df1_cleaned.shape)

print("\nDataset 1: ", df_cleaned['class'].value_counts())
print("\nDataset 2: ", df1_cleaned['diabetes'].value_counts())

#-------------BMI Filtering---------------------

adult_low = (df1_cleaned["bmi"] < 12) & (df1_cleaned["age"] >= 18)
extreme_high = df1_cleaned["bmi"] > 80

df1_before_bmi_filter = df1_cleaned.copy()

to_drop = adult_low | extreme_high
df1_cleaned[to_drop].to_csv("removed_bmi_rows.csv", index=False)  # audit trail
df1_cleaned = df1_cleaned[~to_drop].reset_index(drop=True)

print("Rows before BMI filtering:", len(df1_before_bmi_filter))
print("Rows after BMI filtering:", len(df1_cleaned))   # should be 23 fewer

#----------------------------Save the cleaned datasets-----------------------
_out1 = os.path.join(_base_dir, "dataset", "diabetes_dataset1_cleaned.csv")
_out2 = os.path.join(_base_dir, "dataset", "diabetes_dataset2_cleaned.csv")

df_cleaned.to_csv(_out1, index=False)
df1_cleaned.to_csv(_out2, index=False)

print("Both cleaned datasets saved successfully!")
