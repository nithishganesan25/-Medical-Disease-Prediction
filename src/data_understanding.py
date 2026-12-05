import os
import pandas as pd
import matplotlib.pyplot as plt

_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_raw1 = os.path.join(_base_dir, "dataset", "diabetes_risk_prediction_dataset.csv")
_raw2 = os.path.join(_base_dir, "dataset", "diabetes_prediction_dataset.csv")

df = pd.read_csv(_raw1 if os.path.exists(_raw1) else "dataset/diabetes_risk_prediction_dataset.csv")
df1 = pd.read_csv(_raw2 if os.path.exists(_raw2) else "dataset/diabetes_prediction_dataset.csv")

#--------------Data Inspection---------

print("Original df shape:", df.shape)
print("Missing values in df:", df.isnull().sum())
print("Duplicated values in df:", df.duplicated().sum())
print("Target variable distribution in df:\n", df['class'].value_counts())

print("Original df1 shape:", df1.shape)
print("Missing values in df1:", df1.isnull().sum())
print("Duplicated values in df1:", df1.duplicated().sum())
print("Target variable distribution in df1:\n", df1['diabetes'].value_counts())
df1.info()

#--------------Removing Duplicates----------------

print(df.isnull().sum())
print(df1.isnull().sum())

print(df1.duplicated().sum())
print(df1['diabetes'].value_counts())

df_cleaned = df.drop_duplicates()


# Check the unique values in Dataset 1's categorical columns
categorical_columns = df_cleaned.select_dtypes(include=["str"]).columns

for column in categorical_columns:
    print(f"\n{column}:")
    print(df_cleaned[column].value_counts(dropna=False))


print("Dataset 1 class labels:")
print(df_cleaned["class"].value_counts(dropna=False))

print("Unexpected class labels:")
print(set(df_cleaned["class"].unique()) - {"Positive", "Negative"})

df1_cleaned = df1.drop_duplicates()

print("Dataset 1 rows after removing duplicates:", len(df_cleaned))
print("Dataset 2 rows after removing duplicates:", len(df1_cleaned))

print("Dataset 1 remaining duplicates:", df_cleaned.duplicated().sum())
print("Dataset 2 remaining duplicates:", df1_cleaned.duplicated().sum())

#--------------Columns based Data Understanding----------------

print(df1_cleaned['diabetes'].value_counts(normalize=True) * 100)

print(df1_cleaned['gender'].unique())

print(df1_cleaned['smoking_history'].unique())

print(df1_cleaned['diabetes'].unique())

print(df1_cleaned['smoking_history'].value_counts())

print(df1_cleaned['gender'].value_counts())

print(df1_cleaned[df1_cleaned['age'] < 1])


print(df_cleaned.describe())
print(df1_cleaned.describe())

#-------------------Age Analysis------------------- 

print(df1_cleaned[df1_cleaned['age'] < 1]['diabetes'].value_counts())
print((df1_cleaned['age'] < 18).sum())

print(df1_cleaned[df1_cleaned['age'] < 18]['diabetes'].value_counts())

print("Under 18:")
print(df1_cleaned[df1_cleaned['age'] < 18]['diabetes'].value_counts())

print("\n18 and above:")
print(df1_cleaned[df1_cleaned['age'] >= 18]['diabetes'].value_counts())

print(df1_cleaned['diabetes'].value_counts())


df1_cleaned['diabetes'].value_counts().plot(kind='bar')

#df1_cleaned['hypertension'].value_counts().plot(kind='bar')
print(df1_cleaned['hypertension'].value_counts())

#--------------------Visualization--------------------
plt.hist(df1_cleaned['age'])
plt.xlabel("Age")
plt.ylabel("Number of People")
plt.title("Age Distribution")
plt.show()

plt.hist(df1_cleaned['bmi'])
plt.xlabel("BMI")
plt.ylabel("Number of People")  
plt.title("BMI Distribution")
plt.show()

plt.hist(df1_cleaned['HbA1c_level'])
plt.xlabel("HbA1c Level")
plt.ylabel("Number of People")
plt.title("HbA1c Level Distribution")
plt.show()

plt.hist(df1_cleaned['blood_glucose_level'])
plt.xlabel("Blood Glucose Level")
plt.ylabel("Number of People")
plt.title("Blood Glucose Level Distribution")
plt.show()


df1_cleaned['hypertension'].value_counts().plot(kind='bar')
plt.xlabel("Hypertension")
plt.ylabel("Number of People")
plt.title("Hypertension Distribution")
plt.xticks(rotation=0)
plt.show()

df1_cleaned['heart_disease'].value_counts().plot(kind='bar')

plt.xlabel("Heart Disease")
plt.ylabel("Number of People")
plt.title("Heart Disease Distribution")
plt.xticks(rotation=0)
plt.show()

df1_cleaned['smoking_history'].value_counts().plot(kind='bar')

plt.xlabel("Smoking History")
plt.ylabel("Number of People")
plt.title("Smoking History Distribution")
plt.xticks(rotation=45)
plt.show()

df1_cleaned['gender'].value_counts().plot(kind='bar')

plt.xlabel("Gender")
plt.ylabel("Number of People")
plt.title("Gender Distribution")
plt.xticks(rotation=0)
plt.show()

#-------------------Invalid Data Analysis-------------------

print("Invalid ages:", (df1_cleaned['age'] < 0).sum())

print("Invalid BMI:", (df1_cleaned['bmi'] <= 0).sum())

print("Invalid HbA1c:", (df1_cleaned['HbA1c_level'] <= 0).sum())

print("Invalid blood glucose:", (df1_cleaned['blood_glucose_level'] <= 0).sum())


print(df1_cleaned.isnull().sum())
print(df1_cleaned.isnull().sum().sum())

#---------------BMI---------------------- 

print(df1_cleaned['bmi'].min())
print(df1_cleaned['bmi'].max())
print(df1_cleaned['bmi'].describe())

print(df1_cleaned['bmi'].quantile(0.25))
print(df1_cleaned['bmi'].quantile(0.75))

#-----------------Quantile-based outlier detection for BMI----------------
q1 = df1_cleaned['bmi'].quantile(0.25)
q3 = df1_cleaned['bmi'].quantile(0.75)

IQR = q3 - q1

lower_bound = q1 - 1.5 * IQR
upper_bound = q3 + 1.5 * IQR

print(df1_cleaned[(df1_cleaned['bmi'] < lower_bound) | (df1_cleaned['bmi'] > upper_bound)])

#-----------------Outlier Detection-----------------
bmi_outliers= df1_cleaned[(df1_cleaned['bmi'] < lower_bound) | (df1_cleaned['bmi'] > upper_bound)]

print("Number of outliers in BMI:", len(bmi_outliers))

print(bmi_outliers['diabetes'].value_counts())
print(bmi_outliers['diabetes'].mean()*100) 

print("Lower BMI outlier bound:", lower_bound)
print("Upper BMI outlier bound:", upper_bound)

print("10 lowest BMI values:")
print(df1_cleaned['bmi'].nsmallest(10))

print("10 highest BMI values:")
print(df1_cleaned['bmi'].nlargest(10))

print("Records with the 5 lowest BMI values:")
print(
    df1_cleaned.loc[
        df1_cleaned['bmi'].nsmallest(5).index
    ]
)

print("Records with the 5 highest BMI values:")
print(
    df1_cleaned.loc[
        df1_cleaned['bmi'].nlargest(5).index
    ]
)

q1_age = df1_cleaned['age'].quantile(0.25)
q3_age = df1_cleaned['age'].quantile(0.75)

iqr_age = q3_age - q1_age

lower_age = q1_age - 1.5 * iqr_age
upper_age = q3_age + 1.5 * iqr_age

print("Lower age outlier bound:", lower_age)
print("Upper age outlier bound:", upper_age)

q1_hba1c = df1_cleaned['HbA1c_level'].quantile(0.25)
q3_hba1c = df1_cleaned['HbA1c_level'].quantile(0.75)

iqr_hba1c = q3_hba1c-q1_hba1c

lower_hba1c = q1_hba1c - 1.5 * iqr_hba1c
upper_hba1c = q3_hba1c + 1.5 * iqr_hba1c

print("Lower HbA1C outlier bound:", lower_hba1c)
print("Upper HbA1C outlier bound:", upper_hba1c)

q1_glucose = df1_cleaned['blood_glucose_level'].quantile(0.25)
q3_glucose = df1_cleaned['blood_glucose_level'].quantile(0.75)

iqr_glucose = q3_glucose-q1_glucose

lower_glucose = q1_glucose - 1.5 * iqr_glucose
upper_glucose = q3_glucose + 1.5 * iqr_glucose

print("Lower Glucose outlier bound:", lower_glucose)
print("Upper Glucose outlier bound:", upper_glucose)

bmi_outliers = df1_cleaned[
    (df1_cleaned['bmi'] < lower_bound) |
    (df1_cleaned['bmi'] > upper_bound)
]

age_outliers = df1_cleaned[
    (df1_cleaned['age'] < lower_age) |
    (df1_cleaned['age'] > upper_age)
]

hba1c_outliers = df1_cleaned[
    (df1_cleaned['HbA1c_level'] < lower_hba1c) |
    (df1_cleaned['HbA1c_level'] > upper_hba1c)
]

glucose_outliers = df1_cleaned[
    (df1_cleaned['blood_glucose_level'] < lower_glucose) |
    (df1_cleaned['blood_glucose_level'] > upper_glucose)
]

print("BMI outliers:", len(bmi_outliers))
print("Age outliers:", len(age_outliers))
print("HbA1c outliers:", len(hba1c_outliers))
print("Blood glucose outliers:", len(glucose_outliers))

print("Lowest HbA1c outliers:")
print(hba1c_outliers['HbA1c_level'].nsmallest(10))

print("Highest HbA1c outliers:")
print(hba1c_outliers['HbA1c_level'].nlargest(10))

print("Lowest HbA1c value in the full dataset:")
print(df1_cleaned['HbA1c_level'].min())

print("Highest HbA1c value in the full dataset:")
print(df1_cleaned['HbA1c_level'].max())

print("Lowest glucose outliers:")
print(glucose_outliers['blood_glucose_level'].nsmallest(10))

print("Highest glucose outliers:")
print(glucose_outliers['blood_glucose_level'].nlargest(10))

#-------------------Data Quality Problem---------------------

print("Dataset shape:", df1_cleaned.shape)

print("\nMissing values:")
print(df1_cleaned.isnull().sum())

print("\nInvalid ages:")
print((df1_cleaned['age'] < 0).sum())

print("\nInvalid BMI:")
print((df1_cleaned['bmi'] <= 0).sum())

print("\nInvalid HbA1c:")
print((df1_cleaned['HbA1c_level'] <= 0).sum())

print("\nInvalid blood glucose:")
print((df1_cleaned['blood_glucose_level'] <= 0).sum())

print("\nInvalid diabetes labels:")
print((~df1_cleaned['diabetes'].isin([0, 1])).sum())

#---------------------Categorical Checks-------------------------------

print("Gender values:")
print(df1_cleaned['gender'].value_counts(dropna=False))

print("\nSmoking history values:")
print(df1_cleaned['smoking_history'].value_counts(dropna=False))

print("\nHypertension values:")
print(df1_cleaned['hypertension'].value_counts(dropna=False))

print("\nHeart disease values:")
print(df1_cleaned['heart_disease'].value_counts(dropna=False))

print("Diabetes target distribution:")
print(df1_cleaned['diabetes'].value_counts())

print("\nDiabetes target percentages:")
print(df1_cleaned['diabetes'].value_counts(normalize=True) * 100)

# Step 1: Define provisional data validation rules

age_outside_range = df1_cleaned[
    (df1_cleaned["age"] < 0) |
    (df1_cleaned["age"] > 100)
]

print("Age values outside the allowed range:", len(age_outside_range))

bmi_outside_range = df1_cleaned[
    (df1_cleaned["bmi"] < 12) |
    (df1_cleaned["bmi"] > 60)
]

print("BMI values outside the allowed range:", len(bmi_outside_range))

hba1c_outside_range = df1_cleaned[
    (df1_cleaned["HbA1c_level"] < 3.5) |
    (df1_cleaned["HbA1c_level"] > 9)
]

print("HbA1c values outside the allowed range:", len(hba1c_outside_range))

glucose_outside_range = df1_cleaned[
    (df1_cleaned["blood_glucose_level"] < 70) |
    (df1_cleaned["blood_glucose_level"] > 300)
]

print("Blood glucose values outside the allowed range:", len(glucose_outside_range))

#-------------------------Check hidden missing values--------------------------

print("Checking for leading or trailing spaces:")

for column in df1_cleaned.select_dtypes(include=["object", "str"]).columns:
    print(column, df1_cleaned[column].str.strip().ne(df1_cleaned[column]).sum())

print("Gender categories:", df1_cleaned["gender"].unique())
print("Smoking history categories:", df1_cleaned["smoking_history"].unique())
print("Hypertension values:", df1_cleaned["hypertension"].unique())
print("Heart disease values:", df1_cleaned["heart_disease"].unique())
print("Diabetes target values:", df1_cleaned["diabetes"].unique())

print("BMI values outside our provisional range:")
print(bmi_outside_range[["age", "gender", "bmi", "diabetes"]].head(10))

print("BMI below 12:", (df1_cleaned["bmi"] < 12).sum())
print("BMI above 60:", (df1_cleaned["bmi"] > 60).sum())


adult_low = (df1_cleaned["bmi"] < 12) & (df1_cleaned["age"] >= 18)
extreme_high = df1_cleaned["bmi"] > 80

print("Adult BMI below 12:", adult_low.sum())
print("BMI above 80:", extreme_high.sum())
print("Total rows flagged for possible removal:",
      (adult_low | extreme_high).sum())

#-------------------Dataset 1-------------------------


print("Minimum age:", df_cleaned["Age"].min())
print("Maximum age:", df_cleaned["Age"].max())

print("Invalid ages:")
print(df_cleaned[df_cleaned["Age"] <= 0])


symptom_columns = [
    "Polyuria", "Polydipsia", "sudden weight loss",
    "weakness", "Polyphagia", "Genital thrush",
    "visual blurring", "Itching", "Irritability",
    "delayed healing", "partial paresis",
    "muscle stiffness", "Alopecia", "Obesity"
]

for column in symptom_columns:
    unexpected = set(df_cleaned[column].unique()) - {"Yes", "No"}
    print(column, "Unexpected values:", unexpected)
