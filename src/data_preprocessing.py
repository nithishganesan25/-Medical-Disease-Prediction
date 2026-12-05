import os
import pandas as pd
from sklearn.model_selection import train_test_split

_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ds1_path = os.path.join(_base_dir, "dataset", "diabetes_dataset1_cleaned.csv")
_ds2_path = os.path.join(_base_dir, "dataset", "diabetes_dataset2_cleaned.csv")

df = pd.read_csv(_ds1_path if os.path.exists(_ds1_path) else "dataset/diabetes_dataset1_cleaned.csv")
df1 = pd.read_csv(_ds2_path if os.path.exists(_ds2_path) else "dataset/diabetes_dataset2_cleaned.csv")

#-------------Copy of cleaned data----------------
df_cleaned = df.copy()
df1_cleaned = df1.copy()

print("Dataset 1 shape:", df_cleaned.shape)
print("Dataset 2 shape:", df1_cleaned.shape)


#--------------Symptom Based Prediction-----------------

X = df_cleaned.drop('class', axis=1)
y = df_cleaned['class'].map({'Positive': 1, 'Negative': 0})

print(y.value_counts())

X = pd.get_dummies(X, columns=["Gender"], dtype=int) 
#pd.get_dummies() is used to convert categorical variables into dummy/indicator variables. In this case, the "Gender" column is being converted into two separate columns (one for each gender) with binary values (0 or 1) indicating the presence of that gender.    

for column in X.columns:
    if X[column].dtype == "str":
        X[column]= X[column].map({'Yes': 1, 'No': 0})


print("\n--- Dataset 1 feature data types ---")
print(X.dtypes)

print("\n--- Dataset 1 remaining text columns ---")
print(X.select_dtypes(include=["object", "string"]).head())


# Split the data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)  


print(y_train.value_counts())
print(y_test.value_counts())
#Stratify to maintain class distribution
#test_size=0.2: reserve 20% for testing.
#random_state=42: make the random split reproducible when the data and code remain the same.
#stratify=y: preserve approximately the same proportion of positive and negative cases in each split.

X1 = df1_cleaned.drop('diabetes', axis=1)
y1 = df1_cleaned['diabetes']

print(y1.value_counts())

X1 = pd.get_dummies(X1, columns=["gender"], dtype=int)
X1 = pd.get_dummies(X1, columns=["smoking_history"], dtype=int)

print("\n--- Dataset 2 feature data types ---")
print(X1.dtypes)

print("\n--- Dataset 2 remaining text columns ---")
print(X1.select_dtypes(include=["object", "string"]).head())

X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42, stratify=y1)  

print(y1_train.value_counts())
print(y1_test.value_counts())

print("Dataset 1 missing values:", X.isnull().sum().sum())
print("Dataset 2 missing values:", X1.isnull().sum().sum())

print("Dataset 1 target values:", sorted(y.unique()))
print("Dataset 2 target values:", sorted(y1.unique()))

print("Dataset 1 training set shape:", X_train.shape, y_train.shape)
print("Dataset 1 testing set shape:", X_test.shape, y_test.shape)
print("Dataset 2 training set shape:", X1_train.shape, y1_train.shape)
print("Dataset 2 testing set shape:", X1_test.shape, y1_test.shape)
