import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import X_test, X_train, y_train, y_test
from src.data_preprocessing import X1_test, X1_train, y1_train, y1_test


#--------------Scaler--------------

scaler = StandardScaler()

#StandardScaler helps put features on comparable scales. For example, age might range from 0 to 80, while blood glucose can range into the hundreds.

X1_train_scaled = scaler.fit_transform(X1_train)
X1_test_scaled = scaler.transform(X1_test)

#-------------Logistic Regression Model-----------------

model = LogisticRegression(max_iter=1000)
#max_iter=1000 allows the algorithm up to 1,000 optimization iterations to find suitable parameters

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

precision = precision_score(y_test, y_pred)
print("Precision:", precision)
recall = recall_score(y_test, y_pred)
print("Recall:", recall)

f1 = f1_score(y_test, y_pred)
print("F1 Score:", f1)

#------------------Model Training for Dataset 2-----------------

model1 = LogisticRegression(max_iter=1000)
model_balanced = LogisticRegression(max_iter=2000, class_weight="balanced")

model1.fit(X1_train_scaled,y1_train)
model_balanced.fit(X1_train_scaled, y1_train)
y1_pred=model1.predict(X1_test_scaled)
y1_pred_balanced = model_balanced.predict(X1_test_scaled)

accuracy1=accuracy_score(y1_test,y1_pred)
accuracy_balanced = accuracy_score(y1_test, y1_pred_balanced)
print("Balanced Model Accuracy:", accuracy_balanced)
print("Model Accuracy1:", accuracy1)

cm1 = confusion_matrix(y1_test, y1_pred)
cm_balanced = confusion_matrix(y1_test, y1_pred_balanced)
print("Balanced Model Confusion Matrix:")
print(cm_balanced)
print("Confusion Matrix:")
print(cm1)

precision1 = precision_score(y1_test, y1_pred)
precision_balanced = precision_score(y1_test, y1_pred_balanced)
print("Balanced Model Precision:", precision_balanced)
print("Precision:", precision1)
recall1 = recall_score(y1_test, y1_pred)
recall_balanced = recall_score(y1_test, y1_pred_balanced)
print("Balanced Model Recall:", recall_balanced)
print("Recall:", recall1)

f1_1 = f1_score(y1_test, y1_pred)
f1_balanced = f1_score(y1_test, y1_pred_balanced)
print("Balanced Model F1 Score:", f1_balanced)
print("F1 Score:", f1_1) 

balanced_accuracy = balanced_accuracy_score(y_test,y_pred)
print("Dataset 1 Balanced Accuracy: ",balanced_accuracy)

balanced_accuracy1= balanced_accuracy_score(y1_test,y1_pred)
print("Dataset 2 Balanced Accuracy: ",balanced_accuracy1)

balanced_accuracy_balanced=balanced_accuracy_score(y1_test,y1_pred_balanced)
print("Dataset 2 Balanced Accuracy Balanced: ",balanced_accuracy_balanced)

#------------------Decision Tree Model-------------------------

#Dataset 1
dt_model = DecisionTreeClassifier()

dt_model.fit(X_train,y_train)

dt_yprdic=dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test,dt_yprdic)
dt_confusion = confusion_matrix(y_test,dt_yprdic)
dt_precision = precision_score(y_test,dt_yprdic)
dt_recall = recall_score(y_test,dt_yprdic)
dt_f1 = f1_score(y_test,dt_yprdic)

print("Decision Tree Accuracy: ", dt_accuracy)
print("Decision Tree Confusion Matrix: ", dt_confusion)
print("Decision Tree Precision: ", dt_precision)
print("Decision Tree Recall: ", dt_recall)
print("Decision Tree f1: ", dt_f1)

#Dataset 2

dt_model1 = DecisionTreeClassifier()
dt_model1_balanced = DecisionTreeClassifier(class_weight="balanced")


dt_model1.fit(X1_train,y1_train)
dt_model1_balanced.fit(X1_train_scaled,y1_train)

dt_y1prdic=dt_model1.predict(X1_test)
dt_y1prdic_balanced=dt_model1_balanced.predict(X1_test_scaled)

dt_accuracy1 = accuracy_score(y1_test,dt_y1prdic)
dt_confusion1 = confusion_matrix(y1_test,dt_y1prdic)
dt_precision1 = precision_score(y1_test,dt_y1prdic)
dt_recall1 = recall_score(y1_test,dt_y1prdic)
dt_f1_1 = f1_score(y1_test,dt_y1prdic)

print("Decision Tree Accuracy 1: ", dt_accuracy1)
print("Decision Tree Confusion Matrix 1: ", dt_confusion1)
print("Decision Tree Precision 1: ", dt_precision1)
print("Decision Tree Recall 1: ", dt_recall1)
print("Decision Tree f1 1: ", dt_f1_1)

dt_accuracy1_balanced = accuracy_score(y1_test,dt_y1prdic_balanced)
dt_confusion1_balanced = confusion_matrix(y1_test,dt_y1prdic_balanced)
dt_precision1_balanced = precision_score(y1_test,dt_y1prdic_balanced)
dt_recall1_balanced = recall_score(y1_test,dt_y1prdic_balanced)
dt_f1_1_balanced = f1_score(y1_test,dt_y1prdic_balanced)

print("Decision Tree Accuracy 1 Balanced: ", dt_accuracy1_balanced)
print("Decision Tree Confusion Matrix 1 Balanced: ", dt_confusion1_balanced)
print("Decision Tree Precision 1 Balanced: ", dt_precision1_balanced)
print("Decision Tree Recall 1 Balanced: ", dt_recall1_balanced)
print("Decision Tree f1 1 Balanced: ", dt_f1_1_balanced)

# Balanced Accuracy

dt_balanced_accuracy = balanced_accuracy_score(y_test, dt_yprdic)
dt_balanced_accuracy1 = balanced_accuracy_score(y1_test, dt_y1prdic)
dt_balanced_accuracy1_balanced = balanced_accuracy_score(y1_test, dt_y1prdic_balanced)

print("Dataset 1 Decision Tree Balanced Accuracy:", dt_balanced_accuracy)
print("Dataset 2 Decision Tree Balanced Accuracy:", dt_balanced_accuracy1)
print("Dataset 2 Balanced Decision Tree Balanced Accuracy:", dt_balanced_accuracy1_balanced)

#--------------------------Random Forest----------------------------

#Dataset1

rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(X_train,y_train)

rf_ypred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_ypred)
rf_confusion = confusion_matrix(y_test, rf_ypred)
rf_precision = precision_score(y_test, rf_ypred)
rf_recall = recall_score(y_test, rf_ypred)
rf_f1 = f1_score(y_test, rf_ypred)
rf_balanced_accuracy = balanced_accuracy_score(y_test, rf_ypred)

print("Random Forest Accuracy:", rf_accuracy)
print("Random Forest Confusion Matrix:", rf_confusion)
print("Random Forest Precision:", rf_precision)
print("Random Forest Recall:", rf_recall)
print("Random Forest F1 Score:", rf_f1)
print("Random Forest Balanced Accuracy:", rf_balanced_accuracy)

#Dataset2

rf_model1 = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)

rf_model1.fit(X1_train, y1_train)

rf_y1pred = rf_model1.predict(X1_test)

rf_accuracy1 = accuracy_score(y1_test, rf_y1pred)
rf_confusion1 = confusion_matrix(y1_test, rf_y1pred)
rf_precision1 = precision_score(y1_test, rf_y1pred)
rf_recall1 = recall_score(y1_test, rf_y1pred)
rf_f1_1 = f1_score(y1_test, rf_y1pred)
rf_balanced_accuracy1 = balanced_accuracy_score(y1_test, rf_y1pred)

print("Random Forest Dataset 2 Accuracy:", rf_accuracy1)
print("Random Forest Dataset 2 Confusion Matrix:", rf_confusion1)
print("Random Forest Dataset 2 Precision:", rf_precision1)
print("Random Forest Dataset 2 Recall:", rf_recall1)
print("Random Forest Dataset 2 F1 Score:", rf_f1_1)
print("Random Forest Dataset 2 Balanced Accuracy:", rf_balanced_accuracy1)