import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, 
    calinski_harabasz_score, adjusted_rand_score
)
import json
import os

print("=== Evaluating MinMaxScaler + PCA-2 Clustering on Dataset 2 ===")

df = pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")
y_true = df["diabetes"].values
X = df.drop("diabetes", axis=1)
X = pd.get_dummies(X, columns=["gender", "smoking_history"], dtype=int)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"PCA-2 Explained Variance Ratio: {pca.explained_variance_ratio_.round(4)}")
print(f"Total Explained Variance: {pca.explained_variance_ratio_.sum()*100:.2f}%")

np.random.seed(42)
eval_idx = np.random.choice(len(df), size=10000, replace=False)

k_range = list(range(2, 11))
sil_list, db_list, ch_list, ari_list, wcss_list = [], [], [], [], []

print("\n--- Metrics across K=2..10 ---")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbls = km.fit_predict(X_pca)
    
    sil = silhouette_score(X_pca[eval_idx], lbls[eval_idx])
    db = davies_bouldin_score(X_pca, lbls)
    ch = calinski_harabasz_score(X_pca, lbls)
    ari = adjusted_rand_score(y_true, lbls)
    wcss = km.inertia_
    
    sil_list.append(round(sil, 4))
    db_list.append(round(db, 4))
    ch_list.append(round(ch, 1))
    ari_list.append(round(ari, 4))
    wcss_list.append(round(wcss, 1))
    
    print(f"K={k:2d} | Sil: {sil:.4f} | DB: {db:.4f} | CH: {ch:10.1f} | ARI: {ari:.4f} | WCSS: {wcss:10.1f}")

# Final chosen model K=6
kmeans_6 = KMeans(n_clusters=6, random_state=42, n_init=20)
clusters_6 = kmeans_6.fit_predict(X_pca)

df["Clusters"] = clusters_6

print("\n=== K=6 Cluster Breakdown ===")
sizes = df["Clusters"].value_counts().sort_index()
pcts = (df["Clusters"].value_counts(normalize=True).sort_index() * 100).round(2)
rates = (df.groupby("Clusters")["diabetes"].mean() * 100).round(2)

summary_table = pd.DataFrame({
    "Cluster": [f"Cluster {i}" for i in range(6)],
    "Patient Count": sizes.values,
    "Percentage (%)": pcts.values,
    "Diabetes Rate (%)": rates.values
})
print(summary_table.to_string(index=False))

print("\nClinical Means by Cluster:")
print(df.groupby("Clusters")[["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]].mean().round(2))

print("\nDemographics (Gender & Smoking) by Cluster (%):")
for col in ["gender", "smoking_history"]:
    print(f"\n--- {col} distribution across clusters (%) ---")
    ct = pd.crosstab(df["Clusters"], df[col], normalize="index") * 100
    print(ct.round(1))
