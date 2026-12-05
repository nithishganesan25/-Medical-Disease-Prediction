import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, Birch, MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score

print("Loading dataset...", flush=True)
df = pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")
y_true = df["diabetes"].values

# Categorical dummies
df_ohe = pd.get_dummies(df.drop("diabetes", axis=1), columns=["gender", "smoking_history"], dtype=int)

# Candidate feature subsets
feature_dict = {
    "All_15": df_ohe,
    "Core_4": df[["age", "bmi", "HbA1c_level", "blood_glucose_level"]],
    "Clinical_6": df[["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]],
    "Glycemic_2": df[["HbA1c_level", "blood_glucose_level"]],
    "Glycemic_Age_3": df[["HbA1c_level", "blood_glucose_level", "age"]],
    "Metabolic_3": df[["bmi", "HbA1c_level", "blood_glucose_level"]],
    "Categorical_Smoking": pd.get_dummies(df[["smoking_history"]], dtype=int),
    "Categorical_Gender_Smoking": pd.get_dummies(df[["gender", "smoking_history"]], dtype=int),
    "Comorbid_Hypertension_Heart": df[["hypertension", "heart_disease"]],
}

scalers = {
    "Standard": StandardScaler(),
    "MinMax": MinMaxScaler(),
    "Robust": RobustScaler(),
}

np.random.seed(42)
eval_idx = np.random.choice(len(df), size=10000, replace=False)

records = []

print("\nStarting systematic evaluation across feature sets, scalers, and dimensionalities...", flush=True)

for fname, fdf in feature_dict.items():
    for sname, scaler in scalers.items():
        try:
            X_s = scaler.fit_transform(fdf)
        except Exception:
            continue
            
        spaces = [("Raw_Scaled", X_s)]
        if X_s.shape[1] >= 2:
            try:
                pca2 = PCA(n_components=2, random_state=42).fit_transform(X_s)
                spaces.append(("PCA-2", pca2))
            except Exception:
                pass
        if X_s.shape[1] >= 3:
            try:
                pca3 = PCA(n_components=3, random_state=42).fit_transform(X_s)
                spaces.append(("PCA-3", pca3))
            except Exception:
                pass
                
        for sp_name, X_curr in spaces:
            for k in range(2, 9):
                km = KMeans(n_clusters=k, random_state=42, n_init=5)
                lbls = km.fit_predict(X_curr)
                
                # Check cluster sizes (must have at least 2% in smallest cluster to avoid single-outlier degenerate clusters)
                counts = pd.Series(lbls).value_counts(normalize=True)
                min_pct = counts.min() * 100
                max_pct = counts.max() * 100
                
                # Fast sample silhouette
                sil = silhouette_score(X_curr[eval_idx], lbls[eval_idx])
                
                if sil >= 0.45 and min_pct >= 2.0:
                    db = davies_bouldin_score(X_curr, lbls)
                    ch = calinski_harabasz_score(X_curr, lbls)
                    ari = adjusted_rand_score(y_true, lbls)
                    
                    rates = pd.Series(y_true).groupby(lbls).mean() * 100
                    spread = rates.max() - rates.min()
                    
                    rec = {
                        "FeatureSet": fname,
                        "Scaler": sname,
                        "Space": sp_name,
                        "K": k,
                        "Silhouette": round(sil, 4),
                        "DaviesBouldin": round(db, 4),
                        "CalinskiHarabasz": round(ch, 1),
                        "ARI": round(ari, 4),
                        "MinClusterPct": round(min_pct, 2),
                        "MaxClusterPct": round(max_pct, 2),
                        "DiabetesSpread": round(spread, 2),
                        "ClusterRates": [round(r, 1) for r in rates.tolist()]
                    }
                    records.append(rec)
                    print(f"[{fname:15} | {sname:8} | {sp_name:10} | K={k}] -> Sil: {sil:.4f}, DB: {db:.4f}, CH: {ch:8.1f}, ARI: {ari:.4f}, Min%: {min_pct:4.1f}%", flush=True)

res_df = pd.DataFrame(records)
res_df = res_df.sort_values(by="Silhouette", ascending=False)
res_df.to_csv("scratch/high_silhouette_results.csv", index=False)

print("\n" + "="*80, flush=True)
print("TOP 20 CONFIGURATIONS SORTED BY SILHOUETTE SCORE (MinClusterPct >= 2%):", flush=True)
print("="*80, flush=True)
print(res_df.head(20).to_string(), flush=True)
