import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, 
    PowerTransformer, QuantileTransformer, Normalizer
)
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, Birch, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, 
    calinski_harabasz_score, adjusted_rand_score
)

df = pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")
y_true = df["diabetes"].values

df_ohe = pd.get_dummies(df.drop("diabetes", axis=1), columns=["gender", "smoking_history"], dtype=int)

feature_sets = {
    "All_15": df_ohe,
    "Core_4": df[["age", "bmi", "HbA1c_level", "blood_glucose_level"]],
    "Glycemic_2": df[["HbA1c_level", "blood_glucose_level"]],
    "Metabolic_3": df[["bmi", "HbA1c_level", "blood_glucose_level"]],
    "Clinical_6": df[["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]],
}

scalers = {
    "Standard": StandardScaler(),
    "MinMax": MinMaxScaler(),
    "Robust": RobustScaler(),
    "Power": PowerTransformer(method="yeo-johnson"),
    "Quantile": QuantileTransformer(n_quantiles=1000, random_state=42),
    "Normalizer": Normalizer(),
}

np.random.seed(42)
eval_idx = np.random.choice(len(df), size=10000, replace=False)

results = []

print("Running wide-net clustering exploration...")

for f_name, f_data in feature_sets.items():
    for s_name, scaler in scalers.items():
        try:
            X_scaled = scaler.fit_transform(f_data)
        except Exception:
            continue
            
        dim_reductions = [("None", X_scaled)]
        if X_scaled.shape[1] >= 2:
            try:
                pca2 = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
                dim_reductions.append(("PCA-2", pca2))
            except Exception:
                pass
        if X_scaled.shape[1] >= 3:
            try:
                pca3 = PCA(n_components=3, random_state=42).fit_transform(X_scaled)
                dim_reductions.append(("PCA-3", pca3))
            except Exception:
                pass
                
        for d_name, X_space in dim_reductions:
            for k in range(2, 8):
                # KMeans
                km = KMeans(n_clusters=k, random_state=42, n_init=5)
                lbls = km.fit_predict(X_space)
                
                # Check cluster balance
                counts = pd.Series(lbls).value_counts(normalize=True)
                min_pct = counts.min() * 100
                max_pct = counts.max() * 100
                
                # Compute metrics
                sil = silhouette_score(X_space[eval_idx], lbls[eval_idx])
                
                # Only record promising or standard configs
                if sil > 0.50:
                    db = davies_bouldin_score(X_space, lbls)
                    ch = calinski_harabasz_score(X_space, lbls)
                    ari = adjusted_rand_score(y_true, lbls)
                    
                    rates = pd.Series(y_true).groupby(lbls).mean() * 100
                    spread = rates.max() - rates.min()
                    
                    results.append({
                        "Features": f_name,
                        "Scaler": s_name,
                        "DimRed": d_name,
                        "K": k,
                        "Silhouette": round(sil, 4),
                        "DB_Index": round(db, 4),
                        "CH_Score": round(ch, 1),
                        "ARI": round(ari, 4),
                        "MinCluster%": round(min_pct, 2),
                        "MaxCluster%": round(max_pct, 2),
                        "DiabetesSpread%": round(spread, 2),
                        "Rates": [round(r, 1) for r in rates.tolist()]
                    })
                    print(f"[{f_name} | {s_name} | {d_name} | K={k}] -> Sil: {sil:.4f}, DB: {db:.4f}, ARI: {ari:.4f}, Min%: {min_pct:.1f}%")

res_df = pd.DataFrame(results)
if not res_df.empty:
    res_df = res_df.sort_values(by="Silhouette", ascending=False)
    res_df.to_csv("scratch/high_silhouette_exploration.csv", index=False)
    print("\nTop 15 Configurations by Silhouette:")
    print(res_df.head(15).to_string())
else:
    print("No configs with Silhouette > 0.50 found.")
