import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

print("=== Starting Clustering Experiments on Dataset 2 ===")

df = pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")
print(f"Dataset shape: {df.shape}")

y_target = df["diabetes"].values

# 1. Feature sets
# A: All features one-hot encoded (current baseline approach)
df_ohe = pd.get_dummies(df.drop("diabetes", axis=1), columns=["gender", "smoking_history"], dtype=int)
features_all = df_ohe.columns.tolist()

# B: Core biometric/metabolic continuous features
features_core = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]

# C: Core continuous + clinical risk factors (hypertension, heart_disease)
features_clinical = ["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]

# D: Core continuous + hypertension + heart_disease + gender (binary: Male)
df_selective = df[["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]].copy()
df_selective["gender_Male"] = (df["gender"] == "Male").astype(int)

# Use fixed sample for fast & stable silhouette computation on 96k rows
# Also evaluate on full data for final candidates
SAMPLE_SIZE = 10000
np.random.seed(42)
sample_indices = np.random.choice(len(df), size=SAMPLE_SIZE, replace=False)

def evaluate_clustering(X_data, cluster_labels, y_true):
    # silhouette on sample
    sil = silhouette_score(X_data[sample_indices], cluster_labels[sample_indices])
    db = davies_bouldin_score(X_data, cluster_labels)
    ch = calinski_harabasz_score(X_data, cluster_labels)
    
    # cluster sizes
    sizes = pd.Series(cluster_labels).value_counts(normalize=True).sort_index().to_dict()
    min_size_pct = min(sizes.values()) * 100
    max_size_pct = max(sizes.values()) * 100
    
    # diabetes rate per cluster
    rates = pd.Series(y_true).groupby(cluster_labels).mean() * 100
    min_rate = rates.min()
    max_rate = rates.max()
    spread_rate = max_rate - min_rate
    
    return {
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 1),
        "min_cluster_pct": round(min_size_pct, 2),
        "max_cluster_pct": round(max_size_pct, 2),
        "min_diabetes_rate": round(min_rate, 2),
        "max_diabetes_rate": round(max_rate, 2),
        "diabetes_rate_spread": round(spread_rate, 2),
        "cluster_rates": [round(r, 2) for r in rates.tolist()]
    }

experiments = []

# Experiment 1: Baseline reproduction (All 15 features, StandardScaler, K=6)
scaler_std = StandardScaler()
X_all_std = scaler_std.fit_transform(df_ohe)
km_baseline = KMeans(n_clusters=6, random_state=42, n_init=10).fit(X_all_std)
m_base = evaluate_clustering(X_all_std, km_baseline.labels_, y_target)
experiments.append({"Experiment": "Baseline (All 15 feats, StdScaler, K=6)", "K": 6, "Features": "All 15", "Scaler": "Standard", "PCA": "None", **m_base})
print("Baseline K=6 Silhouette:", m_base["silhouette"])

# Experiment 2: Baseline with different K (2 to 8)
for k in [2, 3, 4, 5, 7, 8]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_all_std)
    m = evaluate_clustering(X_all_std, km.labels_, y_target)
    experiments.append({"Experiment": f"All 15 feats, StdScaler, K={k}", "K": k, "Features": "All 15", "Scaler": "Standard", "PCA": "None", **m})

# Experiment 3: Core metabolic features (age, bmi, HbA1c, glucose) with various scalers and K
for scaler_name, s_class in [("Standard", StandardScaler), ("MinMax", MinMaxScaler), ("Robust", RobustScaler)]:
    s = s_class()
    X_core = s.fit_transform(df[features_core])
    for k in [2, 3, 4, 5, 6]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_core)
        m = evaluate_clustering(X_core, km.labels_, y_target)
        experiments.append({"Experiment": f"Core 4 feats, {scaler_name}, K={k}", "K": k, "Features": "Core 4", "Scaler": scaler_name, "PCA": "None", **m})

# Experiment 4: Clinical features (Core 4 + hypertension + heart_disease)
for scaler_name, s_class in [("Standard", StandardScaler), ("MinMax", MinMaxScaler), ("Robust", RobustScaler)]:
    s = s_class()
    X_clin = s.fit_transform(df[features_clinical])
    for k in [2, 3, 4, 5, 6]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clin)
        m = evaluate_clustering(X_clin, km.labels_, y_target)
        experiments.append({"Experiment": f"Clinical 6 feats, {scaler_name}, K={k}", "K": k, "Features": "Clinical 6", "Scaler": scaler_name, "PCA": "None", **m})

# Experiment 5: PCA Dimensionality Reduction
for n_comp in [2, 3]:
    s = StandardScaler()
    X_scaled = s.fit_transform(df[features_core])
    pca = PCA(n_components=n_comp, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = round(pca.explained_variance_ratio_.sum() * 100, 1)
    for k in [2, 3, 4, 5, 6]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_pca)
        m = evaluate_clustering(X_pca, km.labels_, y_target)
        experiments.append({"Experiment": f"Core 4 feats, PCA-{n_comp} ({var_exp}%), K={k}", "K": k, "Features": "Core 4", "Scaler": "Standard", "PCA": f"PCA-{n_comp}", **m})

# Experiment 6: PCA on All 15 features
for n_comp in [2, 3, 5]:
    pca = PCA(n_components=n_comp, random_state=42)
    X_pca_all = pca.fit_transform(X_all_std)
    var_exp = round(pca.explained_variance_ratio_.sum() * 100, 1)
    for k in [2, 3, 4, 5, 6]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_pca_all)
        m = evaluate_clustering(X_pca_all, km.labels_, y_target)
        experiments.append({"Experiment": f"All 15 feats, PCA-{n_comp} ({var_exp}%), K={k}", "K": k, "Features": "All 15", "Scaler": "Standard", "PCA": f"PCA-{n_comp}", **m})

# Experiment 7: Alternative Model - Gaussian Mixture Model
for k in [3, 4, 5]:
    s = StandardScaler()
    X_core = s.fit_transform(df[features_core])
    gmm = GaussianMixture(n_components=k, random_state=42, n_init=3).fit(X_core)
    gmm_labels = gmm.predict(X_core)
    m = evaluate_clustering(X_core, gmm_labels, y_target)
    experiments.append({"Experiment": f"GMM Core 4, Standard, K={k}", "K": k, "Features": "Core 4", "Scaler": "Standard", "PCA": "None (GMM)", **m})

exp_df = pd.DataFrame(experiments)
print("\n=== TOP 20 EXPERIMENTS SORTED BY SILHOUETTE SCORE ===")
print(exp_df.sort_values(by="silhouette", ascending=False).head(20)[["Experiment", "K", "silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_pct", "max_cluster_pct", "diabetes_rate_spread"]].to_string(index=False))

exp_df.to_csv("scratch/clustering_experiment_results.csv", index=False)
print("\nSaved scratch/clustering_experiment_results.csv")

