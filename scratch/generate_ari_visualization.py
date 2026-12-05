"""
ARI (Adjusted Rand Index) Visualization Generator
Computes ARI for K=2..10 against the diabetes label (external evaluation only).
Saves ari_vs_k.png to outputs/visualizations/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, adjusted_rand_score
)
import json
import os

OUTPUT_DIR = "outputs/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("dataset/diabetes_dataset2_cleaned.csv")
print(f"Shape: {df.shape}")

# Target label used ONLY for external evaluation (not for clustering)
y_true = df["diabetes"].values

# ── Preprocessing (must mirror clustering.py exactly) ────────────────────────
X = df.drop("diabetes", axis=1)
X = pd.get_dummies(X, columns=["gender", "smoking_history"], dtype=int)
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca     = PCA(n_components=3, random_state=42)
X_pca   = pca.fit_transform(X_scaled)

print(f"PCA explained variance: {pca.explained_variance_ratio_.round(4)}")
print(f"Total: {pca.explained_variance_ratio_.sum()*100:.2f}%")

# ── Evaluate K=2..10 ─────────────────────────────────────────────────────────
print("\n--- ARI Evaluation Across K (diabetes label used ONLY after clustering) ---")
np.random.seed(42)
eval_idx = np.random.choice(len(df), size=min(10000, len(df)), replace=False)

K_RANGE   = range(2, 11)
k_list    = list(K_RANGE)
ari_scores  = []
sil_scores  = []
wcss_values = []

for k in k_list:
    km   = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbls = km.fit_predict(X_pca)
    ari  = adjusted_rand_score(y_true, lbls)
    sil  = silhouette_score(X_pca[eval_idx], lbls[eval_idx])
    wcss_values.append(km.inertia_)
    ari_scores.append(ari)
    sil_scores.append(sil)
    print(f"  K={k:2d}  ARI={ari:.4f}  Silhouette={sil:.4f}  WCSS={km.inertia_:,.0f}")

# ── 1. ARI vs K ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#E74C3C" if s == max(ari_scores) else "#2196F3" for s in ari_scores]
ax.plot(k_list, ari_scores, marker="o", color="#2196F3", linewidth=2.5,
        markersize=9, zorder=3, label="ARI Score")
ax.scatter(
    [k_list[ari_scores.index(max(ari_scores))]],
    [max(ari_scores)],
    color="#E74C3C", zorder=5, s=120, label=f"Best ARI = {max(ari_scores):.4f}"
)
for k, v in zip(k_list, ari_scores):
    ax.annotate(f"{v:.3f}", (k, v), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9, color="#333")

ax.axhline(0, color="#aaa", linestyle="--", linewidth=0.8, label="ARI = 0 (random)")
ax.set_xlabel("Number of Clusters (K)", fontsize=13)
ax.set_ylabel("Adjusted Rand Index (ARI)", fontsize=13)
ax.set_title("Adjusted Rand Index vs K  —  Dataset 2 (PCA Space)", fontsize=14, fontweight="bold")
ax.set_xticks(k_list)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
path = f"{OUTPUT_DIR}/ari_vs_k.png"
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {path}")

# ── 2. Combined overview: Silhouette + ARI side-by-side ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
ax1.plot(k_list, sil_scores, marker="o", color="#27AE60", linewidth=2.5,
         markersize=8, label="Silhouette Score")
ax1.set_xlabel("K", fontsize=12)
ax1.set_ylabel("Silhouette Score", fontsize=12)
ax1.set_title("Silhouette Score vs K", fontsize=13, fontweight="bold")
ax1.set_xticks(k_list)
ax1.grid(axis="y", alpha=0.3)

ax2 = axes[1]
ax2.plot(k_list, ari_scores, marker="s", color="#E67E22", linewidth=2.5,
         markersize=8, label="ARI Score")
ax2.axhline(0, color="#aaa", linestyle="--", linewidth=0.8)
ax2.set_xlabel("K", fontsize=12)
ax2.set_ylabel("Adjusted Rand Index", fontsize=12)
ax2.set_title("Adjusted Rand Index (ARI) vs K", fontsize=13, fontweight="bold")
ax2.set_xticks(k_list)
ax2.grid(axis="y", alpha=0.3)

plt.suptitle("Cluster Quality Comparison: Silhouette & ARI  —  Dataset 2",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
path2 = f"{OUTPUT_DIR}/silhouette_ari_comparison.png"
plt.savefig(path2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {path2}")

# ── 3. Elbow Curve (WCSS) ─────────────────────────────────────────────────────
# (Re-generated with K=2..10 range matching ARI range)
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(k_list, wcss_values, marker="o", color="#8E44AD", linewidth=2.5,
        markersize=8, label="WCSS (Inertia)")
ax.set_xlabel("Number of Clusters (K)", fontsize=13)
ax.set_ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=13)
ax.set_title("Elbow Method — WCSS vs K  (Dataset 2, PCA Space)", fontsize=14, fontweight="bold")
ax.set_xticks(k_list)
for k, v in zip(k_list, wcss_values):
    ax.annotate(f"{v:,.0f}", (k, v), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8, color="#555")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=10)
plt.tight_layout()
elbow_path = f"{OUTPUT_DIR}/clustering_elbow_method.png"
plt.savefig(elbow_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved (refreshed): {elbow_path}")

# ── Print summary table ───────────────────────────────────────────────────────
print("\n=== ARI Summary Table ===")
print(f"{'K':>3}  {'ARI':>8}  {'Silhouette':>11}  {'WCSS':>14}")
for k, a, s, w in zip(k_list, ari_scores, sil_scores, wcss_values):
    print(f"{k:>3}  {a:>8.4f}  {s:>11.4f}  {w:>14,.0f}")

best_k = k_list[ari_scores.index(max(ari_scores))]
print(f"\nBest ARI at K={best_k}: {max(ari_scores):.4f}")
print("NOTE: ARI uses actual diabetes labels ONLY as an external evaluation metric.")
print("      Labels were NEVER used during clustering (no data leakage).")

# ── Persist ARI values to clustering_metrics_summary.json ────────────────────
json_path = "scratch/clustering_metrics_summary.json"
if os.path.exists(json_path):
    with open(json_path, "r") as f:
        summary = json.load(f)
else:
    summary = {}

summary["ari_evaluation"] = [
    {"k": k, "ari": round(a, 4), "silhouette": round(s, 4)}
    for k, a, s in zip(k_list, ari_scores, sil_scores)
]
summary["best_ari"] = {
    "k": best_k,
    "ari": round(max(ari_scores), 4)
}
summary["wcss_values"] = [
    {"k": k, "wcss": round(w, 1)} for k, w in zip(k_list, wcss_values)
]
summary["visualizations_saved"] = list(set(
    summary.get("visualizations_saved", []) + [
        "ari_vs_k.png",
        "silhouette_ari_comparison.png",
        "clustering_elbow_method.png"
    ]
))

with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nUpdated metrics saved to: {json_path}")
print("Done.")
