# STEP 1: DATA COLLECTION 
import pandas as pd
import numpy as np
df = pd.read_csv(r"C:\Data science and gen AI\Practice\project_4\app_user_behavior_dataset.csv") # Change the path
print(df.head())

# STEP 2: DATA UNDERSTANDING 
print(df.shape)
print(df.info())
print(round(df.isnull().mean()*100))

num_col = df.select_dtypes(include=["int64","float64"]).columns
print(num_col) # 20 
cat_col = df.select_dtypes(include=["str"]).columns
print(cat_col) # 5 

# STEP 3: DATA CLEANING
df_1 = df.copy()
df_1["rating_given"] = df_1["rating_given"].fillna(df_1["rating_given"].median())
print(round(df_1.isnull().mean()*100))

# Standardise cat_columns
for c in cat_col:
    df_1[c] = df_1[c].str.strip().str.title()

# Check for duplicate 
print(df_1.duplicated().sum()) # 0
print(df_1["user_id"].duplicated().sum()) # 0

# STEPS 4 & 5: FEATURE SELECTION AND DATA SCALING
from sklearn.preprocessing import StandardScaler
id_col     = ["user_id"]
score_cols = ["engagement_score", "churn_risk_score"]
feature_cols = [c for c in num_col if c not in id_col + score_cols]
X = df_1[feature_cols]
X_scaled = StandardScaler().fit_transform(X)
print(X_scaled.shape) # (50000, 17)

# STEP 6: CLUSTERING MODEL SELECTION (K-Means vs Agglomerative)
import time
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_scaled), size=8000, replace=False)
X_sample = X_scaled[sample_idx]
def evaluate(Xe, labels):
    return (silhouette_score(Xe, labels),          
            davies_bouldin_score(Xe, labels),      
            calinski_harabasz_score(Xe, labels))   

rows = []
for k in range(2, 8):
    t = time.time()
    # K-Means: trained on all 50,000 users, scored on the sample
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    km_time = time.time() - t
    s, d, c = evaluate(X_sample, km.labels_[sample_idx])
    rows.append(["K-Means", k, s, d, c, km_time, km.inertia_])

    t = time.time()
    # Agglomerative: trained and scored on the sample only
    ag_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_sample)
    ag_time = time.time() - t
    s, d, c = evaluate(X_sample, ag_labels)
    rows.append(["Agglomerative", k, s, d, c, ag_time, np.nan])
results = pd.DataFrame(rows, columns=["model", "k", "silhouette",
                        "davies_bouldin", "calinski_harabasz", "time_sec", "inertia"])
print(results.round(3))

# STEP 7: OPTIMAL CLUSTER IDENTIFICATION (comparison plots and K-Means elbow curve)
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for m, g in results.groupby("model"):
    ax[0].plot(g.k, g.silhouette, marker="o", label=m)
    ax[1].plot(g.k, g.davies_bouldin, marker="o", label=m)
    ax[2].plot(g.k, g.calinski_harabasz, marker="o", label=m)
km_res = results[results.model == "K-Means"]
ax[3].plot(km_res.k, km_res.inertia, marker="o", color="green")

for a, t in zip(ax, ["Silhouette", "Davies-Bouldin",
                     "Calinski-Harabasz", "K-Means Elbow"]):
    a.set_title(t); a.set_xlabel("k")
ax[0].legend();plt.suptitle("Model comparison: K-Means vs Agglomerative");plt.tight_layout(); plt.show()

# STEP 8: CLUSTER ASSIGNMENT (K-Means with k=4 and PCA plot)
from sklearn.decomposition import PCA
final_km = KMeans(n_clusters=4, n_init=10, random_state=42)
df_1["cluster"] = final_km.fit_predict(X_scaled)
print(df_1["cluster"].value_counts().sort_index())
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print("Variance explained:", pca.explained_variance_ratio_.round(3))
plt.figure(figsize=(8, 6))
sc = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_1["cluster"], cmap="tab10", s=4, alpha=0.5)
plt.legend(*sc.legend_elements(), title="Cluster")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("K-Means clusters (k=4) in PCA space")
plt.show()

# STEP 9: CLUSTER-LEVEL IDENTIFICATION AND PROFILING

order = ["High Engagement", "Moderate Engagement", "Occasional", "Low Engagement / At-Risk"]
cols = ["sessions_per_week", "avg_session_duration_min", "daily_active_minutes",
        "feature_clicks_per_session", "notifications_opened_per_week", "days_since_last_login"]
z = (df_1[cols] - df_1[cols].mean()) / df_1[cols].std()
df_1["score"] = z.drop(columns="days_since_last_login").sum(axis=1) - z["days_since_last_login"]
rank = df_1.groupby("cluster")["score"].mean().sort_values(ascending=False).index
df_1["segment"] = df_1["cluster"].map(dict(zip(rank, order)))
profile = df_1.groupby("segment")[["sessions_per_week", "avg_session_duration_min", "daily_active_minutes",
        "days_since_last_login", "engagement_score", "churn_risk_score"]].mean().round(2)
profile["users"] = df_1["segment"].value_counts()
print(profile.reindex(order))
