# clustering_pipeline.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import joblib   # <-- added
import warnings

warnings.filterwarnings('ignore')

# -------------------------------
# 1. Load the Feature Matrix
# -------------------------------
data = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix.csv")

print(f"✅ Data loaded successfully with shape: {data.shape}")

# Identify columns with object (string) datatype
categorical_cols = data.select_dtypes(include=['object']).columns.tolist()

# Only remove 'match_winner' if it is actually in the list
if 'match_winner' in categorical_cols:
    categorical_cols.remove('match_winner')  # Exclude the target column

# -------------------------------
# 2. Encode Categorical Columns
# -------------------------------
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

print("✅ Encoding completed.")

# -------------------------------
# 3. Fill Missing Values
# -------------------------------
if data.isnull().sum().sum() > 0:
    print("⚠️ Missing values found. Filling with 0...")
    data.fillna(0, inplace=True)
    print("✅ Missing values filled with 0.")
else:
    print("✅ No missing values found.")

# -------------------------------
# 4. Prepare Data for Clustering
# -------------------------------
X = data.drop(columns=['match_winner'])

# Scaling the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Features scaled for clustering. Shape: {X_scaled.shape}")

# -------------------------------
# 5. Elbow Method (Supporting Plot)
# -------------------------------
print("📈 Generating Elbow Plot to determine optimal clusters...")

inertia = []
cluster_range = range(1, 11)

for k in cluster_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(cluster_range, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.grid(True)
plt.show()

# -------------------------------
# 6. Apply KMeans Clustering
# -------------------------------
# Based on Elbow Plot, let's assume k=3
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

print(f"✅ KMeans clustering completed with {k} clusters.")

# Add cluster labels back to original data
data['cluster'] = cluster_labels

# Save the clustered data
data.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix_with_clusters.csv", index=False)

print("✅ Clustered data saved successfully at 'data/feature_matrix_with_clusters.csv'.")

# -------------------------------
# 7. Visualize Clusters using PCA
# -------------------------------

# -------------------------------
# 8. Save Clustering Model and Scaler
# -------------------------------
joblib.dump(kmeans, 'C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_model.pkl')
joblib.dump(scaler, 'C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_scaler.pkl')

print("✅ KMeans clustering model and scaler saved successfully!")
