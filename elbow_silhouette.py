import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

print("Memuat data fitur GLCM...")
df = pd.read_csv("fitur_glcm_hasil.csv")
X = df[["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"]].values

# Normalisasi data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 1. Elbow Method (Inertia)
inertias = []
K_range = range(1, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, marker='o', linestyle='-', color='b')
plt.title('Elbow Method untuk Menentukan K Optimal')
plt.xlabel('Jumlah Kluster (K)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('elbow_method.png')
print("Grafik Elbow Method berhasil disimpan ke 'elbow_method.png'")

# 2. Silhouette Score untuk K = 2 sampai 6
print("\n--- Menghitung Silhouette Score ---")
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"Jumlah Kluster (K = {k}) -> Silhouette Score: {score:.4f}")

plt.show()