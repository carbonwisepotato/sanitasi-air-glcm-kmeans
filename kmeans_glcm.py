import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

print("Memuat data fitur GLCM...")
# 1. Baca file CSV hasil ekstraksi fitur
df = pd.read_csv("fitur_glcm_hasil.csv")

# 2. Ambil kolom fitur numerik saja (Contrast, Dissimilarity, Homogeneity, Energy, Correlation)
X = df[["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"]].values

# 3. Normalisasi data (StandardScaler) agar semua fitur memiliki bobot yang seimbang
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Jalankan K-Means Clustering dengan K = 3
print("Menjalankan K-Means Clustering (K=3)...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster_Prediksi"] = kmeans.fit_predict(X_scaled)

# 5. Simpan hasil clustering ke file CSV baru
output_csv = "hasil_clustering_glcm.csv"
df.to_csv(output_csv, index=False)
print(f"Hasil clustering berhasil disimpan ke: {output_csv}")

# 6. Menampilkan ringkasan hasil pengelompokan
print("\n--- RINGKASAN JUMLAH DATA PER KLUSTER ---")
print(df["Cluster_Prediksi"].value_counts())

# 7. Membuat visualisasi sederhana (Scatter Plot antara Contrast dan Homogeneity)
plt.figure(figsize=(8, 6))
plt.scatter(df["Contrast"], df["Homogeneity"], c=df["Cluster_Prediksi"], cmap='viridis', edgecolors='k', alpha=0.7)
plt.title("Visualisasi K-Means Clustering (GLCM Features)")
plt.xlabel("Contrast")
plt.ylabel("Homogeneity")
plt.grid(True, linestyle='--', alpha=0.5)

# Simpan grafik visualisasi
grafik_path = "grafik_cluster_glcm.png"
plt.savefig(grafik_path)
print(f"Grafik visualisasi berhasil di simpan ke: {grafik_path}")
plt.show()