import os
import csv
import numpy as np
import cv2  # Menggunakan OpenCV
from skimage.feature import graycomatrix, graycoprops

# Daftar folder dataset asli
daftar_folder = ["Dataset/Air_bersih", "Dataset/Air_Kotor", "Dataset/Air_Sangat kotor"]

# Nama folder utama untuk menyimpan hasil gambar grayscale & file teks piksel
folder_output_utama = "Dataset_Grayscale"
folder_output_txt = "Pixel_Matriks_TXT" # Folder baru khusus menyimpan file .txt matriks piksel

fitur_data = []
print("Memulai ekstraksi fitur tekstur GLCM, penyimpanan citra Grayscale, dan matriks piksel...")

for folder in daftar_folder:
    if not os.path.exists(folder):
        print(f"[PERINGATAN] Folder {folder} tidak ditemukan!")
        continue
        
    print(f"Memproses folder: {folder}")
    
    for nama_file in os.listdir(folder):
        if nama_file.lower().endswith((".png", ".jpg", ".jpeg")):
            path_file = os.path.join(folder, nama_file)
            
            try:
                # 1. Buka gambar dengan OpenCV
                img = cv2.imread(path_file)
                
                if img is None:
                    print(f"[GAGAL] Gambar tidak dapat dibaca: {nama_file}")
                    continue
                    
                # 2. Konversi ke Grayscale & Resize ke (128, 128)
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img_resized = cv2.resize(img_gray, (128, 128))
                
                # --- SIMPAN SALINAN CITRA GRAYSCALE ---
                path_folder_tujuan = os.path.join(folder_output_utama, folder)
                os.makedirs(path_folder_tujuan, exist_ok=True)
                path_simpan_gambar = os.path.join(path_folder_tujuan, nama_file)
                cv2.imwrite(path_simpan_gambar, img_resized)
                
                
                # --- SIMPAN MATRIKS PIKSEL KE FILE .TXT ---
                path_folder_txt = os.path.join(folder_output_txt, folder)
                os.makedirs(path_folder_txt, exist_ok=True)
                
                base_name = os.path.splitext(nama_file)[0]
                txt_filename = f"{base_name}_pixel.txt"
                txt_filepath = os.path.join(path_folder_txt, txt_filename)
                
                header_text = (
                    f"==================================================\n"
                    f"NAMA FOTO ASLI : {nama_file}\n"
                    f"KATEGORI       : {folder}\n"
                    f"UKURAN MATRIKS : 128 x 128 (Grayscale 0-255)\n"
                    f"=================================================="
                )
                
                np.savetxt(
                    txt_filepath, 
                    img_resized, 
                    fmt='%d', 
                    delimiter=',', 
                    header=header_text, 
                    comments=''
                )
                # ------------------------------------------
                
                # 3. Hitung GLCM menggunakan scikit-image dari array OpenCV
                glcm = graycomatrix(img_resized, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
                
                # 4. Ekstrak statistik fitur tekstur GLCM
                kontras = graycoprops(glcm, 'contrast')[0, 0]
                dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                homogenitas = graycoprops(glcm, 'homogeneity')[0, 0]
                energi = graycoprops(glcm, 'energy')[0, 0]
                korelasi = graycoprops(glcm, 'correlation')[0, 0]
                
                # Simpan fitur dan label aslinya ke dalam list
                fitur_data.append([nama_file, kontras, dissimilarity, homogenitas, energi, korelasi, folder])
                
            except Exception as e:
                print(f"[GAGAL] {nama_file}: {e}")

# 5. Simpan hasil ekstraksi fitur ke dalam file CSV
nama_file_csv = "fitur_glcm_hasil.csv"
with open(nama_file_csv, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    # Tulis header kolom
    writer.writerow(["Nama_File", "Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation", "Label_Asli"])
    # Tulis data baris per baris
    writer.writerows(fitur_data)

print(f"\nSelesai! Total gambar yang berhasil diekstrak: {len(fitur_data)} gambar.")
print(f"Hasil ekstraksi fitur GLCM disimpan ke file: {nama_file_csv}")
print(f"Salinan citra grayscale disimpan di folder: {folder_output_utama}/")
print(f"File teks matriks piksel disimpan di folder: {folder_output_txt}/") 