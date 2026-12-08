import os
from PIL import Image
import pillow_heif

# Mendaftarkan pembaca HEIC ke Pillow
pillow_heif.register_heif_opener()

# 1. Masukkan path folder HEIC Air Kotor Anda di komputer
# (Ganti teks di dalam tanda kutip r"..." dengan hasil "Copy as path" folder HEIC air kotor Anda)
folder_sumber_heic = r"C:\Users\FIKRI AZHAR\Documents\heic air kotor"

# 2. Folder tujuan di proyek VS Code Anda
folder_tujuan_png = "Dataset/Air_kotor" 

# Buat folder tujuan jika belum ada
if not os.path.exists(folder_tujuan_png):
    os.makedirs(folder_tujuan_png)

sukses = 0
gagal = 0

print("Sedang memproses konversi foto Air Kotor...")

# Proses membaca dan konversi
for nama_file in os.listdir(folder_sumber_heic):
    if nama_file.lower().endswith(".heic"):
        path_input = os.path.join(folder_sumber_heic, nama_file)
        
        try:
            img = Image.open(path_input)
            
            # Ubah ekstensi menjadi .png
            nama_png = os.path.splitext(nama_file)[0] + ".png"
            path_output = os.path.join(folder_tujuan_png, nama_png)
            
            # Simpan ke folder Dataset/Air_kotor
            img.save(path_output, "PNG")
            sukses += 1
            print(f"[BERHASIL] {nama_file} -> {nama_png}")
            
        except Exception as e:
            gagal += 1
            print(f"[GAGAL] Memproses {nama_file}: {e}")

print(f"\n========================================")
print(f"SELESAI UNTUK AIR KOTOR!")
print(f"Berhasil dikonversi & dimasukkan: {sukses} foto")
print(f"Gagal diproses: {gagal} foto")
print(f"Tersimpan di folder: {folder_tujuan_png}/")
print(f"========================================")