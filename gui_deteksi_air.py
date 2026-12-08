import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


class DeteksiSanitasiAirGUI:
    def __init__(self, root, csv_path="fitur_glcm_hasil.csv"):
        self.root = root
        self.root.title("Deteksi Tingkat Kebersihan Sanitasi Air (GLCM + K-Means)")
        self.root.geometry("760x500")
        self.root.resizable(False, False)

        self.fitur_cols = ["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"]
        self.scaler, self.kmeans, self.cluster_to_label = self._latihkan_model(csv_path)

        self._bangun_ui()

    def _latihkan_model(self, csv_path):
        df = pd.read_csv(csv_path)
        X = df[self.fitur_cols].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        df["Cluster"] = kmeans.fit_predict(X_scaled)

        # Urutkan klaster berdasarkan rata-rata Contrast (terendah -> Air Bersih, tertinggi -> Air Sangat Kotor)
        urutan_klaster = df.groupby("Cluster")["Contrast"].mean().sort_values().index.tolist()
        nama_kategori = ["Air Bersih", "Air Kotor", "Air Sangat Kotor"]
        cluster_to_label = {cl: label for cl, label in zip(urutan_klaster, nama_kategori)}

        return scaler, kmeans, cluster_to_label

    def _ekstrak_fitur_citra(self, path_gambar):
        img = cv2.imread(path_gambar)
        if img is None:
            raise ValueError("File gambar tidak dapat dibaca atau format tidak didukung.")

        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_resized = cv2.resize(img_gray, (128, 128))

        glcm = graycomatrix(
            img_resized,
            distances=[1],
            angles=[0],
            levels=256,
            symmetric=True,
            normed=True,
        )

        fitur = {
            "Contrast": float(graycoprops(glcm, "contrast")[0, 0]),
            "Dissimilarity": float(graycoprops(glcm, "dissimilarity")[0, 0]),
            "Homogeneity": float(graycoprops(glcm, "homogeneity")[0, 0]),
            "Energy": float(graycoprops(glcm, "energy")[0, 0]),
            "Correlation": float(graycoprops(glcm, "correlation")[0, 0]),
        }
        return fitur, img_resized

    def _bangun_ui(self):
        judul = tk.Label(
            self.root,
            text="Klasifikasi Sanitasi Air Berbasis Fitur GLCM & K-Means",
            font=("Segoe UI", 14, "bold"),
            pady=12,
        )
        judul.pack()

        main_frame = tk.Frame(self.root, padx=16, pady=8)
        main_frame.pack(fill="both", expand=True)

        # Panel kiri: Preview gambar
        left_frame = tk.LabelFrame(main_frame, text="Preview Citra (128x128 Grayscale)", padx=10, pady=10)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.label_gambar = tk.Label(left_frame, text="Belum ada foto dipilih", width=34, height=14, bg="#eeeeee")
        self.label_gambar.pack(pady=8)

        btn_pilih = tk.Button(
            left_frame,
            text="Pilih Foto Air...",
            font=("Segoe UI", 10, "bold"),
            command=self.pilih_dan_prediksi,
            padx=14,
            pady=6,
        )
        btn_pilih.pack(pady=6)

        # Panel kanan: Hasil prediksi & nilai fitur
        right_frame = tk.LabelFrame(main_frame, text="Hasil Analisis", padx=14, pady=12, width=340)
        right_frame.pack(side="right", fill="both", expand=True)

        tk.Label(right_frame, text="Kategori Terdeteksi:", font=("Segoe UI", 10)).pack(anchor="w")
        self.lbl_hasil = tk.Label(
            right_frame,
            text="-",
            font=("Segoe UI", 16, "bold"),
            fg="#1b5e20",
            pady=6,
        )
        self.lbl_hasil.pack(anchor="w")

        self.lbl_klaster = tk.Label(right_frame, text="Klaster K-Means: -", font=("Segoe UI", 10))
        self.lbl_klaster.pack(anchor="w", pady=(0, 10))

        self.text_fitur = tk.Text(right_frame, height=11, width=38, font=("Consolas", 10), state="disabled")
        self.text_fitur.pack(fill="both", expand=True)

    def pilih_dan_prediksi(self):
        path_file = filedialog.askopenfilename(
            title="Pilih Foto Sampel Air",
            filetypes=[("File Gambar", "*.png *.jpg *.jpeg")],
        )
        if not path_file:
            return

        try:
            fitur, img_resized = self._ekstrak_fitur_citra(path_file)

            # Tampilkan preview gambar grayscale yang sudah di-resize 128x128
            pil_img = Image.fromarray(img_resized).resize((220, 220), Image.Resampling.NEAREST)
            self.tk_img = ImageTk.PhotoImage(pil_img)
            self.label_gambar.config(image=self.tk_img, text="", width=220, height=220)

            # Prediksi klaster dengan scaler & model K-Means yang sama
            vektor = np.array([[fitur[col] for col in self.fitur_cols]])
            vektor_scaled = self.scaler.transform(vektor)
            klaster_pred = int(self.kmeans.predict(vektor_scaled)[0])
            kategori_pred = self.cluster_to_label[klaster_pred]

            self.lbl_hasil.config(text=kategori_pred)
            self.lbl_klaster.config(text=f"Klaster K-Means: Klaster {klaster_pred}")

            teks_rincian = (
                f"Contrast      : {fitur['Contrast']:.4f}\n"
                f"Dissimilarity : {fitur['Dissimilarity']:.4f}\n"
                f"Homogeneity   : {fitur['Homogeneity']:.4f}\n"
                f"Energy        : {fitur['Energy']:.4f}\n"
                f"Correlation   : {fitur['Correlation']:.4f}"
            )
            self.text_fitur.config(state="normal")
            self.text_fitur.delete("1.0", tk.END)
            self.text_fitur.insert(tk.END, teks_rincian)
            self.text_fitur.config(state="disabled")

        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = DeteksiSanitasiAirGUI(root, csv_path="fitur_glcm_hasil.csv")
    root.mainloop()