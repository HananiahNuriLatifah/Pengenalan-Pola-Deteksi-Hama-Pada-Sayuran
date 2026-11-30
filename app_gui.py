"""
Aplikasi Antarmuka Grafis (Desktop GUI)
Sistem Pengenalan Pola & Deteksi Hama Sayuran
Mahasiswa: Hananiah Nuri Latifah (2407111787) dan Muhamad Radityo Pratama (2407110908)
"""

import os
import sys
import glob
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

# Impor ekstraksi fitur & helper path
from src.dataset_loader import resolve_test_images_dir
from src.feature_extractor import (
    extract_all_features,
    extract_color_features,
    extract_texture_glcm,
    extract_shape_hu_moments
)

class HamaDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Pengenal Hama Sayuran - Mata Kuliah Pengenalan Pola")
        self.root.geometry("920x640")
        self.root.configure(bg="#F0F4F8")
        self.root.minsize(860, 580)

        # Muat Model
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(self.base_dir, "models", "model_hama.joblib")
        self.dataset_test_dir = resolve_test_images_dir(self.base_dir)

        if not os.path.exists(self.model_path):
            messagebox.showerror("Error", f"File model tidak ditemukan di {self.model_path}")
            sys.exit(1)

        self.pkg = joblib.load(self.model_path)
        self.scaler = self.pkg["scaler"]
        self.model = self.pkg["model"]
        self.class_names = self.pkg["class_names"]
        self.class_names_id = self.pkg.get("class_names_id", {})

        self.create_widgets()

    def create_widgets(self):
        # Header Banner
        header_frame = tk.Frame(self.root, bg="#1A365D", pady=12)
        header_frame.pack(fill=tk.X)

        title_lbl = tk.Label(
            header_frame,
            text="🌿 SISTEM PENGENALAN POLA HAMA TANAMAN SAYURAN",
            font=("Arial", 15, "bold"),
            fg="#FFFFFF",
            bg="#1A365D"
        )
        title_lbl.pack()

        sub_lbl = tk.Label(
            header_frame,
            text="Ekstraksi Fitur Warna (HSV/RGB), Tekstur (GLCM), dan Bentuk (Hu Moments) | Hananiah Nuri Latifah (2407111787) dan Muhamad Radityo Pratama (2407110908)",
            font=("Arial", 9),
            fg="#CBD5E0",
            bg="#1A365D"
        )
        sub_lbl.pack()

        # Tombol Aksi
        btn_frame = tk.Frame(self.root, bg="#F0F4F8", pady=10)
        btn_frame.pack(fill=tk.X)

        btn_upload = tk.Button(
            btn_frame,
            text="📁 Pilih / Upload Foto Hama (.jpg, .png)",
            font=("Arial", 11, "bold"),
            bg="#2B6CB0",
            fg="white",
            padx=14,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.browse_image
        )
        btn_upload.pack(side=tk.LEFT, padx=25)

        btn_random = tk.Button(
            btn_frame,
            text="🎲 Uji Sampel Acak dari Dataset",
            font=("Arial", 11),
            bg="#2F855A",
            fg="white",
            padx=14,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
            command=self.load_random_sample
        )
        btn_random.pack(side=tk.LEFT, padx=5)

        # Kontainer Utama (Kiri: Preview Citra, Kanan: Hasil & Fitur)
        content_frame = tk.Frame(self.root, bg="#F0F4F8", padx=20, pady=5)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # --- Panel Kiri (Citra) ---
        left_panel = tk.LabelFrame(content_frame, text=" Preview Foto Hama ", font=("Arial", 11, "bold"), bg="white", padx=10, pady=10)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.lbl_image = tk.Label(left_panel, text="Belum ada foto yang dipilih.\n\nKlik tombol di atas untuk upload foto.", font=("Arial", 10), bg="#EDF2F7", fg="#718096", width=40, height=18)
        self.lbl_image.pack(fill=tk.BOTH, expand=True)

        self.lbl_filename = tk.Label(left_panel, text="", font=("Arial", 9, "italic"), bg="white", fg="#4A5568")
        self.lbl_filename.pack(pady=(6, 0))

        # --- Panel Kanan (Hasil Prediksi & Analisis Fitur) ---
        right_panel = tk.Frame(content_frame, bg="#F0F4F8")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Box Hasil Prediksi
        pred_box = tk.LabelFrame(right_panel, text=" Hasil Rekognisi Pola ", font=("Arial", 11, "bold"), bg="white", padx=12, pady=10)
        pred_box.pack(fill=tk.X, pady=(0, 10))

        self.lbl_result_id = tk.Label(pred_box, text="-", font=("Arial", 16, "bold"), fg="#1A365D", bg="white")
        self.lbl_result_id.pack(anchor=tk.W)

        self.lbl_result_en = tk.Label(pred_box, text="Silakan pilih foto untuk memulai pengenalan", font=("Arial", 10), fg="#718096", bg="white")
        self.lbl_result_en.pack(anchor=tk.W)

        self.lbl_confidence = tk.Label(pred_box, text="Keyakinan: -", font=("Arial", 10, "bold"), fg="#2F855A", bg="white")
        self.lbl_confidence.pack(anchor=tk.W, pady=(4, 0))

        # Box Top-3
        top3_box = tk.LabelFrame(right_panel, text=" Top-3 Kemungkinan Jenis Hama ", font=("Arial", 10, "bold"), bg="white", padx=12, pady=8)
        top3_box.pack(fill=tk.X, pady=(0, 10))

        self.lbl_top3 = tk.Label(top3_box, text="1. -\n2. -\n3. -", font=("Courier New", 9), justify=tk.LEFT, bg="white", fg="#2D3748")
        self.lbl_top3.pack(anchor=tk.W)

        # Box Analisis Ekstraksi Fitur
        feat_box = tk.LabelFrame(right_panel, text=" Nilai Ciri Matematis yang Diekstrak ", font=("Arial", 10, "bold"), bg="white", padx=12, pady=8)
        feat_box.pack(fill=tk.BOTH, expand=True)

        self.lbl_features = tk.Label(
            feat_box,
            text=(
                "• Warna: Rata-rata Hue/Sat/Val\n"
                "• Tekstur GLCM: Contrast, Homogeneity, Energy\n"
                "• Bentuk: Hu Invariant Moments (h1, h2)"
            ),
            font=("Arial", 9),
            justify=tk.LEFT,
            bg="white",
            fg="#4A5568"
        )
        self.lbl_features.pack(anchor=tk.W, fill=tk.BOTH, expand=True)

    def browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Pilih Citra Hama",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.process_image(file_path)

    def load_random_sample(self):
        if os.path.exists(self.dataset_test_dir):
            images = glob.glob(os.path.join(self.dataset_test_dir, "*.*"))
            if images:
                rand_p = random.choice(images)
                self.process_image(rand_p)
                return
        messagebox.showwarning("Peringatan", "Folder dataset/test/images tidak ditemukan.")

    def process_image(self, img_path):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            messagebox.showerror("Error", f"Gagal membaca gambar dari:\n{img_path}")
            return

        # 1. Tampilkan citra pada label
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(img_rgb)
        im_pil.thumbnail((360, 320))
        self.photo = ImageTk.PhotoImage(im_pil)
        self.lbl_image.configure(image=self.photo, text="")
        self.lbl_filename.configure(text=f"File: {os.path.basename(img_path)}")

        # 2. Ekstraksi Fitur
        vec = extract_all_features(img_bgr)
        vec_scaled = self.scaler.transform(vec.reshape(1, -1))

        # Ekstraksi komponen individual untuk ditampilkan
        f_color = extract_color_features(img_bgr) # 20
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        f_glcm = extract_texture_glcm(gray) # 5: contrast, dissim, homog, energy, corr
        f_hu = extract_shape_hu_moments(gray) # 7: h1..h7

        # 3. Prediksi Model
        pred_idx = self.model.predict(vec_scaled)[0]
        c_en = self.class_names[pred_idx]
        c_id = self.class_names_id.get(c_en, c_en)

        self.lbl_result_id.configure(text=f"{c_id.upper()}")
        self.lbl_result_en.configure(text=f"Nama Ilmiah / Kelas: {c_en}")

        proba = self.model.predict_proba(vec_scaled)[0]
        conf = proba[pred_idx] * 100
        self.lbl_confidence.configure(text=f"Tingkat Keyakinan: {conf:.1f}%")

        # Top-3
        top3_idx = np.argsort(proba)[::-1][:3]
        top3_txt = ""
        for i, idx in enumerate(top3_idx, 1):
            name_en = self.class_names[idx]
            name_id = self.class_names_id.get(name_en, name_en)
            val = proba[idx] * 100
            top3_txt += f"{i}. {name_id:<22} ({val:4.1f}%)\n"
        self.lbl_top3.configure(text=top3_txt.strip())

        # Detail Fitur
        feat_txt = (
            "1. Fitur Warna (HSV):\n"
            f"   - Rata-rata Hue (Warna Pokok)   : {f_color[6]:.2f}\n"
            f"   - Rata-rata Saturation (Kepekatan): {f_color[8]:.2f}\n"
            f"   - Rata-rata Value (Kecerahan)    : {f_color[10]:.2f}\n\n"
            "2. Fitur Tekstur (GLCM Spasial):\n"
            f"   - Contrast (Ketajaman Variasi)   : {f_glcm[0]:.3f}\n"
            f"   - Dissimilarity (Perbedaan)      : {f_glcm[1]:.3f}\n"
            f"   - Homogeneity (Keseragaman Pola) : {f_glcm[2]:.3f}\n"
            f"   - Energy (Keteraturan Tekstur)   : {f_glcm[3]:.4f}\n"
            f"   - Correlation (Ketergantungan)   : {f_glcm[4]:.3f}\n\n"
            "3. Fitur Bentuk (Hu Invariant Moments):\n"
            + "".join(f"   - Hu Moment {i+1} (Invarian)   : {f_hu[i]:.2f}\n" for i in range(7))
        )
        self.lbl_features.configure(text=feat_txt)

def main():
    root = tk.Tk()
    app = HamaDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
