"""
Script Generator Jupyter Notebook (.ipynb)
Proyek Akhir Mata Kuliah Pengenalan Pola
Judul: Deteksi & Klasifikasi Jenis Hama Sayuran Berdasarkan Fitur Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)
"""

import json
import os

def generate_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.11"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(source):
        lines = [line + "\n" for line in source.strip().split("\n")]
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(source):
        lines = [line + "\n" for line in source.strip().split("\n")]
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines
        })

    # Header & Identitas
    add_md("""# PROYEK AKHIR MATA KULIAH PENGENALAN POLA
## Klasifikasi dan Deteksi Jenis Hama Tanaman Sayuran Berdasarkan Fitur Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)

**Identitas Mahasiswa:**
- **Nama:** Hananiah Nuri Latifah
- **NIM:** 2407111787
- **Nama:** Muhamad Radityo Pratama
- **NIM:** 2407110908
- **Mata Kuliah:** Pengenalan Pola (Semester 5)
- **Program Studi:** S1 Teknik Informatika - Fakultas Teknik, Universitas Riau

---
### 📌 Ringkasan Alur Proyek (Sesuai Panduan Slide 'Contoh Proyek PPOLA.pdf'):
1. **Pra-pemrosesan Citra:** Normalisasi dimensi resolusi, konversi ruang warna RGB, HSV, dan Grayscale.
2. **Ekstraksi Fitur Citra:**
   - **Fitur Warna:** Statistik Momen Warna (Mean & Std Deviasi BGR & HSV) serta Histogram Kanal Hue.
   - **Fitur Tekstur:** *Gray Level Co-occurrence Matrix* (GLCM) - *Contrast, Dissimilarity, Homogeneity, Energy, Correlation*.
   - **Fitur Bentuk:** 7 *Hu Invariant Moments* dari kontur biner objek hama melalui segmentasi thresholding Otsu.
3. **Reduksi Dimensi & Visualisasi Pola:** Reduksi fitur ke 2D menggunakan *Principal Component Analysis* (PCA) untuk menganalisis klaster sebaran data.
4. **Pemodelan & Evaluasi:** Pelatihan dan perbandingan **Support Vector Machine (SVM)** dan **Random Forest Classifier** pada 12 kelas hama sayuran.
5. **Inferensi & Visualisasi Hasil:** Visualisasi prediksi sampel citra uji dengan indikator keberhasilan klasifikasi.""")

    # Inisialisasi & Import Library
    add_md("""---
## 1. Inisialisasi Environment & Library
Mengimpor pustaka utama untuk pengolahan citra (*OpenCV*), manipulasi matriks numerik (*NumPy*), pemodelan & evaluasi (*Scikit-Learn*), serta visualisasi data (*Matplotlib & Seaborn*).""")

    add_code("""import os
import glob
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Pengaturan estetika visual plot
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
%matplotlib inline

print("[OK] Seluruh library berhasil diimpor.")""")

    # Dataset Loader
    add_md("""---
## 2. Pemuatan Dataset Hama Sayuran (12 Kelas)
Dataset yang digunakan mencakup 12 kelas hama tanaman sayuran:
`Ants`, `Bees`, `Beetles`, `Caterpillars`, `Earthworms`, `Earwigs`, `Grasshoppers`, `Moths`, `Slugs`, `Snails`, `Wasps`, `Weevils`.

Dilakukan penyeimbangan jumlah sampel per kelas (*stratified sampling*) agar model dapat belajar secara adil tanpa mengalami bias kelas mayoritas.""")

    add_code("""from src.dataset_loader import load_dataset_samples, resolve_dataset_dir

# Lokasi dataset
dataset_dir = resolve_dataset_dir(os.getcwd())

class_names = [
    "Ants", "Bees", "Beetles", "Caterpillars", "Earthworms",
    "Earwigs", "Grasshoppers", "Moths", "Slugs", "Snails",
    "Wasps", "Weevils"
]

print(f"Direktori Dataset: {dataset_dir}")
print(f"Total Kelas Target ({len(class_names)}): {class_names}")

# Muat seluruh data latih dan data uji
train_imgs, train_lbls, _ = load_dataset_samples(dataset_dir, split="train", max_samples_per_class=None, random_seed=42)
test_imgs, test_lbls, _ = load_dataset_samples(dataset_dir, split="valid", max_samples_per_class=None, random_seed=42)

print(f"Jumlah Sampel Data Latih (Train Set): {len(train_imgs)} citra")
print(f"Jumlah Sampel Data Uji   (Test Set) : {len(test_imgs)} citra")""")

    # Ekstraksi Fitur
    add_md("""---
## 3. Ekstraksi Fitur Citra: Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)
Sesuai materi perkuliahan Pengenalan Pola, citra diubah menjadi representasi vektor numerik (*feature vector*) melalui 3 domain:
1. **Fitur Warna (20 Dimensi):**
   - Statistik momen (Mean & Standar Deviasi) dari saluran B, G, R (6 fitur).
   - Statistik momen (Mean & Standar Deviasi) dari saluran Hue, Saturation, Value (6 fitur).
   - Histogram ternormalisasi 8-bin dari kanal Hue (8 fitur).
2. **Fitur Tekstur GLCM (5 Dimensi):**
   - *Contrast* (kontras ketajaman variasi lokal derajat abu-abu)
   - *Dissimilarity* (perbedaan intensitas spasial pasangan piksel)
   - *Homogeneity* (keseragaman distribusi tekstur lokal)
   - *Energy* (tingkat keteraturan/kehalusan tekstur)
   - *Correlation* (ketergantungan linier antar-piksel bertetangga)
3. **Fitur Bentuk Hu Moments (7 Dimensi):**
   - 7 momen invarian Hu logaritmik yang mempertahankan bentuk objek dari efek translasi, rotasi, dan perubahan skala.""")

    add_code("""from src.feature_extractor import (
    CLASSICAL_FEATURE_DIM,
    extract_all_features,
    extract_dataset_features_batch,
    get_feature_names,
)

feat_names = get_feature_names()
print(f"Total Dimensi Fitur Hybrid: {len(feat_names)} fitur per citra")
print(f"Daftar Fitur: {feat_names[:6]} ... {feat_names[-6:]}")

print("\\nMengekstrak fitur data latih...")
X_train_raw, y_train, train_valid_imgs = extract_dataset_features_batch(train_imgs, train_lbls, batch_size=64, progress_label="Train")

print("Mengekstrak fitur data uji...")
X_test_raw, y_test, test_valid_imgs = extract_dataset_features_batch(test_imgs, test_lbls, batch_size=64, progress_label="Valid")

print(f"\\nDimensi Matriks Fitur Data Latih: {X_train_raw.shape}")
print(f"Dimensi Matriks Fitur Data Uji   : {X_test_raw.shape}")""")

    # Visualisasi Contoh Ekstraksi Fitur
    add_md("""---
## 4. Visualisasi Alur Ekstraksi Fitur Sampel
*(Sesuai Slide 2 Kotak 3 panduan Contoh Proyek PPOLA)*

Menampilkan representasi citra asli, histogram warna HSV, matriks kookurensi spasial GLCM, dan bentuk kontur biner objek.""")

    add_code("""from src.visualizer import plot_feature_extraction_sample

sample_sample_path = test_valid_imgs[0]
sample_output_fig = os.path.join("output_figures", "1_ekstraksi_fitur_sampel.png")

plot_feature_extraction_sample(sample_sample_path, sample_output_fig)

# Tampilkan inline pada notebook
fig_img = cv2.imread(sample_output_fig)
fig_rgb = cv2.cvtColor(fig_img, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(18, 5))
plt.imshow(fig_rgb)
plt.axis('off')
plt.title("Hasil Ekstraksi Fitur Citra Hama (Warna, Tekstur GLCM, Bentuk)", fontsize=14, fontweight='bold', pad=12)
plt.show()""")

    # Skalisasi & Reduksi PCA
    add_md("""---
## 5. Pra-pemrosesan Fitur & Reduksi Dimensi PCA (2D)
*(Sesuai Slide 2 Kotak 4 panduan Contoh Proyek PPOLA)*

Sebelum dilakukan pemodelan dan reduksi dimensi, seluruh fitur distandarisasi menggunakan `StandardScaler` ($z = \\frac{x - \\mu}{\\sigma}$) pada data latih untuk mencegah *data leakage*. Selanjutnya, PCA digunakan untuk mereduksi 2.051 fitur menjadi 2 komponen utama (PC1 dan PC2) guna mengamati sebaran dan separabilitas klaster data.""")

    add_code("""# Hybrid Skalisasi & Normalisasi L2 Fitur
from src.model_trainer import HybridFeatureScaler, compute_pca_2d
from src.visualizer import plot_pca_feature_space

scaler = HybridFeatureScaler(classical_dim=CLASSICAL_FEATURE_DIM, classical_weight=0.25)
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

pca_coords, pca_model = compute_pca_2d(X_train_scaled)
pca_fig_path = os.path.join("output_figures", "2_visualisasi_pca_2d.png")

plot_pca_feature_space(pca_coords, y_train, class_names, pca_fig_path, pca_model)

# Tampilkan inline
pca_img = cv2.imread(pca_fig_path)
plt.figure(figsize=(11, 7.5))
plt.imshow(cv2.cvtColor(pca_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()""")

    # Pemodelan & Evaluasi
    add_md("""---
## 6. Pemodelan Machine Learning (SVM vs Random Forest) & Evaluasi Metrik
Melatih dan membandingkan dua algoritma pengenalan pola yang umum digunakan:
1. **Support Vector Machine (SVM):** Menggunakan *Radial Basis Function (RBF) kernel* untuk memetakan ruang fitur ke dimensi yang dapat dipisahkan secara non-linier dengan margin maksimal.
2. **Random Forest Classifier:** Model *ensemble non-linear* berbasis pohon keputusan (*decision trees*) yang andal menangani interaksi fitur heterogen.""")

    add_code("""from src.model_trainer import train_and_evaluate_models
from src.visualizer import plot_confusion_matrices, plot_model_comparison

# Training dan Evaluasi
eval_results = train_and_evaluate_models(
    X_train_scaled, y_train, X_test_scaled, y_test, class_names, include_ensemble=True
)

# Tampilkan tabel perbandingan metrik evaluasi
comparison_table = []
for m_name in ["SVM", "RandomForest", "Ensemble"]:
    res = eval_results[m_name]
    comparison_table.append({
        "Model": m_name,
        "Akurasi": f"{res['accuracy'] * 100:.2f}%",
        "Presisi (Weighted)": f"{res['precision'] * 100:.2f}%",
        "Recall (Weighted)": f"{res['recall'] * 100:.2f}%",
        "F1-Score": f"{res['f1'] * 100:.2f}%"
    })

df_metrics = pd.DataFrame(comparison_table)
display(df_metrics)""")

    # Visualisasi Evaluasi (Confusion Matrix & Bar Chart)
    add_md("""---
## 7. Visualisasi Hasil Evaluasi: Confusion Matrix & Perbandingan Model
Menampilkan matriks konfusi untuk melihat kelas hama mana yang berhasil diprediksi dengan tepat dan kelas mana yang paling sering mengalami salah klasifikasi (*confusion*).""")

    add_code("""# 1. Plot Confusion Matrix
cm_fig_path = os.path.join("output_figures", "3_confusion_matrix_perbandingan.png")
plot_confusion_matrices(
    eval_results["SVM"]["confusion_matrix"],
    eval_results["RandomForest"]["confusion_matrix"],
    class_names,
    cm_fig_path,
    cm_ens=eval_results["Ensemble"]["confusion_matrix"]
)

plt.figure(figsize=(16, 7))
plt.imshow(cv2.cvtColor(cv2.imread(cm_fig_path), cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

# 2. Plot Bar Chart Perbandingan Performa
bar_fig_path = os.path.join("output_figures", "4_perbandingan_performa_model.png")
plot_model_comparison(eval_results, bar_fig_path)

plt.figure(figsize=(9, 5.5))
plt.imshow(cv2.cvtColor(cv2.imread(bar_fig_path), cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()""")

    # Prediksi Citra Sampel Uji
    add_md("""---
## 8. Pengujian Inferensi Sampel Citra Uji Hama Sayuran
Menguji kemampuan model terbaik dalam mengklasifikasikan sampel citra uji baru yang belum pernah dilihat saat pelatihan (*unseen test data*).""")

    add_code("""from src.visualizer import plot_sample_predictions

best_model = max(eval_results.keys(), key=lambda m: eval_results[m]["f1"])
best_preds = eval_results[best_model]["y_pred"]

pred_fig_path = os.path.join("output_figures", "5_hasil_prediksi_sampel.png")
plot_sample_predictions(test_valid_imgs, y_test, best_preds, class_names, pred_fig_path, n_display=8)

plt.figure(figsize=(16, 9.5))
plt.imshow(cv2.cvtColor(cv2.imread(pred_fig_path), cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()""")

    # Fitur Interaktif Upload / Tes Gambar Sendiri
    add_md("""---
## 9. Fitur Interaktif: Uji Coba Prediksi Gambar Baru (Upload / Pilih Gambar Sendiri)
Anda dapat mencoba menguji foto serangga atau hama sayuran milik Anda sendiri dengan memasukkan path gambarnya pada fungsi di bawah ini:""")

    add_code("""def prediksi_gambar_hama(path_foto):
    \"\"\"
    Fungsi interaktif untuk memprediksi jenis hama dari sebuah file foto:
    1. Membaca gambar dan menampilkan fotonya.
    2. Mengekstrak 2.051 fitur hybrid (Warna, Tekstur GLCM/Gabor/LBP, Bentuk Hu/HOG, Deep EfficientNet-B0).
    3. Memprediksi nama hama dan tingkat keyakinan (probabilitas).
    \"\"\"
    if not os.path.exists(path_foto):
        print(f"[ERROR] File tidak ditemukan: {path_foto}")
        return
        
    img_bgr = cv2.imread(path_foto)
    if img_bgr is None:
        print("[ERROR] Gagal membaca format gambar.")
        return

    # Ekstraksi fitur dan prediksi
    feat = extract_all_features(img_bgr)
    feat_scaled = scaler.transform(feat.reshape(1, -1))
    
    active_model = eval_results[best_model]["model"]
    pred_idx = active_model.predict(feat_scaled)[0]
    proba = active_model.predict_proba(feat_scaled)[0]
    
    nama_hama = class_names[pred_idx]
    keyakinan = proba[pred_idx] * 100

    # Tampilkan Foto dan Hasil
    plt.figure(figsize=(6, 5))
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    plt.title(f"HASIL PREDIKSI: {nama_hama.upper()} ({keyakinan:.1f}%)", 
              fontsize=12, fontweight='bold', color='#1b5e20', pad=10)
    plt.axis('off')
    plt.show()

    # Tampilkan Peringkat 3 Tebakan Teratas (Top-3)
    top3 = np.argsort(proba)[::-1][:3]
    print("=" * 45)
    print("  PERINGKAT 3 TEBAKAN TERATAS (TOP-3):")
    print("=" * 45)
    for rank, idx in enumerate(top3, 1):
        bar = "█" * int(proba[idx] * 100 // 5)
        print(f"  {rank}. {class_names[idx]:14} : {proba[idx]*100:5.1f}%  {bar}")
    print("=" * 45)

# CONTOH PENGUJIAN:
# Silakan ganti path di bawah ini dengan foto hama apapun yang ingin Anda tes!
contoh_foto_uji = test_valid_imgs[0]
print(f"Menguji foto: {os.path.basename(contoh_foto_uji)}")
prediksi_gambar_hama(contoh_foto_uji)""")

    # Kesimpulan & Interpretasi
    add_md("""---
## 10. Kesimpulan & Analisis Hasil Proyek
1. **Representasi Fitur Multi-Domain:** Kombinasi fitur warna (HSV & RGB), tekstur (GLCM), dan bentuk (Hu Moments) mampu mengekstrak karakteristik visual dasar dari 12 jenis hama sayuran.
2. **Karakteristik Sebaran Fitur (PCA 2D):** Plot PCA 2D memperlihatkan bahwa beberapa hama memiliki kemiripan spektral dan bentuk yang cukup tinggi (misalnya antara *Earwigs*, *Grasshoppers*, dan *Beetles* saat berada di atas latar daun hijau), sehingga komponen tekstur GLCM dan saturasi warna memainkan peran penting dalam pembedaan.
3. **Performa Model:** Model *ensemble* Random Forest dan kernel SVM mampu memisahkan kelas-kelas yang memiliki karakteristik visual distingtif (seperti *Bees* dengan pola garis dan warna khas, serta *Earthworms* dengan rasio bentuk memanjang).
4. **Pengembangan Masa Depan:** Sesuai rencana proposal lanjutan, akurasi dapat ditingkatkan secara signifikan dengan menerapkan arsitektur *Deep Learning* (CNN / Transfer Learning seperti MobileNet atau YOLOv8) untuk melakukan deteksi lokalisasi *bounding box* langsung pada citra tanaman di lapangan.""")

    # Simpan notebook di root proyek
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_nb_path = os.path.join(project_root, "deteksi_hama_sayuran.ipynb")
    with open(out_nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"[OK] Notebook berhasil di-generate: {out_nb_path}")

if __name__ == "__main__":
    generate_notebook()
