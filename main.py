"""
Program Utama Proyek Akhir Mata Kuliah Pengenalan Pola
Judul: Klasifikasi & Deteksi Jenis Hama Sayuran Berdasarkan Fitur Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)
Mahasiswa: Hananiah Nuri Latifah (2407111787)
"""

import os
import sys
import time
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Impor modul lokal proyek dari folder src/
from src.dataset_loader import (
    CLASS_NAMES_ID,
    load_dataset_samples,
    get_class_names,
    resolve_dataset_dir,
)
from src.feature_extractor import extract_all_features, get_feature_names
from src.model_trainer import compute_pca_2d, train_and_evaluate_models
from src.visualizer import (
    plot_feature_extraction_sample,
    plot_pca_feature_space,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_sample_predictions
)

def main():
    start_time = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = resolve_dataset_dir(base_dir)
    cache_dir = os.path.join(base_dir, "cache")
    model_dir = os.path.join(base_dir, "models")
    output_fig_dir = os.path.join(base_dir, "output_figures")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_fig_dir, exist_ok=True)

    print("=" * 80)
    print("PROYEK AKHIR PENGENALAN POLA: DETEKSI & KLASIFIKASI HAMA TANAMAN SAYURAN")
    print("=" * 80)
    print(f"Direktori Proyek: {base_dir}")
    print(f"Direktori Dataset: {dataset_dir}")
    print(f"Direktori Gambar Output: {output_fig_dir}\n")

    # 1. Pemuatan Dataset
    print("[TAHAP 1] Memuat Sampel Dataset Citra Hama...")
    class_names = get_class_names(dataset_dir)
    print(f"Total Kelas ({len(class_names)}): {', '.join(class_names)}")

    train_imgs, train_lbls, _ = load_dataset_samples(
        dataset_dir, split="train", max_samples_per_class=35, random_seed=42, cache_dir=cache_dir
    )
    test_imgs, test_lbls, _ = load_dataset_samples(
        dataset_dir, split="valid", max_samples_per_class=12, random_seed=42, cache_dir=cache_dir
    )
    print(f"-> Sampel Data Latih (Train): {len(train_imgs)} citra")
    print(f"-> Sampel Data Uji (Validasi/Test): {len(test_imgs)} citra\n")

    # 2. Ekstraksi Fitur Citra
    print("[TAHAP 2] Mengekstrak Fitur Pola (Warna HSV/RGB, Tekstur GLCM, Bentuk Hu Moments)...")
    feat_names = get_feature_names()
    print(f"Dimensi Vektor Fitur: {len(feat_names)} fitur per citra")

    def extract_dataset_features(img_paths):
        features_list = []
        valid_indices = []
        for idx, p in enumerate(img_paths):
            img = cv2.imread(p)
            if img is not None:
                vec = extract_all_features(img)
                features_list.append(vec)
                valid_indices.append(idx)
        return np.array(features_list), valid_indices

    X_train_raw, valid_train_idx = extract_dataset_features(train_imgs)
    y_train = np.array([train_lbls[i] for i in valid_train_idx])

    X_test_raw, valid_test_idx = extract_dataset_features(test_imgs)
    y_test = np.array([test_lbls[i] for i in valid_test_idx])
    test_imgs = [test_imgs[i] for i in valid_test_idx]

    print(f"Matriks Fitur Data Latih: {X_train_raw.shape}")
    print(f"Matriks Fitur Data Uji   : {X_test_raw.shape}\n")

    # 3. Pra-pemrosesan & Standardisasi Fitur
    print("[TAHAP 3] Skalisasi Fitur (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # 4. Reduksi Dimensi & Visualisasi PCA (2D)
    print("[TAHAP 4] Reduksi Dimensi Fitur dengan PCA (2D)...")
    pca_coords_train, pca_model = compute_pca_2d(X_train_scaled)
    var_exp = pca_model.explained_variance_ratio_ * 100
    print(f"Variansi Terjelaskan: PC1 = {var_exp[0]:.2f}%, PC2 = {var_exp[1]:.2f}%")

    # 5. Pemodelan & Evaluasi
    print("\n[TAHAP 5] Melatih & Mengevaluasi Model (SVM vs Random Forest)...")
    eval_results = train_and_evaluate_models(
        X_train_scaled, y_train, X_test_scaled, y_test, class_names
    )

    # Cetak Hasil Ringkasan
    print("\n" + "=" * 65)
    print("RINGKASAN HASIL EVALUASI PADA DATA UJI (TEST SET):")
    print("=" * 65)
    summary_data = []
    for m_name in ["SVM", "RandomForest"]:
        res = eval_results[m_name]
        summary_data.append({
            "Model": m_name,
            "Accuracy": f"{res['accuracy'] * 100:.2f}%",
            "Precision": f"{res['precision'] * 100:.2f}%",
            "Recall": f"{res['recall'] * 100:.2f}%",
            "F1-Score": f"{res['f1'] * 100:.2f}%"
        })
    df_summary = pd.DataFrame(summary_data)
    print(df_summary.to_string(index=False))
    print("=" * 65 + "\n")

    # 6. Pembuatan & Penyimpanan Grafik Visualisasi
    print("[TAHAP 6] Membuat Visualisasi Grafik...")

    # Grafik 1: Alur Ekstraksi Fitur Citra Sampel
    fig1_path = os.path.join(output_fig_dir, "1_ekstraksi_fitur_sampel.png")
    plot_feature_extraction_sample(test_imgs[0], fig1_path)
    print(f"-> [OK] Disimpan: {fig1_path}")

    # Grafik 2: Ruang Fitur 2D PCA
    fig2_path = os.path.join(output_fig_dir, "2_visualisasi_pca_2d.png")
    plot_pca_feature_space(pca_coords_train, y_train, class_names, fig2_path, pca_model)
    print(f"-> [OK] Disimpan: {fig2_path}")

    # Grafik 3: Confusion Matrix SVM vs RF
    fig3_path = os.path.join(output_fig_dir, "3_confusion_matrix_perbandingan.png")
    plot_confusion_matrices(
        eval_results["SVM"]["confusion_matrix"],
        eval_results["RandomForest"]["confusion_matrix"],
        class_names,
        fig3_path
    )
    print(f"-> [OK] Disimpan: {fig3_path}")

    # Grafik 4: Perbandingan Performa
    fig4_path = os.path.join(output_fig_dir, "4_perbandingan_performa_model.png")
    plot_model_comparison(eval_results, fig4_path)
    print(f"-> [OK] Disimpan: {fig4_path}")

    # Grafik 5: Prediksi Sampel Citra
    fig5_path = os.path.join(output_fig_dir, "5_hasil_prediksi_sampel.png")
    best_model_name = "SVM" if eval_results["SVM"]["f1"] >= eval_results["RandomForest"]["f1"] else "RandomForest"
    best_preds = eval_results[best_model_name]["y_pred"]
    plot_sample_predictions(test_imgs, y_test, best_preds, class_names, fig5_path, n_display=8)
    print(f"-> [OK] Disimpan: {fig5_path}")

    # Simpan paket model terbaik ke models/model_hama.joblib
    model_path = os.path.join(model_dir, "model_hama.joblib")
    joblib.dump(
        {
            "scaler": scaler,
            "model": eval_results[best_model_name]["model"],
            "class_names": class_names,
            "class_names_id": CLASS_NAMES_ID,
        },
        model_path,
    )
    print(f"-> [OK] Model terbaik ({best_model_name}) disimpan: {model_path}")

    elapsed = time.time() - start_time
    print(f"\n[SELESAI] Seluruh pipeline berhasil dieksekusi dalam {elapsed:.2f} detik.")
    print("=" * 80)

if __name__ == "__main__":
    main()
