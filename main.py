"""
Program Utama Proyek Akhir Mata Kuliah Pengenalan Pola
Judul: Klasifikasi & Deteksi Jenis Hama Sayuran Berdasarkan Fitur Hybrid
       (Warna, Tekstur GLCM+Gabor+LBP, Bentuk Hu Moments+HOG, dan Deep Embeddings EfficientNet-B0)
Mahasiswa: Hananiah Nuri Latifah (2407111787) dan Muhamad Radityo Pratama (2407110908)
"""

import os
import time
import joblib
import numpy as np
import pandas as pd

# Impor modul lokal proyek dari folder src/
from src.dataset_loader import (
    CLASS_NAMES_ID,
    load_dataset_samples,
    load_additional_dataset_samples,
    get_class_names,
    resolve_dataset_dir,
)
from src.feature_extractor import (
    CLASSICAL_FEATURE_DIM,
    extract_dataset_features_batch,
    get_feature_names,
)
from src.model_trainer import (
    HybridFeatureScaler,
    compute_pca_2d,
    train_and_evaluate_models,
)
from src.visualizer import (
    plot_feature_extraction_sample,
    plot_pca_feature_space,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_sample_predictions,
)


def main():
    start_time = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = resolve_dataset_dir(base_dir)
    extra_dir = os.path.join(base_dir, "dataset_tambahan")
    cache_dir = os.path.join(base_dir, "cache")
    model_dir = os.path.join(base_dir, "models")
    output_fig_dir = os.path.join(base_dir, "output_figures")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_fig_dir, exist_ok=True)

    print("=" * 80)
    print("PROYEK AKHIR PENGENALAN POLA: DETEKSI & KLASIFIKASI HAMA TANAMAN SAYURAN")
    print("=" * 80)
    print(f"Direktori Proyek      : {base_dir}")
    print(f"Direktori Dataset     : {dataset_dir}")
    print(f"Direktori Gambar Out  : {output_fig_dir}\n")

    # 1. Pemuatan Dataset Penuh + Dataset Tambahan (jika ada)
    # Gunakan env var EVAL_SPLIT untuk memilih split evaluasi (default: valid).
    # Contoh: EVAL_SPLIT=test py -3.11 main.py
    eval_split = os.environ.get("EVAL_SPLIT", "valid")
    print("[TAHAP 1] Memuat Seluruh Sampel Dataset Citra Hama...")
    class_names = get_class_names(dataset_dir)
    print(f"Total Kelas ({len(class_names)}): {', '.join(class_names)}")
    print(f"Split Evaluasi        : {eval_split}")

    train_imgs, train_lbls, _ = load_dataset_samples(
        dataset_dir, split="train", max_samples_per_class=None, random_seed=42, cache_dir=cache_dir
    )
    test_imgs, test_lbls, _ = load_dataset_samples(
        dataset_dir, split=eval_split, max_samples_per_class=None, random_seed=42, cache_dir=cache_dir
    )

    extra_imgs, extra_lbls, extra_summary = load_additional_dataset_samples(
        extra_dir, class_names, max_samples_per_class=500, random_seed=42
    )
    if extra_imgs:
        print(f"-> Dataset Tambahan ({extra_dir}): {len(extra_imgs)} citra -> {extra_summary}")
        train_imgs.extend(extra_imgs)
        train_lbls.extend(extra_lbls)
    else:
        print(f"-> Dataset Tambahan: Belum ditemukan gambar di '{extra_dir}' (menggunakan dataset utama penuh).")

    print(f"-> Sampel Citra Latih (Train) : {len(train_imgs)} citra")
    print(f"-> Sampel Citra Uji (Valid)   : {len(test_imgs)} citra\n")

    # 2. Ekstraksi Fitur Citra Hybrid (Klasik 771 + EfficientNet-B0 1280 = 2051)
    feat_names = get_feature_names()
    print(f"[TAHAP 2] Mengekstrak {len(feat_names)} Fitur Hybrid (Warna, Tekstur, Bentuk + EfficientNet-B0)...")
    t_ext = time.time()
    X_train_raw, y_train, _ = extract_dataset_features_batch(
        train_imgs, train_lbls, batch_size=64, progress_label="Train"
    )
    X_test_raw, y_test, test_imgs = extract_dataset_features_batch(
        test_imgs, test_lbls, batch_size=64, progress_label="Valid"
    )

    print(f"Matriks Fitur Data Latih : {X_train_raw.shape}")
    print(f"Matriks Fitur Data Uji   : {X_test_raw.shape}")
    print(f"Waktu Ekstraksi          : {time.time() - t_ext:.2f} detik\n")

    # 3. Pra-pemrosesan & Hybrid Feature Scaling
    print("[TAHAP 3] Hybrid Skalisasi & Normalisasi L2 Fitur...")
    scaler = HybridFeatureScaler(classical_dim=CLASSICAL_FEATURE_DIM, classical_weight=0.25)
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # 4. Reduksi Dimensi & Visualisasi PCA (2D)
    print("[TAHAP 4] Reduksi Dimensi Fitur dengan PCA (2D)...")
    pca_coords_train, pca_model = compute_pca_2d(X_train_scaled)
    var_exp = pca_model.explained_variance_ratio_ * 100
    print(f"Variansi Terjelaskan: PC1 = {var_exp[0]:.2f}%, PC2 = {var_exp[1]:.2f}%")

    # 5. Pemodelan & Evaluasi
    print("\n[TAHAP 5] Melatih & Mengevaluasi Model (SVM vs Random Forest vs Ensemble)...")
    eval_results = train_and_evaluate_models(
        X_train_scaled, y_train, X_test_scaled, y_test, class_names, include_ensemble=True
    )

    print("\n" + "=" * 70)
    print("RINGKASAN HASIL EVALUASI PADA DATA UJI (VALIDATION SET):")
    print("=" * 70)
    summary_data = []
    for m_name in ["SVM", "RandomForest", "Ensemble"]:
        res = eval_results[m_name]
        summary_data.append({
            "Model": m_name,
            "Accuracy": f"{res['accuracy'] * 100:.2f}%",
            "Precision": f"{res['precision'] * 100:.2f}%",
            "Recall": f"{res['recall'] * 100:.2f}%",
            "F1-Score": f"{res['f1'] * 100:.2f}%",
        })
    df_summary = pd.DataFrame(summary_data)
    print(df_summary.to_string(index=False))
    print("=" * 70 + "\n")

    # 6. Pembuatan & Penyimpanan Grafik Visualisasi
    print("[TAHAP 6] Membuat Visualisasi Grafik...")

    fig1_path = os.path.join(output_fig_dir, "1_ekstraksi_fitur_sampel.png")
    plot_feature_extraction_sample(test_imgs[0], fig1_path)
    print(f"-> [OK] Disimpan: {fig1_path}")

    fig2_path = os.path.join(output_fig_dir, "2_visualisasi_pca_2d.png")
    plot_pca_feature_space(pca_coords_train, y_train, class_names, fig2_path, pca_model)
    print(f"-> [OK] Disimpan: {fig2_path}")

    fig3_path = os.path.join(output_fig_dir, "3_confusion_matrix_perbandingan.png")
    plot_confusion_matrices(
        eval_results["SVM"]["confusion_matrix"],
        eval_results["RandomForest"]["confusion_matrix"],
        class_names,
        fig3_path,
        cm_ens=eval_results["Ensemble"]["confusion_matrix"],
    )
    print(f"-> [OK] Disimpan: {fig3_path}")

    fig4_path = os.path.join(output_fig_dir, "4_perbandingan_performa_model.png")
    plot_model_comparison(eval_results, fig4_path)
    print(f"-> [OK] Disimpan: {fig4_path}")

    fig5_path = os.path.join(output_fig_dir, "5_hasil_prediksi_sampel.png")
    best_model_name = max(eval_results.keys(), key=lambda m: eval_results[m]["f1"])
    best_preds = eval_results[best_model_name]["y_pred"]
    plot_sample_predictions(test_imgs, y_test, best_preds, class_names, fig5_path, n_display=8)
    print(f"-> [OK] Disimpan: {fig5_path}")

    # Simpan paket model terbaik ke models/model_hama.joblib secara atomik + terkompresi
    model_path = os.path.join(model_dir, "model_hama.joblib")
    tmp_model_path = os.path.join(model_dir, "model_hama.joblib.tmp")
    joblib.dump(
        {
            "scaler": scaler,
            "model": eval_results[best_model_name]["model"],
            "model_name": best_model_name,
            "class_names": class_names,
            "class_names_id": CLASS_NAMES_ID,
        },
        tmp_model_path,
        compress=3,
    )
    os.replace(tmp_model_path, model_path)
    print(f"-> [OK] Model terbaik ({best_model_name}) disimpan: {model_path} ({os.path.getsize(model_path)/1024/1024:.2f} MB)")

    elapsed = time.time() - start_time
    print(f"\n[SELESAI] Seluruh pipeline berhasil dieksekusi dalam {elapsed:.2f} detik.")
    print("=" * 80)


if __name__ == "__main__":
    main()
