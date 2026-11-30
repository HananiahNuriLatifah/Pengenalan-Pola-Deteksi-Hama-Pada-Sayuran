"""
Script Prediksi Citra Hama Sayuran
Cara penggunaan:
    python predict.py "path/ke/foto_hama.jpg"
Jika dijalankan tanpa argumen, script akan otomatis menguji salah satu gambar dari dataset uji (test set).
"""

import os
import sys
import glob
import random
import cv2
import joblib
import numpy as np

# Impor modul ekstraksi fitur & helper path
from src.dataset_loader import resolve_test_images_dir
from src.feature_extractor import extract_all_features

def predict(image_path: str, model_path: str = None):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if model_path is None:
        model_path = os.path.join(base_dir, "models", "model_hama.joblib")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model belum dilatih atau file {model_path} tidak ditemukan.")
        return

    # Muat model dan scaler
    pkg = joblib.load(model_path)
    scaler = pkg["scaler"]
    model = pkg["model"]
    class_names = pkg["class_names"]
    class_names_id = pkg.get("class_names_id", {})

    # Baca citra
    if not os.path.exists(image_path):
        print(f"[ERROR] File citra tidak ditemukan: {image_path}")
        return

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"[ERROR] Gagal membaca citra dari {image_path}")
        return

    # Ekstraksi 2.051 dimensi fitur hybrid (Warna, Tekstur GLCM/Gabor/LBP, Bentuk Hu/HOG, Deep EfficientNet-B0)
    features = extract_all_features(img_bgr)
    features_scaled = scaler.transform(features.reshape(1, -1))

    # Prediksi kelas dan probabilitas
    pred_idx = model.predict(features_scaled)[0]
    pred_class_en = class_names[pred_idx]
    pred_class_id = class_names_id.get(pred_class_en, pred_class_en)

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features_scaled)[0]

    print("=" * 65)
    print("HASIL DETEKSI & PENGENALAN POLA HAMA SAYURAN")
    print("=" * 65)
    print(f"File Citra         : {os.path.basename(image_path)}")
    print(f"Prediksi Hama      : {pred_class_id.upper()} ({pred_class_en})")
    if proba is not None:
        confidence = proba[pred_idx] * 100
        print(f"Tingkat Keyakinan  : {confidence:.2f}%\n")
        
        # Tampilkan Top-3 Prediksi
        top3_indices = np.argsort(proba)[::-1][:3]
        print("Peringkat 3 Tebakan Teratas (Top-3):")
        for rank, idx in enumerate(top3_indices, start=1):
            c_en = class_names[idx]
            c_id = class_names_id.get(c_en, c_en)
            p_val = proba[idx] * 100
            bar = "#" * int(p_val // 5)
            print(f"  {rank}. {c_id:25} ({c_en:12}) : {p_val:5.1f}%  {bar}")
    print("=" * 65)

    return pred_class_en, pred_class_id

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Jika tidak ada argumen, pilih acak 1 citra dari dataset test
        test_dir = resolve_test_images_dir(base_dir)
        if os.path.exists(test_dir):
            images = glob.glob(os.path.join(test_dir, "*.*"))
            if images:
                img_path = random.choice(images)
                print(f"[INFO] Tidak ada path gambar yang diberikan. Mengambil acak dari test set:\n-> {img_path}\n")
            else:
                print("[ERROR] Folder test images kosong.")
                sys.exit(1)
        else:
            print("[ERROR] Folder dataset test tidak ditemukan.")
            sys.exit(1)

    predict(img_path)
