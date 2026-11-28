"""
Modul Ekstraksi Fitur Citra: Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)
Sesuai Panduan Proyek Mata Kuliah Pengenalan Pola
"""

import cv2
import numpy as np

def extract_color_features(img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak fitur statistik warna dari ruang RGB dan HSV,
    serta histogram kanal Hue (warna dominan).
    """
    # Pastikan citra berukuran seragam
    if img.shape[0] != 128 or img.shape[1] != 128:
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)

    # Ruang warna BGR (asli cv2) dan HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1. Momen statistik kanal B, G, R (Mean & Std) -> 6 fitur
    b_mean, b_std = np.mean(img[:, :, 0]), np.std(img[:, :, 0])
    g_mean, g_std = np.mean(img[:, :, 1]), np.std(img[:, :, 1])
    r_mean, r_std = np.mean(img[:, :, 2]), np.std(img[:, :, 2])

    # 2. Momen statistik kanal H, S, V (Mean & Std) -> 6 fitur
    h_mean, h_std = np.mean(hsv[:, :, 0]), np.std(hsv[:, :, 0])
    s_mean, s_std = np.mean(hsv[:, :, 1]), np.std(hsv[:, :, 1])
    v_mean, v_std = np.mean(hsv[:, :, 2]), np.std(hsv[:, :, 2])

    # 3. Histogram kanal Hue (8 bin, ternormalisasi) -> 8 fitur
    hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180])
    hist_h = cv2.normalize(hist_h, hist_h).flatten()

    feats = [
        b_mean, b_std, g_mean, g_std, r_mean, r_std,
        h_mean, h_std, s_mean, s_std, v_mean, v_std
    ] + hist_h.tolist()

    return np.array(feats, dtype=np.float64)

def extract_texture_glcm(gray_img: np.ndarray, levels: int = 16) -> np.ndarray:
    """
    Mengekstrak 5 fitur tekstur Gray Level Co-occurrence Matrix (GLCM):
    Contrast, Dissimilarity, Homogeneity, Energy, dan Correlation.
    Dioptimasi menggunakan NumPy terkuantisasi (16 tingkat keabuan).
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    
    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)

    # Kuantisasi citra ke 'levels' tingkat keabuan
    step = 256 // levels
    quantized = np.clip(gray_img // step, 0, levels - 1).astype(np.int32)

    # Hitung Co-occurrence matriks horizontal (dx=1, dy=0)
    row1 = quantized[:, :-1].ravel()
    row2 = quantized[:, 1:].ravel()
    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (row1, row2), 1.0)
    
    total = glcm.sum()
    if total > 0:
        glcm /= total
    else:
        glcm.fill(1.0 / (levels * levels))

    # Koordinat matriks i dan j
    i, j = np.indices((levels, levels))
    diff = i - j
    abs_diff = np.abs(diff)

    contrast = np.sum(glcm * (diff ** 2))
    dissimilarity = np.sum(glcm * abs_diff)
    homogeneity = np.sum(glcm / (1.0 + (diff ** 2)))
    energy = np.sum(glcm ** 2)

    mean_i = np.sum(i * glcm)
    mean_j = np.sum(j * glcm)
    std_i = np.sqrt(np.sum(((i - mean_i) ** 2) * glcm) + 1e-10)
    std_j = np.sqrt(np.sum(((j - mean_j) ** 2) * glcm) + 1e-10)
    correlation = np.sum((i - mean_i) * (j - mean_j) * glcm) / (std_i * std_j)

    return np.array([contrast, dissimilarity, homogeneity, energy, correlation], dtype=np.float64)

def extract_shape_hu_moments(gray_img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak 7 Hu Moments invarian bentuk (skala, rotasi, translasi)
    dari kontur objek biner hasil thresholding Otsu.
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)

    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)

    # Segmentasi biner Otsu untuk memisahkan objek hama dari latar
    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    moments = cv2.moments(binary)
    hu_moments = cv2.HuMoments(moments).flatten()

    # Transformasi logaritmik dengan mempertahankan tanda (-sign(h) * log10(|h|))
    log_hu = []
    for h in hu_moments:
        if abs(h) > 1e-15:
            val = -1.0 * np.sign(h) * np.log10(abs(h) + 1e-15)
        else:
            val = 0.0
        log_hu.append(val)

    return np.array(log_hu, dtype=np.float64)

def extract_all_features(img: np.ndarray) -> np.ndarray:
    """
    Menggabungkan seluruh fitur: Warna (20), Tekstur GLCM (5), dan Bentuk Hu Moments (7).
    Total: 32 dimensi fitur.
    """
    if img is None:
        raise ValueError("Citra bernilai None")

    if img.ndim == 2:
        gray = img
        color_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        color_img = img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    f_color = extract_color_features(color_img)
    f_texture = extract_texture_glcm(gray)
    f_shape = extract_shape_hu_moments(gray)

    return np.concatenate([f_color, f_texture, f_shape])

def get_feature_names() -> list[str]:
    """Mengembalikan daftar label nama-nama fitur."""
    color_names = [
        "Color_B_Mean", "Color_B_Std", "Color_G_Mean", "Color_G_Std", "Color_R_Mean", "Color_R_Std",
        "Color_H_Mean", "Color_H_Std", "Color_S_Mean", "Color_S_Std", "Color_V_Mean", "Color_V_Std",
        "Hue_Hist_Bin0", "Hue_Hist_Bin1", "Hue_Hist_Bin2", "Hue_Hist_Bin3",
        "Hue_Hist_Bin4", "Hue_Hist_Bin5", "Hue_Hist_Bin6", "Hue_Hist_Bin7"
    ]
    texture_names = [
        "GLCM_Contrast", "GLCM_Dissimilarity", "GLCM_Homogeneity",
        "GLCM_Energy", "GLCM_Correlation"
    ]
    shape_names = [f"Hu_Moment_{i+1}" for i in range(7)]
    return color_names + texture_names + shape_names
