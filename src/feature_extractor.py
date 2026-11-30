"""
Modul Ekstraksi Fitur Citra Hybrid Multi-Domain:
1. Warna (222): BGR, HSV, CIELAB spasial global/tengah/kuadran + Histogram 2D Hue-Sat Hellinger
2. Tekstur (92): Multi-arah & multi-jarak GLCM + Gabor Filter Bank + Local Binary Pattern (LBP)
3. Bentuk (457): Hu Invariant Moments global/tengah + Canny Edge Density + HOG (64x64)
4. Deep Semantic Features (1280): Pretrained EfficientNet-B0 Embeddings (Transfer Learning)

Total: 2.051 dimensi fitur per citra.
Sesuai Panduan Proyek Mata Kuliah Pengenalan Pola.
"""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

# Precompute Gabor filter bank (4 orientasi x 2 panjang gelombang = 8 kernel)
_GABOR_KERNELS = [
    cv2.getGaborKernel((11, 11), 3.0, theta, lambd, 0.5, 0, ktype=cv2.CV_32F)
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    for lambd in (4.0, 8.0)
]

# HOG Descriptor untuk citra 64x64 (441 dimensi kompak)
_HOG_64 = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (16, 16), 9)

# Singleton backbone EfficientNet-B0 agar model dimuat sekali saja
_EFFNET_BACKBONE = None
CLASSICAL_FEATURE_DIM = 771
DEEP_FEATURE_DIM = 1280


def _get_effnet_backbone():
    """Memuat pretrained EfficientNet-B0 (tanpa layer classifier akhir) secara lazy."""
    global _EFFNET_BACKBONE
    if _EFFNET_BACKBONE is None:
        import torch
        import torch.nn as nn
        from torchvision import models

        torch.set_num_threads(min(6, os.cpu_count() or 4))
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Identity()
        model.eval()
        _EFFNET_BACKBONE = model
    return _EFFNET_BACKBONE


import os


def extract_color_features(img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak fitur warna multi-ruang & spasial (222 dimensi):
    - Indeks 0..11 dipertahankan sebagai Mean & Std kanal BGR dan HSV global
      (kompatibel dengan tampilan GUI).
    - Ditambah statistik HSV & CIELAB pada global, area tengah (50%), dan 4 kuadran.
    - Ditambah histogram 2D Hue-Saturation (12x6 bin) ternormalisasi Hellinger (global & tengah).
    """
    if img.shape[0] != 128 or img.shape[1] != 128:
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    bgr_mean = np.mean(img, axis=(0, 1))
    bgr_std = np.std(img, axis=(0, 1))
    hsv_mean = np.mean(hsv, axis=(0, 1))
    hsv_std = np.std(hsv, axis=(0, 1))

    feats = [
        bgr_mean[0], bgr_std[0], bgr_mean[1], bgr_std[1], bgr_mean[2], bgr_std[2],
        hsv_mean[0], hsv_std[0], hsv_mean[1], hsv_std[1], hsv_mean[2], hsv_std[2],
    ]

    feats.extend(np.mean(lab, axis=(0, 1)).tolist())
    feats.extend(np.std(lab, axis=(0, 1)).tolist())

    regions = [
        (hsv[32:96, 32:96], lab[32:96, 32:96]),
        (hsv[:64, :64], lab[:64, :64]),
        (hsv[:64, 64:], lab[:64, 64:]),
        (hsv[64:, :64], lab[64:, :64]),
        (hsv[64:, 64:], lab[64:, 64:]),
    ]
    for hsv_r, lab_r in regions:
        for arr in (hsv_r, lab_r):
            feats.extend(np.mean(arr, axis=(0, 1)).tolist())
            feats.extend(np.std(arr, axis=(0, 1)).tolist())

    for h_reg in (hsv, hsv[24:104, 24:104]):
        h2d = cv2.calcHist([h_reg], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
        h2d = np.sqrt(h2d / (h2d.sum() + 1e-12))
        feats.extend(h2d.tolist())

    return np.array(feats, dtype=np.float64)


def _glcm_stats(gray_img: np.ndarray, distance: int = 1, levels: int = 16) -> list[float]:
    """Menghitung 6 metrik GLCM multi-arah (0, 45, 90, 135 derajat) pada jarak tertentu."""
    step = 256 // levels
    q = np.clip(gray_img // step, 0, levels - 1).astype(np.int32)
    h, w = q.shape

    glcm = np.zeros((levels, levels), dtype=np.float64)
    for dy, dx in [(0, distance), (distance, 0), (distance, distance), (distance, -distance)]:
        r1 = q[:h - abs(dy), max(0, -dx):w - max(0, dx)].ravel()
        r2 = q[dy:h, max(0, dx):w + min(0, dx)].ravel()
        np.add.at(glcm, (r1, r2), 1.0)

    total = glcm.sum()
    if total > 0:
        glcm /= total
    else:
        glcm.fill(1.0 / (levels * levels))

    ii, jj = np.indices((levels, levels))
    diff = ii - jj

    contrast = float(np.sum(glcm * (diff ** 2)))
    dissimilarity = float(np.sum(glcm * np.abs(diff)))
    homogeneity = float(np.sum(glcm / (1.0 + (diff ** 2))))
    energy = float(np.sum(glcm ** 2))
    entropy = float(-np.sum(glcm * np.log2(glcm + 1e-12)))

    mean_i = np.sum(ii * glcm)
    mean_j = np.sum(jj * glcm)
    std_i = np.sqrt(np.sum(((ii - mean_i) ** 2) * glcm) + 1e-10)
    std_j = np.sqrt(np.sum(((jj - mean_j) ** 2) * glcm) + 1e-10)
    correlation = float(np.sum((ii - mean_i) * (jj - mean_j) * glcm) / (std_i * std_j))

    return [contrast, dissimilarity, homogeneity, energy, correlation, entropy]


def extract_texture_glcm(gray_img: np.ndarray, levels: int = 16) -> np.ndarray:
    """
    Mengekstrak 5 fitur tekstur utama GLCM multi-arah (jarak d=1):
    Contrast, Dissimilarity, Homogeneity, Energy, dan Correlation.
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)
    return np.array(_glcm_stats(gray_img, distance=1, levels=levels)[:5], dtype=np.float64)


def extract_texture_features(gray_img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak fitur tekstur lengkap (92 dimensi):
    - Multi-arah & multi-jarak GLCM (d=1 dan d=3 -> 12 fitur)
    - Gabor Filter Bank (8 kernel x mean & std -> 16 fitur)
    - Local Binary Pattern (LBP) histogram 32-bin global & tengah (64 fitur)
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)

    feats = []
    feats.extend(_glcm_stats(gray_img, distance=1, levels=16))
    feats.extend(_glcm_stats(gray_img, distance=3, levels=16))

    g64 = cv2.resize(gray_img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    for kern in _GABOR_KERNELS:
        resp = cv2.filter2D(g64, cv2.CV_32F, kern)
        feats.append(float(np.mean(np.abs(resp))))
        feats.append(float(np.std(resp)))

    for g_reg in (gray_img, gray_img[32:96, 32:96]):
        g = g_reg.astype(np.int16)
        c = g[1:-1, 1:-1]
        lbp = (
            ((g[:-2, :-2] >= c) << 7) | ((g[:-2, 1:-1] >= c) << 6) | ((g[:-2, 2:] >= c) << 5)
            | ((g[1:-1, 2:] >= c) << 4) | ((g[2:, 2:] >= c) << 3) | ((g[2:, 1:-1] >= c) << 2)
            | ((g[2:, :-2] >= c) << 1) | (g[1:-1, :-2] >= c)
        )
        lh = np.bincount(lbp.ravel() >> 3, minlength=32).astype(np.float64)
        lh = np.sqrt(lh / (lh.sum() + 1e-12))
        feats.extend(lh.tolist())

    return np.array(feats, dtype=np.float64)


def extract_shape_hu_moments(gray_img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak 7 Hu Moments invarian bentuk (skala, rotasi, translasi)
    dari kontur objek biner hasil thresholding Otsu.
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)

    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hu_moments = cv2.HuMoments(cv2.moments(binary)).flatten()

    log_hu = [
        -1.0 * np.sign(h) * np.log10(abs(h) + 1e-15) if abs(h) > 1e-15 else 0.0
        for h in hu_moments
    ]
    return np.array(log_hu, dtype=np.float64)


def extract_shape_features(img_bgr: np.ndarray, gray_img: np.ndarray) -> np.ndarray:
    """
    Mengekstrak fitur bentuk lengkap (457 dimensi):
    - 7 Hu Moments global + 7 Hu Moments area tengah (14 fitur)
    - Canny Edge Density global & tengah (2 fitur)
    - HOG Descriptor pada citra 64x64 (441 fitur)
    """
    if gray_img.shape[0] != 128 or gray_img.shape[1] != 128:
        gray_img = cv2.resize(gray_img, (128, 128), interpolation=cv2.INTER_AREA)
    img64 = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)

    hu_global = extract_shape_hu_moments(gray_img).tolist()
    hu_center = extract_shape_hu_moments(gray_img[24:104, 24:104]).tolist()

    edges = cv2.Canny(gray_img, 50, 150)
    edge_feats = [
        float(edges.mean() / 255.0),
        float(edges[32:96, 32:96].mean() / 255.0),
    ]
    hog_feats = _HOG_64.compute(img64).flatten().tolist()

    return np.array(hu_global + hu_center + edge_feats + hog_feats, dtype=np.float64)


def extract_classical_features(img: np.ndarray) -> np.ndarray:
    """Mengekstrak 771 fitur klasik (Warna 222 + Tekstur 92 + Bentuk 457)."""
    if img.ndim == 2:
        gray = img
        color_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        color_img = img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return np.concatenate([
        extract_color_features(color_img),
        extract_texture_features(gray),
        extract_shape_features(color_img, gray),
    ])


def extract_deep_features_batch(images_bgr: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
    """Mengekstrak embedding 1.280 dimensi secara batch menggunakan EfficientNet-B0."""
    import torch

    backbone = _get_effnet_backbone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    outputs = []
    for i in range(0, len(images_bgr), batch_size):
        batch = []
        for img in images_bgr[i:i + batch_size]:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            batch.append(rgb)
        arr = np.stack(batch, axis=0)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            emb = backbone(tensor).numpy()
        outputs.append(emb)

    return np.vstack(outputs).astype(np.float64)


def extract_all_features(img: np.ndarray) -> np.ndarray:
    """
    Menggabungkan fitur klasik (771) + deep semantic EfficientNet-B0 (1.280) = 2.051 dimensi.
    """
    if img is None:
        raise ValueError("Citra bernilai None")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    f_classical = extract_classical_features(img)
    f_deep = extract_deep_features_batch([img], batch_size=1)[0]
    return np.concatenate([f_classical, f_deep])


def extract_dataset_features_batch(
    img_paths: list[str],
    labels: list[int],
    batch_size: int = 64,
    progress_label: str = "",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Mengekstrak fitur hybrid (2.051 dimensi) untuk seluruh daftar path citra secara cepat
    menggunakan ThreadPool (fitur klasik) dan batch PyTorch (EfficientNet-B0).
    """
    import torch

    backbone = _get_effnet_backbone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _load_classical(args):
        p, lbl = args
        img = cv2.imread(p)
        if img is None:
            return None
        f_cls = extract_classical_features(img).astype(np.float32)
        rgb224 = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return f_cls, rgb224, lbl, p

    X_cls_list, y_out, valid_paths = [], [], []
    X_deep_list = []

    total = len(img_paths)
    for start in range(0, total, batch_size):
        chunk_args = list(zip(img_paths[start:start + batch_size], labels[start:start + batch_size]))
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_load_classical, chunk_args))

        rgb_batch = []
        for res in results:
            if res is None:
                continue
            f_cls, rgb224, lbl, p = res
            X_cls_list.append(f_cls)
            rgb_batch.append(rgb224)
            y_out.append(lbl)
            valid_paths.append(p)

        if rgb_batch:
            arr = np.stack(rgb_batch, axis=0)
            tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            tensor = (tensor - mean) / std
            with torch.inference_mode():
                emb = backbone(tensor).numpy().astype(np.float32)
            X_deep_list.append(emb)

        done = min(start + batch_size, total)
        if progress_label and ((start // batch_size + 1) % 30 == 0 or done == total):
            print(f"  [{progress_label}] {done}/{total} citra diekstrak...", flush=True)

    X_cls = np.vstack(X_cls_list)
    X_deep = np.vstack(X_deep_list)
    X_all = np.hstack([X_cls, X_deep])
    return X_all, np.array(y_out, dtype=np.int64), valid_paths


def get_feature_names() -> list[str]:
    """Mengembalikan daftar 2.051 nama fitur sesuai output extract_all_features()."""
    color_names = [
        "Color_B_Mean", "Color_B_Std", "Color_G_Mean", "Color_G_Std", "Color_R_Mean", "Color_R_Std",
        "Color_H_Mean", "Color_H_Std", "Color_S_Mean", "Color_S_Std", "Color_V_Mean", "Color_V_Std",
        "Color_L_Mean", "Color_L_Std", "Color_A_Mean", "Color_A_Std", "Color_B2_Mean", "Color_B2_Std",
    ]
    for region in ("Center", "Q1", "Q2", "Q3", "Q4"):
        for ch in ("H", "S", "V", "L", "A", "B"):
            color_names.extend([f"{region}_{ch}_Mean", f"{region}_{ch}_Std"])
    for scope in ("Global", "Center"):
        color_names.extend([f"HS_Hist2D_{scope}_{i}" for i in range(72)])

    texture_names = []
    for d in (1, 3):
        texture_names.extend([
            f"GLCM_d{d}_Contrast", f"GLCM_d{d}_Dissimilarity", f"GLCM_d{d}_Homogeneity",
            f"GLCM_d{d}_Energy", f"GLCM_d{d}_Correlation", f"GLCM_d{d}_Entropy",
        ])
    for i in range(8):
        texture_names.extend([f"Gabor_{i}_Mean", f"Gabor_{i}_Std"])
    for scope in ("Global", "Center"):
        texture_names.extend([f"LBP_{scope}_{i}" for i in range(32)])

    shape_names = (
        [f"Hu_Global_{i+1}" for i in range(7)]
        + [f"Hu_Center_{i+1}" for i in range(7)]
        + ["Canny_Edge_Global", "Canny_Edge_Center"]
        + [f"HOG_{i}" for i in range(441)]
    )
    deep_names = [f"EffNetB0_{i}" for i in range(DEEP_FEATURE_DIM)]
    return color_names + texture_names + shape_names + deep_names
