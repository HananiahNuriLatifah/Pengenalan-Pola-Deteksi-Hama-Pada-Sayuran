"""
Modul Visualisasi Hasil Proyek Akhir Pengenalan Pola
Format grafik disesuaikan persis dengan panduan slide 'Contoh Proyek PPOLA.pdf'
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set estetika visual Matplotlib
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def plot_feature_extraction_sample(sample_img_path: str, output_path: str):
    """
    Menampilkan alur ekstraksi fitur satu sampel citra hama:
    1. Citra Asli (RGB)
    2. Histogram Warna (HSV)
    3. Matriks Tekstur (GLCM)
    4. Bentuk Kontur Biner (Hu Moments)
    Sesuai Slide 2 Kotak 3 pada panduan Contoh Proyek PPOLA.
    """
    img_bgr = cv2.imread(sample_img_path)
    if img_bgr is None:
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Histogram HSV
    hist_h = cv2.calcHist([img_hsv], [0], None, [30], [0, 180])
    hist_s = cv2.calcHist([img_hsv], [1], None, [30], [0, 256])
    hist_v = cv2.calcHist([img_hsv], [2], None, [30], [0, 256])

    # 2. GLCM Matrix terkuantisasi
    step = 256 // 16
    quantized = np.clip(gray // step, 0, 15).astype(np.int32)
    r1, r2 = quantized[:, :-1].ravel(), quantized[:, 1:].ravel()
    glcm = np.zeros((16, 16), dtype=np.float64)
    np.add.at(glcm, (r1, r2), 1.0)
    if glcm.sum() > 0:
        glcm /= glcm.sum()

    # 3. Kontur Biner Otsu
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), facecolor='white')

    # Panel 1: Citra Asli
    axes[0].imshow(img_rgb)
    axes[0].set_title("(1) Citra Hama Sayuran", fontsize=12, fontweight='bold', color='#1a365d')
    axes[0].axis('off')

    # Panel 2: Histogram Warna (HSV)
    axes[1].plot(hist_h, color='#e53e3e', label='Hue (H)', linewidth=2)
    axes[1].plot(hist_s, color='#319795', label='Saturation (S)', linewidth=2)
    axes[1].plot(hist_v, color='#3182ce', label='Value (V)', linewidth=2)
    axes[1].set_title("(2) Histogram Warna (HSV)", fontsize=12, fontweight='bold', color='#1a365d')
    axes[1].set_xlabel("Bin Intensitas", fontsize=10)
    axes[1].set_ylabel("Frekuensi Piksel", fontsize=10)
    axes[1].legend(loc='upper right', fontsize=8)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    # Panel 3: Tekstur GLCM Heatmap
    sns.heatmap(glcm, ax=axes[2], cmap="YlGnBu", cbar=True, square=True)
    axes[2].set_title("(3) Tekstur (Matriks GLCM)", fontsize=12, fontweight='bold', color='#1a365d')
    axes[2].set_xlabel("Gray Level j", fontsize=10)
    axes[2].set_ylabel("Gray Level i", fontsize=10)

    # Panel 4: Bentuk (Hu Moments / Binary Contour)
    axes[3].imshow(binary, cmap='gray')
    axes[3].set_title("(4) Bentuk Kontur (Hu Moments)", fontsize=12, fontweight='bold', color='#1a365d')
    axes[3].axis('off')

    plt.suptitle("Contoh Hasil Ekstraksi Fitur Citra Hama (Warna, Tekstur GLCM, Bentuk)",
                 fontsize=14, fontweight='bold', y=1.02, color='#0f172a')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_pca_feature_space(
    pca_2d_coords: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output_path: str,
    pca_model = None
):
    """
    Visualisasi sebaran fitur data pada ruang 2D PCA (PC1 vs PC2).
    Sesuai Slide 2 Kotak 4 pada panduan Contoh Proyek PPOLA.
    """
    plt.figure(figsize=(10, 7), facecolor='white')
    palette = sns.color_palette("tab20", len(class_names))

    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        mask = (labels == lbl)
        name = class_names[lbl] if lbl < len(class_names) else f"Kelas {lbl}"
        plt.scatter(
            pca_2d_coords[mask, 0],
            pca_2d_coords[mask, 1],
            color=palette[lbl % len(palette)],
            label=name,
            alpha=0.8,
            edgecolors='k',
            linewidths=0.5,
            s=55
        )

    var_ratio = ""
    if pca_model is not None and hasattr(pca_model, 'explained_variance_ratio_'):
        v1 = pca_model.explained_variance_ratio_[0] * 100
        v2 = pca_model.explained_variance_ratio_[1] * 100
        var_ratio = f" (PC1: {v1:.1f}%, PC2: {v2:.1f}% Variance)"

    plt.title(f"Hasil Visualisasi Reduksi Dimensi Fitur PCA (2D){var_ratio}",
              fontsize=13, fontweight='bold', pad=14, color='#0f172a')
    plt.xlabel("Principal Component 1 (PC1)", fontsize=11, fontweight='bold')
    plt.ylabel("Principal Component 2 (PC2)", fontsize=11, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", title="Kelas Hama", frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrices(
    cm_svm: np.ndarray,
    cm_rf: np.ndarray,
    class_names: list[str],
    output_path: str,
    cm_ens: np.ndarray = None
):
    """
    Visualisasi matriks konfusi (Confusion Matrix) untuk model SVM, Random Forest, dan Ensemble.
    """
    panels = [
        (cm_svm, "Confusion Matrix: SVM (RBF Kernel)", "Blues"),
        (cm_rf, "Confusion Matrix: Random Forest", "Greens"),
    ]
    if cm_ens is not None:
        panels.append((cm_ens, "Confusion Matrix: Ensemble (SVM+LR+ET)", "Purples"))

    fig, axes = plt.subplots(1, len(panels), figsize=(7.8 * len(panels), 7), facecolor='white')
    if len(panels) == 1:
        axes = [axes]

    for ax, (cm, title, cmap) in zip(axes, panels):
        sns.heatmap(
            cm,
            ax=ax,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names
        )
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel("Prediksi Model", fontsize=10, fontweight='bold')
        ax.set_ylabel("Kelas Sebenarnya (Ground Truth)", fontsize=10, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)

    plt.suptitle("Evaluasi Matriks Konfusi Model Pengenalan Pola", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_model_comparison(metrics_dict: dict, output_path: str):
    """
    Perbandingan performa model (Accuracy, Precision, Recall, F1) dalam bentuk Bar Chart.
    """
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    metric_keys = ["accuracy", "precision", "recall", "f1"]

    model_keys = list(metrics_dict.keys())
    n_models = len(model_keys)
    x = np.arange(len(metric_names))
    width = 0.8 / max(n_models, 1)

    color_map = {
        "SVM": ("SVM (Kernel RBF)", "#2b6cb0"),
        "RandomForest": ("Random Forest", "#2f855a"),
        "Ensemble": ("Ensemble (SVM+LR+ET)", "#6b46c1"),
    }

    fig, ax = plt.subplots(figsize=(10, 5.4), facecolor='white')
    for idx, m_key in enumerate(model_keys):
        vals = [metrics_dict[m_key][k] * 100 for k in metric_keys]
        label, color = color_map.get(m_key, (m_key, "#4a5568"))
        offset = (idx - (n_models - 1) / 2.0) * width
        rects = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor='black', linewidth=0.7)
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f'{h:.1f}%',
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=8.5, fontweight='bold'
            )

    ax.set_ylabel('Skor Performa (%)', fontsize=11, fontweight='bold')
    ax.set_title('Perbandingan Performa Model Klasifikasi Hama Sayuran', fontsize=13, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_sample_predictions(
    test_images: list[str],
    true_labels: list[int],
    pred_labels: list[int],
    class_names: list[str],
    output_path: str,
    n_display: int = 8
):
    """
    Menampilkan grid citra inferensi sampel dengan status prediksi benar (hijau) atau salah (merah).
    Dipilih sampel beragam antar-kelas dengan layout rapi dan spasi cukup.
    """
    # Pilih sampel dari kelas berbeda agar representatif
    shown_indices = []
    seen_classes = set()
    for idx, lbl in enumerate(true_labels):
        if lbl not in seen_classes:
            shown_indices.append(idx)
            seen_classes.add(lbl)
            if len(shown_indices) >= n_display:
                break
    
    # Jika belum cukup, tambahkan sisa indeks
    if len(shown_indices) < n_display:
        for idx in range(len(test_images)):
            if idx not in shown_indices:
                shown_indices.append(idx)
                if len(shown_indices) >= n_display:
                    break

    n_show = len(shown_indices)
    cols = 4
    rows = int(np.ceil(n_show / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.8 * rows), facecolor='white')
    axes = np.array(axes).reshape(-1)

    for i, idx in enumerate(shown_indices):
        ax = axes[i]
        img_bgr = cv2.imread(test_images[idx])
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        
        t_id = true_labels[idx]
        p_id = pred_labels[idx]
        true_name = class_names[t_id] if t_id < len(class_names) else str(t_id)
        pred_name = class_names[p_id] if p_id < len(class_names) else str(p_id)

        is_correct = (t_id == p_id)
        color = '#1b5e20' if is_correct else '#b71c1c'
        symbol = '[BENAR]' if is_correct else '[SALAH]'

        ax.set_title(f"{symbol} Pred: {pred_name}\nAktual: {true_name}",
                     fontsize=11, fontweight='bold', color=color, pad=10)
        ax.axis('off')

    for j in range(n_show, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Contoh Hasil Prediksi Model pada Citra Uji Hama Sayuran",
                 fontsize=14, fontweight='bold', y=0.98, color='#0f172a')
    plt.subplots_adjust(top=0.90, bottom=0.05, hspace=0.35, wspace=0.15)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
