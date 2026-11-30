import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# Paths
ROOT = r"C:\Users\User\Documents\Semester5\PengenalanPola\Pengenalan-Pola-Deteksi-Hama-Pada-Sayuran"
OUTPUT_DIR = os.path.join(ROOT, 'docs')
OUTPUT_PPTX = os.path.join(OUTPUT_DIR, 'Presentasi_Deteksi_Hama_Sayuran.pptx')
IMG_DIR = os.path.join(ROOT, 'output_figures')

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]


def add_title(slide, text, size=32, color=RGBColor(0x1A, 0x36, 0x5D)):
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(1.0))
    tf = box.text_frame
    tf.text = text
    p = tf.paragraphs[0]
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = color
    return box


def add_bullets(slide, lines, left=0.7, top=1.4, width=8.0, height=5.5, size=20):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.level = 0
        p.space_after = Pt(10)
    return box


def add_picture_fit(slide, filename, left, top, max_w, max_h):
    path = os.path.join(IMG_DIR, filename)
    if not os.path.exists(path):
        return
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    pic_w = int(w * scale)
    pic_h = int(h * scale)
    slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(pic_w), Inches(pic_h))


# 1 — Title
slide = prs.slides.add_slide(BLANK)
add_title(slide, "PROYEK AKHIR PENGENALAN POLA\nDETEKSI & KLASIFIKASI HAMA SAYURAN", size=34)
box = slide.shapes.add_textbox(Inches(0.7), Inches(2.3), Inches(12), Inches(4.5))
tf = box.text_frame
tf.word_wrap = True
lines = [
    "Hananiah Nuri Latifah (2407111787)",
    "Muhamad Radityo Pratama (2407110908)",
    "Program Studi S1 Teknik Informatika | Fakultas Teknik Universitas Riau",
    "Mata Kuliah Pengenalan Pola | Semester 5",
    "Dosen Pengampu: Dr. Feri Candra, S.T., M.T.",
]
for i, line in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.text = line
    p.font.size = Pt(22)
    p.space_after = Pt(8)

# 2 — Ringkasan
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Ringkasan Proyek")
add_bullets(slide, [
    "Klasifikasi 12 jenis hama tanaman sayuran",
    "Fitur hybrid 2.051 dimensi: warna + tekstur + bentuk + deep embedding",
    "Model: SVM (RBF), Random Forest, dan Ensemble",
    "Akurasi terbaik: 92.88% (SVM RBF) pada 1.095 citra validasi",
    "Random baseline: 8.33% → peningkatan ~11,1x lipat",
])

# 3 — Dataset
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Dataset")
add_bullets(slide, [
    "12 kelas: Ants, Bees, Beetles, Caterpillars, Earthworms, Earwigs,",
    "Grasshoppers, Moths, Slugs, Snails, Wasps, Weevils",
    "Format YOLO: folder images/ dan labels/ per split",
    "11.499 citra latih | 1.095 validasi | 546 test",
    "ROI bounding box dipotong dari gambar sebelum ekstraksi fitur",
])

# 4 — Alur Pipeline
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Alur Pipeline")
add_bullets(slide, [
    "1. Muat dataset & potong ROI bounding box YOLO",
    "2. Ekstraksi fitur hybrid 2.051 dimensi",
    "3. HybridFeatureScaler (StandardScaler + L2 normalization)",
    "4. PCA 2D untuk visualisasi sebaran kelas",
    "5. Training SVM / Random Forest / Ensemble",
    "6. Evaluasi metrik & confusion matrix",
    "7. Simpan model terbaik ke models/model_hama.joblib",
    "8. Aplikasi GUI (Tkinter) & prediksi CLI",
])

# 5 — Ekstraksi Fitur
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Ekstraksi Fitur Hybrid (2.051 dimensi)")
add_bullets(slide, [
    "Warna (222): BGR, HSV, CIELAB global/tengah/kuadran + histogram HS 2D",
    "Tekstur (92): GLCM multi-arah (d=1,3), Gabor filter bank, LBP 32-bin",
    "Bentuk (457): Hu Moments, Canny edge density, HOG 64x64 (441)",
    "Deep (1.280): embedding EfficientNet-B0 pretrained (transfer learning)",
    "Total: 2.051 dimensi per citra",
], size=19)

# 6 — Scaling & PCA + image
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Pra-pemrosesan & Reduksi Dimensi PCA")
add_bullets(slide, [
    "StandardScaler hanya di-fit pada data latih (bebas data leakage)",
    "L2 normalization terpisah: blok klasik (weight 0.25) & deep (1.0)",
    "PCA: 2.051 dimensi → 2 komponen utama (PC1, PC2)",
    "Digunakan untuk memetakan klaster 12 kelas",
], left=0.7, top=1.3, width=5.5, height=5.5, size=18)
add_picture_fit(slide, "2_visualisasi_pca_2d.png", 6.4, 1.3, 6.4, 5.6)

# 7 — Model
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Model Pengenalan Pola")
add_bullets(slide, [
    "SoftSVMClassifier: SVC kernel RBF, C=5.0, gamma=scale, class_weight balanced",
    "Random Forest: 300 trees, max_depth=24, min_samples_leaf=2",
    "Ensemble: soft-voting SVM (0.65) + LogReg (0.25) + ExtraTrees (0.10)",
    "Metrik evaluasi: Accuracy, Precision, Recall, F1-Score (weighted)",
    "Confusion matrix 12x12 untuk analisis kesalahan",
], size=19)

# 8 — Hasil + image
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Hasil Evaluasi")
add_bullets(slide, [
    "SVM:       92.88% akurasi | 92.99% precision | 92.87% F1",
    "Ensemble:  92.79% akurasi | 92.91% precision | 92.79% F1",
    "Random Forest: 89.22% akurasi | 89.13% F1",
    "Model terbaik: SVM (RBF)",
    "Disimpan di models/model_hama.joblib (48,27 MB)",
    "Dievaluasi pada 1.095 citra validasi",
], left=0.7, top=1.3, width=5.7, height=5.5, size=17)
add_picture_fit(slide, "4_perbandingan_performa_model.png", 6.5, 1.6, 6.3, 4.2)

# 9 — Confusion matrix + image
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Confusion Matrix")
add_picture_fit(slide, "3_confusion_matrix_perbandingan.png", 1.5, 1.1, 10.3, 5.8)

# 10 — Feature extraction sample + image
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Contoh Ekstraksi Fitur Sampel")
add_picture_fit(slide, "1_ekstraksi_fitur_sampel.png", 0.6, 1.2, 12.1, 5.7)

# 11 — Prediksi sampel + image
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Contoh Hasil Prediksi")
add_picture_fit(slide, "5_hasil_prediksi_sampel.png", 0.6, 1.2, 12.1, 5.7)

# 12 — Demo
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Aplikasi & Demo")
add_bullets(slide, [
    "app_gui.py – GUI Tkinter: upload foto, tampilkan prediksi & Top-3",
    "predict.py – CLI: prediksi 1 gambar atau sampel acak dari test set",
    "deteksi_hama_sayuran.ipynb – notebook interaktif (Jupyter/Colab)",
    "Model siap pakai: models/model_hama.joblib",
    "5 grafik analisis: output_figures/",
])

# 13 — Kesimpulan
slide = prs.slides.add_slide(BLANK)
add_title(slide, "Kesimpulan & Saran")
add_bullets(slide, [
    "Hybrid feature fusion efektif: 18,06% → 92,88%",
    "SVM RBF adalah model terbaik (92,88% akurasi)",
    "Fitur deep EfficientNet-B0 memberi kontribusi besar",
    "Saran: deteksi bbox dengan YOLOv8 + augmentasi data lapangan",
])

prs.save(OUTPUT_PPTX)
print(f"PPTX created: {OUTPUT_PPTX}")
print(f"Slides: {len(prs.slides._sldIdLst)}")