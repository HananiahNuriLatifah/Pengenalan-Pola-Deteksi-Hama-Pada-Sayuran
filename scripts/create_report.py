import os
from docx import Document
from docx.shared import Pt, Inches, Emu, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = r"C:\Users\User\Documents\Semester5\PengenalanPola\Pengenalan-Pola-Deteksi-Hama-Pada-Sayuran"
OUTPUT = os.path.join(ROOT, "docs", "Laporan_Proyek_Deteksi_Hama_Sayuran.docx")
IMG = os.path.join(ROOT, "output_figures")

# Load template and strip content, keep styles & page setup
template_path = os.path.join(ROOT, "docs", "jadikan_template.docx")
doc = Document(template_path)

# Reset page setup exactly as template
sec = doc.sections[0]
sec.page_width = Emu(7772400)
sec.page_height = Emu(10058400)
sec.top_margin = Emu(731520)
sec.bottom_margin = Emu(731520)
sec.left_margin = Emu(822960)
sec.right_margin = Emu(822960)

# Clear all body paragraphs & tables, but keep styles definitions (they're in doc.styles)
for p in list(doc.paragraphs):
    p._element.getparent().remove(p._element)
for t in list(doc.tables):
    t._element.getparent().remove(t._element)

# Verify styles retained
for name in ['Normal', 'Heading 1', 'Heading 2', 'Heading 3', 'List Paragraph', 'Caption']:
    if name in doc.styles:
        print(f"Style '{name}' retained, font={doc.styles[name].font.name}, size={doc.styles[name].font.size}")
    else:
        print(f"Style '{name}' missing!")

# Normal font
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)

# Helper functions
def p(text="", style=None, align=None, bold=False, size=None, space_after=None):
    par = doc.add_paragraph(text, style=style)
    if align is not None:
        par.alignment = align
    if size or bold:
        for run in par.runs:
            if bold:
                run.bold = True
            if size:
                run.font.size = Pt(size)
    if space_after is not None:
        par.paragraph_format.space_after = Pt(space_after)
    return par


def caption(text):
    par = doc.add_paragraph(text, style="Heading 3")
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return par


def add_picture_centered(filename, width_in=6.0):
    path = os.path.join(IMG, filename)
    if os.path.exists(path):
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(path, width=Inches(width_in))
        return par
    return None


def add_table_with_header(rows_data, header_texts):
    """rows_data: list of lists, header_texts: list of header column titles."""
    tbl = doc.add_table(rows=1, cols=len(header_texts))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, h in enumerate(header_texts):
        hdr[i].text = h
    for row_data in rows_data:
        cells = tbl.add_row().cells
        for i, val in enumerate(row_data):
            cells[i].text = val
    return tbl


# ================= HALAMAN SAMPUL =================
for _ in range(2):
    doc.add_paragraph()

t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("LAPORAN PROYEK AKHIR\nMATA KULIAH PENGENALAN POLA")
r.bold = True
r.font.size = Pt(22)
r.font.name = "Times New Roman"

t2 = doc.add_paragraph()
t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = t2.add_run(
    "KLASIFIKASI DAN DETEKSI JENIS HAMA TANAMAN SAYURAN BERDASARKAN "
    "EKSTRAKSI FITUR WARNA, TEKSTUR (GLCM), DAN BENTUK (HU MOMENTS)"
)
r2.bold = True
r2.font.size = Pt(15)
r2.font.name = "Times New Roman"

doc.add_paragraph()
doc.add_paragraph()

ident = doc.add_paragraph()
ident.alignment = WD_ALIGN_PARAGRAPH.CENTER
r3 = ident.add_run("Disusun oleh:\n")
r3.bold = True
r3.font.name = "Times New Roman"
r3.font.size = Pt(13)
for line in ["Hananiah Nuri Latifah (2407111787)", "Muhamad Radityo Pratama (2407110908)"]:
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(line)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)

doc.add_paragraph()
info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
r4 = info.add_run(
    "Mata Kuliah: Pengenalan Pola (Semester 5)\n"
    "Dosen Pengampu: Dr. Feri Candra, S.T., M.T.\n"
    "Program Studi S1 Teknik Informatika\n"
    "Fakultas Teknik, Universitas Riau\n"
    "2026"
)
r4.font.name = "Times New Roman"
r4.font.size = Pt(12)

doc.add_page_break()

# ================= DAFTAR ISI =================
doc.add_heading("DAFTAR ISI", level=1)
# We can quickly list items
for item in [
    "1. PENDAHULUAN",
    "    1.1 Latar Belakang",
    "    1.2 Rumusan Masalah",
    "    1.3 Tujuan",
    "    1.4 Batasan Masalah",
    "    1.5 Manfaat",
    "2. TINJAUAN PUSTAKA",
    "3. METODOLOGI",
    "4. HASIL DAN PEMBAHASAN",
    "5. KESIMPULAN DAN SARAN",
    "DAFTAR PUSTAKA",
    "LAMPIRAN",
]:
    p(item, space_after=2)

doc.add_page_break()

# ================= BAB 1 =================
doc.add_heading("1. PENDAHULUAN", level=1)

doc.add_heading("1.1 Latar Belakang", level=3)
p(
    "Hama tanaman sayuran merupakan salah satu faktor utama yang menurunkan produktivitas "
    "pertanian. Identifikasi jenis hama secara manual membutuhkan keahlian entomologi dan "
    "waktu yang tidak sedikit, sehingga sering terjadi kesalahan identifikasi dan keterlambatan "
    "penanganan. Perkembangan pengolahan citra digital dan pembelajaran mesin memungkinkan "
    "otomatisasi pengenalan jenis hama berdasarkan pola visualnya.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

doc.add_heading("1.2 Rumusan Masalah", level=3)
for item in [
    "Bagaimana mengekstraksi representasi fitur yang efektif dari citra hama tanaman sayuran?",
    "Bagaimana membandingkan performa SVM, Random Forest, dan Ensemble pada klasifikasi 12 kelas hama?",
    "Seberapa besar peningkatan akurasi yang diperoleh dari penggabungan fitur klasik dan deep learning?",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

doc.add_heading("1.3 Tujuan", level=3)
for item in [
    "Membangun sistem klasifikasi dan deteksi jenis hama tanaman sayuran berbasis citra digital.",
    "Menerapkan ekstraksi fitur hybrid warna, tekstur, bentuk, dan deep embedding.",
    "Mengevaluasi dan membandingkan performa beberapa model pengenalan pola.",
    "Menyediakan aplikasi GUI dan CLI yang siap digunakan untuk prediksi.",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

doc.add_heading("1.4 Batasan Masalah", level=3)
p(
    "Penelitian dibatasi pada 12 kelas hama yang tersedia pada dataset, citra masukan berupa "
    "foto tunggal, serta evaluasi dilakukan pada split data yang telah disediakan. Sistem tidak "
    "melakukan deteksi multi-objek secara langsung, melainkan memanfaatkan ROI bounding box YOLO "
    "apabila tersedia.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

doc.add_heading("1.5 Manfaat", level=3)
p(
    "Hasil proyek dapat menjadi dasar sistem pendukung keputusan bagi petani dalam mengenali "
    "hama, sekaligus menjadi studi penerapan pengenalan pola pada domain pertanian.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

# ================= BAB 2 =================
doc.add_heading("2. TINJAUAN PUSTAKA", level=1)

sections_pustaka = [
    (
        "2.1 Pengenalan Pola Citra",
        "Pengenalan pola citra adalah proses mengubah data piksel menjadi representasi numerik "
        "yang dapat dipisahkan oleh model klasifikasi. Tahapan umum meliputi pra-pemrosesan, "
        "ekstraksi fitur, reduksi dimensi, dan klasifikasi.",
    ),
    (
        "2.2 Fitur Warna",
        "Fitur warna menangkap distribusi intensitas pada ruang BGR, HSV, dan CIELAB. Statistik "
        "mean dan standar deviasi dihitung secara global, area tengah, dan per kuadran, serta "
        "ditambah histogram 2D Hue-Saturation ternormalisasi Hellinger.",
    ),
    (
        "2.3 Fitur Tekstur (GLCM, Gabor, LBP)",
        "Gray Level Co-occurrence Matrix (GLCM) menghitung hubungan spasial pasangan piksel pada "
        "beberapa arah dan jarak. Fitur yang digunakan meliputi Contrast, Dissimilarity, "
        "Homogeneity, Energy, Correlation, dan Entropy. Gabor filter bank menangkap tekstur "
        "berorientasi, sedangkan Local Binary Pattern (LBP) merangkum pola lokal.",
    ),
    (
        "2.4 Fitur Bentuk (Hu Moments, HOG)",
        "Hu Invariant Moments bersifat invarian terhadap translasi, rotasi, dan skala. Histogram "
        "of Oriented Gradients (HOG) menangkap distribusi gradien tepi yang efektif untuk objek "
        "dengan kontur khas seperti serangga.",
    ),
    (
        "2.5 Transfer Learning EfficientNet-B0",
        "EfficientNet-B0 yang telah dilatih pada ImageNet digunakan sebagai backbone untuk "
        "mengekstraksi embedding 1.280 dimensi. Embedding ini menjadi fitur semantik mendalam "
        "yang melengkapi fitur klasik.",
    ),
    (
        "2.6 Model Klasifikasi",
        "Support Vector Machine dengan kernel RBF mencari hyperplane non-linier dengan margin "
        "maksimal. Random Forest merupakan ensemble pohon keputusan yang robust terhadap fitur "
        "heterogen. Ensemble soft-voting menggabungkan SVM, Logistic Regression, dan ExtraTrees.",
    ),
    (
        "2.7 Principal Component Analysis (PCA)",
        "PCA mereduksi dimensi dengan memproyeksikan data ke arah variansi maksimum. Pada proyek "
        "ini PCA digunakan untuk visualisasi 2D sebaran klaster kelas.",
    ),
    (
        "2.8 Metrik Evaluasi",
        "Accuracy, Precision, Recall, dan F1-Score (weighted) digunakan untuk mengukur performa. "
        "Confusion matrix 12x12 membantu menganalisis pola kesalahan antar kelas.",
    ),
]
for heading, body in sections_pustaka:
    doc.add_heading(heading, level=3)
    p(body, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

# ================= BAB 3 =================
doc.add_heading("3. METODOLOGI", level=1)

doc.add_heading("3.1 Dataset", level=3)
p(
    "Dataset terdiri atas 12 kelas hama dalam format YOLO dengan struktur folder train, valid, "
    "dan test. Setiap split memiliki folder images/ dan labels/. Total data yang digunakan "
    "mencakup 11.499 citra latih, 1.095 citra validasi, dan 546 citra test.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

caption("Tabel 1. Rincian Split Dataset Hama Sayuran")
tbl = add_table_with_header(
    [("Train", "11.499", "Data pelatihan model"),
     ("Valid", "1.095", "Data evaluasi / validasi"),
     ("Test", "546", "Data uji tambahan")],
    ["Split", "Jumlah Citra", "Keterangan"]
)

doc.add_heading("3.2 Pipeline Pengolahan", level=3)
for item in [
    "Pemuatan dataset dan pemotongan ROI bounding box YOLO.",
    "Ekstraksi fitur hybrid 2.051 dimensi per citra.",
    "HybridFeatureScaler: StandardScaler + L2 normalization terpisah.",
    "Reduksi dimensi PCA 2D untuk visualisasi.",
    "Pelatihan dan evaluasi SVM / Random Forest / Ensemble.",
    "Simpan model terbaik dan pembuatan grafik evaluasi.",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

doc.add_heading("3.3 Ekstraksi Fitur Hybrid", level=3)
p(
    "Setiap citra diubah menjadi vektor 2.051 dimensi yang terdiri atas empat domain fitur. "
    "Rincian dimensi disajikan pada Tabel 2.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

caption("Tabel 2. Rincian Fitur Hybrid per Citra")
tbl2 = add_table_with_header(
    [("Warna", "222", "BGR, HSV, CIELAB, histogram HS 2D"),
     ("Tekstur", "92", "GLCM multi-arah/jarak, Gabor, LBP"),
     ("Bentuk", "457", "Hu Moments, Canny edge, HOG"),
     ("Deep Semantic", "1.280", "EfficientNet-B0 embedding"),
     ("TOTAL", "2.051", "Gabungan hybrid")],
    ["Domain", "Jumlah Fitur", "Komponen Utama"]
)

doc.add_heading("3.4 HybridFeatureScaler", level=3)
p(
    "Fitur klasik (771 dimensi) distandarisasi dengan StandardScaler lalu dinormalisasi L2 dan "
    "dikalikan bobot 0.25. Fitur deep (1.280 dimensi) dinormalisasi L2 dengan bobot 1.0. "
    "Pembobotan ini menyeimbangkan kontribusi kedua blok fitur agar dimensi deep yang jauh lebih "
    "besar tidak mendominasi secara berlebihan.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

doc.add_heading("3.5 Konfigurasi Model", level=3)
for item in [
    "SoftSVMClassifier: kernel RBF, C=5.0, gamma=scale, class_weight=balanced.",
    "Random Forest: 300 trees, max_depth=24, min_samples_leaf=2.",
    "Ensemble: soft-voting SVM (0.65) + Logistic Regression (0.25) + ExtraTrees (0.10).",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# ================= BAB 4 =================
doc.add_heading("4. HASIL DAN PEMBAHASAN", level=1)

doc.add_heading("4.1 Hasil Evaluasi Model", level=3)
p(
    "Evaluasi dilakukan pada 1.095 citra validasi. Ringkasan metrik untuk ketiga model "
    "disajikan pada Tabel 3.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

caption("Tabel 3. Perbandingan Metrik Evaluasi Model Klasifikasi Hama Sayuran")
tbl3 = add_table_with_header(
    [("Random Forest", "89,22%", "89,45%", "89,22%", "89,13%"),
     ("Ensemble (SVM+LR+ET)", "92,79%", "92,91%", "92,79%", "92,79%"),
     ("SVM (RBF)", "92,88%", "92,99%", "92,88%", "92,87%")],
    ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
)

doc.add_heading("4.2 Analisis Confusion Matrix", level=3)
p(
    "Confusion matrix memperlihatkan bahwa sebagian besar kelas dapat dipisahkan dengan baik. "
    "Kesalahan terutama terjadi pada kelas yang memiliki kemiripan warna dan tekstur, seperti "
    "antara jenis serangga kecil dengan latar daun.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)
add_picture_centered("3_confusion_matrix_perbandingan.png", 6.2)
caption("Gambar 1. Confusion Matrix SVM, Random Forest, dan Ensemble")

doc.add_heading("4.3 Perbandingan Performa Model", level=3)
p(
    "SVM dengan kernel RBF memberikan performa terbaik secara keseluruhan, diikuti Ensemble, "
    "sedangkan Random Forest berada di bawah keduanya. Hal ini menunjukkan bahwa data fitur "
    "hybrid memiliki batas keputusan non-linier yang lebih cocok dimodelkan oleh SVM.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)
add_picture_centered("4_perbandingan_performa_model.png", 5.8)
caption("Gambar 2. Perbandingan Performa Model (Accuracy, Precision, Recall, F1)")

doc.add_heading("4.4 Visualisasi PCA 2D", level=3)
p(
    "Proyeksi PCA 2D digunakan untuk melihat sebaran klaster 12 kelas. Beberapa kelas terpisah "
    "cukup jelas, sementara kelas lain saling tumpang tindih karena kemiripan karakteristik visual.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)
add_picture_centered("2_visualisasi_pca_2d.png", 5.8)
caption("Gambar 3. Visualisasi Sebaran Fitur pada Ruang PCA 2D")

doc.add_heading("4.5 Contoh Ekstraksi Fitur", level=3)
p(
    "Gambar berikut menampilkan alur ekstraksi fitur pada satu sampel citra: citra asli, "
    "histogram HSV, matriks GLCM, dan kontur biner hasil thresholding Otsu.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)
add_picture_centered("1_ekstraksi_fitur_sampel.png", 6.2)
caption("Gambar 4. Contoh Alur Ekstraksi Fitur Warna, Tekstur, dan Bentuk")

doc.add_heading("4.6 Contoh Hasil Prediksi", level=3)
p(
    "Grid prediksi sampel memperlihatkan status benar/salah untuk beberapa citra uji. Sebagian "
    "besar sampel terklasifikasi dengan benar, konsisten dengan akurasi model terbaik.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)
add_picture_centered("5_hasil_prediksi_sampel.png", 6.2)
caption("Gambar 5. Contoh Hasil Prediksi pada Citra Uji")

doc.add_heading("4.7 Pembahasan", level=3)
p(
    "Penggabungan fitur klasik dan deep embedding meningkatkan akurasi secara signifikan "
    "dibandingkan baseline acak 8,33%. Fitur deep EfficientNet-B0 berperan besar dalam menangkap "
    "pola semantik, sementara fitur warna, tekstur, dan bentuk memberikan informasi yang "
    "komplementer. SVM RBF menjadi model terbaik dengan akurasi 92,88%.",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
)

# ================= BAB 5 =================
doc.add_heading("5. KESIMPULAN DAN SARAN", level=1)

doc.add_heading("5.1 Kesimpulan", level=3)
for item in [
    "Sistem klasifikasi 12 jenis hama tanaman sayuran berhasil dibangun dengan pendekatan fitur hybrid.",
    "Ekstraksi fitur 2.051 dimensi (warna, tekstur, bentuk, deep) efektif digunakan.",
    "SVM RBF mencapai akurasi terbaik 92,88%, diikuti Ensemble 92,79% dan Random Forest 89,22%.",
    "Model dan aplikasi (GUI/CLI) berhasil disimpan dan siap digunakan.",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

doc.add_heading("5.2 Saran", level=3)
for item in [
    "Menambahkan data lapangan yang lebih beragam dan augmentasi untuk meningkatkan generalisasi.",
    "Menerapkan deteksi bounding box otomatis (mis. YOLOv8) sebelum klasifikasi.",
    "Mengeksplorasi arsitektur deep learning end-to-end untuk perbandingan lebih lanjut.",
]:
    par = doc.add_paragraph(item, style="List Paragraph")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# ================= DAFTAR PUSTAKA =================
doc.add_heading("DAFTAR PUSTAKA", level=1)
refs = [
    "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image Classification. IEEE Transactions on Systems, Man, and Cybernetics.",
    "Hu, M. K. (1962). Visual Pattern Recognition by Moment Invariants. IRE Transactions on Information Theory.",
    "Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR.",
    "Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.",
    "Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine Learning.",
    "Breiman, L. (2001). Random Forests. Machine Learning.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.",
    "Crop Pest and Disease Detection Dataset (CCMT). Kaggle / Mendeley Data.",
]
for ref in refs:
    par = doc.add_paragraph(ref)
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    par.paragraph_format.left_indent = Inches(0.3)
    par.paragraph_format.first_line_indent = Inches(-0.3)
    r = par.runs[0]
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)

# ================= LAMPIRAN =================
doc.add_heading("LAMPIRAN", level=1)
doc.add_heading("Lampiran A. Struktur Folder Proyek", level=3)
for line in [
    "main.py                : pipeline training & evaluasi",
    "predict.py             : prediksi via CLI",
    "app_gui.py             : aplikasi GUI Tkinter",
    "deteksi_hama_sayuran.ipynb : notebook interaktif",
    "src/                   : modul inti (dataset_loader, feature_extractor, model_trainer, visualizer)",
    "models/model_hama.joblib : model terlatih siap pakai",
    "output_figures/        : 5 grafik evaluasi 300 DPI",
    "docs/                  : laporan & panduan",
]:
    p(line, space_after=2)

doc.add_heading("Lampiran B. Cara Menjalankan", level=3)
for line in [
    "py -3.11 main.py            # training & evaluasi ulang",
    "py -3.11 predict.py <foto>  # prediksi satu gambar",
    "py -3.11 app_gui.py         # membuka aplikasi GUI",
]:
    p(line, space_after=2)

doc.save(OUTPUT)
print(f"DOCX created: {OUTPUT}")
# Verify key styles
for n in ['Normal','Heading 1','Heading 2','Heading 3','List Paragraph','Caption']:
    if n in doc.styles:
        print(f"Style '{n}': font={doc.styles[n].font.name}, size={doc.styles[n].font.size}")