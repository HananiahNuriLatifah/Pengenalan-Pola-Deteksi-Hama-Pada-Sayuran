# Proyek Akhir Mata Kuliah Pengenalan Pola

**Judul Proyek:** Klasifikasi dan Deteksi Jenis Hama Tanaman Sayuran Berdasarkan Ekstraksi Fitur Warna, Tekstur (GLCM), dan Bentuk (Hu Moments)  
**Mahasiswa:** Hananiah Nuri Latifah (NIM: 2407111787)  
**Program Studi:** S1 Teknik Informatika, Fakultas Teknik, Universitas Riau  
**Mata Kuliah:** Pengenalan Pola (Semester 5)

---

## 📌 Ringkasan Proyek

Proyek ini mengimplementasikan sistem pengenalan pola berbasis citra digital untuk mengklasifikasikan **12 jenis hama tanaman sayuran**:
`Ants`, `Bees`, `Beetles`, `Caterpillars`, `Earthworms`, `Earwigs`, `Grasshoppers`, `Moths`, `Slugs`, `Snails`, `Wasps`, dan `Weevils`.

Setiap foto hama diubah menjadi **32 angka ciri (fitur)** dari 3 domain:
1. **Warna (20 fitur):** Rata-rata (*mean*) & standar deviasi kanal BGR dan HSV (12 fitur), ditambah histogram 8-bin kanal Hue (8 fitur).
2. **Tekstur (5 fitur):** *Gray Level Co-occurrence Matrix* (GLCM) terkuantisasi 16 tingkat keabuan (*Contrast, Dissimilarity, Homogeneity, Energy, Correlation*).
3. **Bentuk (7 fitur):** 7 *Hu Invariant Moments* logaritmik dari citra biner hasil segmentasi *Otsu thresholding*.

Hasil ekstraksi fitur tersebut kemudian distandarisasi (`StandardScaler`), divisualisasikan sebarannya ke 2D dengan **PCA**, lalu dilatih dan dibandingkan menggunakan **Support Vector Machine (SVM - RBF)** dan **Random Forest Classifier**.

---

## 🗂️ Struktur Folder Proyek yang Rapi

```text
Proyek_Akhir_Pengenalan_Pola/
├── main.py                        # Jalankan pipeline training, evaluasi & buat grafik
├── predict.py                     # Prediksi 1 gambar cepat via terminal (CLI)
├── app_gui.py                     # Aplikasi Desktop GUI (Tkinter)
├── deteksi_hama_sayuran.ipynb     # Jupyter Notebook interaktif (Jupyter / Colab)
├── README.md                      # Dokumentasi proyek ini
│
├── src/                           # Modul inti pipeline (mesin di balik layar)
│   ├── __init__.py
│   ├── dataset_loader.py
│   ├── feature_extractor.py
│   ├── model_trainer.py
│   └── visualizer.py
│
├── tests/                         # Unit test untuk setiap modul inti
│   ├── test_dataset_loader.py
│   ├── test_feature_extractor.py
│   ├── test_model_trainer.py
│   └── test_visualizer.py
│
├── models/                        # Model AI terlatih siap pakai
│   └── model_hama.joblib
│
├── docs/                          # Panduan presentasi & tanya jawab dosen
│   ├── Panduan_Lengkap_dan_Tanya_Jawab_Dosen.pdf
│   └── Panduan_Lengkap_dan_Tanya_Jawab_Dosen.docx
│
├── scripts/                       # Script generator notebook & PDF panduan
│   ├── generate_notebook.py
│   └── generate_detailed_guide_pdf.py
│
├── output_figures/                # 5 grafik PNG hasil evaluasi (300 DPI)
├── cache/                         # Cache indeks dataset (.cache_index_*.json)
└── dataset/                       # Folder dataset lokal
```

---

## 📋 Tabel Penjelasan Setiap File & Folder

### 1. File Utama di Root (Yang Langsung Dijalankan Pengguna)

| File | Fungsi / Kegunaan | Kapan Dipakai? |
|---|---|---|
| [`app_gui.py`](app_gui.py) | Aplikasi **Desktop GUI (Tkinter)**. Pengguna tinggal klik tombol untuk upload foto hama atau memilih sampel acak, lalu melihat hasil prediksi (nama Indonesia & Inggris), tingkat keyakinan, Top-3 tebakan, dan nilai fitur. | Saat ingin demo aplikasi atau mengetes foto dengan tampilan grafis. |
| [`predict.py`](predict.py) | Script **CLI (Terminal)** untuk memprediksi 1 foto hama secara cepat menggunakan `models/model_hama.joblib`. Jika dijalankan tanpa argumen path foto, otomatis mengambil sampel acak. | Saat ingin mengetes prediksi langsung dari terminal. |
| [`main.py`](main.py) | **Script Pipeline Utama (Training & Evaluasi)**. Menjalankan seluruh proses dari muat dataset, ekstraksi 32 fitur, scaling, PCA 2D, training SVM & Random Forest, evaluasi metrik, menyimpan model ke `models/model_hama.joblib`, hingga menyimpan 5 grafik ke `output_figures/`. | Saat ingin melatih ulang model dan menghasilkan ulang semua grafik analisis. |
| [`deteksi_hama_sayuran.ipynb`](deteksi_hama_sayuran.ipynb) | **Jupyter Notebook** interaktif (siap dijalankan di Jupyter/Google Colab) berisi seluruh alur proyek dari awal sampai uji coba prediksi gambar baru (Bagian 1–10). | Saat ingin presentasi interaktif per langkah atau menjalankan di Colab/Jupyter. |

### 2. Folder [`src/`](src/) — Modul Inti Pipeline (Mesin di Balik Layar)

| File | Fungsi / Kegunaan |
|---|---|
| [`src/__init__.py`](src/__init__.py) | Penanda paket Python agar seluruh modul di dalam `src/` dapat di-import dengan rapi. |
| [`src/dataset_loader.py`](src/dataset_loader.py) | Membaca daftar nama kelas dari `data.yaml`, menentukan path dataset otomatis (`resolve_dataset_dir`, `resolve_test_images_dir`), melakukan sampling seimbang per kelas (`load_dataset_samples`), dan menyimpan cache indeks ke `cache/`. |
| [`src/feature_extractor.py`](src/feature_extractor.py) | Mengubah 1 gambar citra (di-resize ke `128x128`) menjadi vektor numerik **32 dimensi** melalui fungsi `extract_color_features` (20 fitur), `extract_texture_glcm` (5 fitur), `extract_shape_hu_moments` (7 fitur), dan `extract_all_features`. |
| [`src/model_trainer.py`](src/model_trainer.py) | Berisi fungsi `compute_pca_2d` (reduksi 32 fitur ke 2 komponen utama PC1 & PC2) dan `train_and_evaluate_models` (melatih SVM RBF & Random Forest serta menghitung Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix). |
| [`src/visualizer.py`](src/visualizer.py) | Kumpulan fungsi pembuat 5 grafik visualisasi beresolusi tinggi (300 DPI) menggunakan Matplotlib & Seaborn untuk disimpan ke folder `output_figures/`. |

### 3. Folder Data, Model & Output Grafik

| File / Folder | Fungsi / Kegunaan |
|---|---|
| [`dataset/`](dataset/) | Folder penyimpanan dataset citra hama (split `train/`, `valid/`, `test/` berformat YOLO lengkap dengan `images/`, `labels/`, dan [`dataset/data.yaml`](dataset/data.yaml)). *Catatan: file `heart_disease.csv` & `insurance.csv` di dalamnya tidak dipakai oleh proyek ini, dan jika `dataset/` lokal tidak ada, kode otomatis fallback ke `../dataset`.* |
| [`models/model_hama.joblib`](models/model_hama.joblib) | File **model AI yang sudah dilatih dan siap pakai**. Di dalamnya tersimpan dictionary berisi `scaler` (`StandardScaler`), `model` terlatih, `class_names` (Inggris), dan `class_names_id` (Indonesia). Dipakai langsung oleh `app_gui.py` dan `predict.py`. |
| [`output_figures/`](output_figures/) | Folder output berisi 5 grafik PNG hasil eksekusi pipeline:<br>• `1_ekstraksi_fitur_sampel.png`: Citra asli, histogram HSV, heatmap GLCM, & kontur Otsu.<br>• `2_visualisasi_pca_2d.png`: Sebaran klaster 12 kelas pada ruang 2D PCA.<br>• `3_confusion_matrix_perbandingan.png`: Confusion matrix SVM vs Random Forest.<br>• `4_perbandingan_performa_model.png`: Bar chart perbandingan Akurasi, Presisi, Recall, & F1.<br>• `5_hasil_prediksi_sampel.png`: Grid 8 sampel citra uji dengan status `[BENAR]` / `[SALAH]`. |

### 4. Folder [`tests/`](tests/) — Pengujian Unit (Unit Test)

| File | Fungsi / Kegunaan |
|---|---|
| [`tests/test_dataset_loader.py`](tests/test_dataset_loader.py) | Menguji apakah `src/dataset_loader.py` bisa membaca 12 kelas dan memuat sampel gambar & label dengan benar. |
| [`tests/test_feature_extractor.py`](tests/test_feature_extractor.py) | Menguji `src/feature_extractor.py` pada citra sintetis `128x128` untuk memastikan jumlah fitur pas (32 fitur: 20 warna + 5 GLCM + 7 Hu Moments) dan bebas nilai `NaN`/`Inf`. |
| [`tests/test_model_trainer.py`](tests/test_model_trainer.py) | Menguji `compute_pca_2d` dan `train_and_evaluate_models` pada data acak sintetis agar pipeline pelatihan & metrik evaluasi berjalan tanpa error. |
| [`tests/test_visualizer.py`](tests/test_visualizer.py) | Menguji semua 5 fungsi plot di `src/visualizer.py` menggunakan gambar dummy. |

### 5. Folder [`docs/`](docs/), [`scripts/`](scripts/) & [`cache/`](cache/)

| File / Folder | Fungsi / Kegunaan |
|---|---|
| [`docs/Panduan_Lengkap_dan_Tanya_Jawab_Dosen.pdf`](docs/Panduan_Lengkap_dan_Tanya_Jawab_Dosen.pdf) | Dokumen PDF panduan presentasi & tanya jawab sidang (Q&A dosen, alur presentasi 5 menit, dan penjelasan teori). |
| [`docs/Panduan_Lengkap_dan_Tanya_Jawab_Dosen.docx`](docs/Panduan_Lengkap_dan_Tanya_Jawab_Dosen.docx) | Versi Microsoft Word sumber dari file PDF panduan sidang di atas. |
| [`scripts/generate_notebook.py`](scripts/generate_notebook.py) | Script Python generator untuk membuat ulang `deteksi_hama_sayuran.ipynb` secara otomatis. |
| [`scripts/generate_detailed_guide_pdf.py`](scripts/generate_detailed_guide_pdf.py) | Script Python generator untuk menyusun ulang dokumen panduan di `docs/`. |
| [`cache/`](cache/) | Menyimpan `.cache_index_train.json` & `.cache_index_valid.json` buatan `dataset_loader.py` agar pembacaan ribuan path gambar instan. Aman dihapus jika ingin scan ulang dataset. |

---

## 🛠️ Tahapan Pembuatan Proyek (Dari Nol Hingga Selesai)

### Tahap 1: Menentukan Topik & Mengumpulkan Dataset
1. Menentukan masalah klasifikasi citra sesuai panduan mata kuliah (`Contoh Proyek PPOLA.pdf`), yaitu klasifikasi **12 jenis hama tanaman sayuran**.
2. Mengumpulkan dataset citra hama beranotasi format YOLO (`train`, `valid`, `test`) beserta `data.yaml` yang berisi daftar 12 kelas.
3. Menempatkan dataset ke folder `dataset/` (atau `../dataset`).

### Tahap 2: Membangun Modul Pemuat Dataset (`src/dataset_loader.py`)
1. Membuat `get_class_names()` untuk membaca daftar 12 kelas dari `data.yaml`.
2. Membuat `load_dataset_samples()` untuk memasangkan file gambar (`images/`) dengan label kelas pada file `.txt` (`labels/`), lalu melakukan *balanced sampling* (`max_samples_per_class`, misal 35 latih & 12 uji per kelas) agar jumlah data tiap kelas seimbang.
3. Menambahkan cache indeks ke `cache/.cache_index_*.json` agar proses load berikutnya instan, serta mengujinya dengan [`tests/test_dataset_loader.py`](tests/test_dataset_loader.py).

### Tahap 3: Merancang Ekstraksi Fitur Citra (`src/feature_extractor.py`)
Karena memakai pengenalan pola klasik, setiap gambar diubah menjadi **32 angka fitur**:
1. **Normalisasi Ukuran:** Resize citra seragam menjadi `128 x 128` piksel.
2. **Fitur Warna (20 fitur):** `mean` dan `std` kanal BGR (6) & HSV (6), plus histogram 8-bin kanal Hue (8).
3. **Fitur Tekstur GLCM (5 fitur):** Kuantisasi citra keabuan ke 16 level, lalu hitung *Contrast, Dissimilarity, Homogeneity, Energy,* dan *Correlation*.
4. **Fitur Bentuk Hu Moments (7 fitur):** *Gaussian Blur* + *Otsu Thresholding* untuk memisahkan siluet hama, lalu hitung 7 *Hu Invariant Moments* logaritmik.
5. Menguji kebenaran dimensi & nilai fitur lewat [`tests/test_feature_extractor.py`](tests/test_feature_extractor.py).

### Tahap 4: Standardisasi Fitur & Reduksi Dimensi PCA (`main.py` & `src/model_trainer.py`)
1. Mengekstrak matriks fitur `X_train_raw` dan `X_test_raw` dari seluruh sampel.
2. Melakukan standardisasi dengan `StandardScaler` (**di-fit hanya pada data latih**) agar skala seluruh fitur seragam dan bebas *data leakage*.
3. Mereduksi 32 dimensi menjadi 2D (`PC1` & `PC2`) menggunakan `compute_pca_2d` untuk memetakan sebaran klaster tiap kelas.

### Tahap 5: Pelatihan & Evaluasi Model (`src/model_trainer.py`)
1. Melatih dan membandingkan **Support Vector Machine (SVM - RBF)** dan **Random Forest Classifier** pada data uji yang sama.
2. Mengukur performa dengan metrik **Accuracy, Precision, Recall, F1-Score** (weighted), dan **Confusion Matrix**.
3. Menguji modul training & PCA menggunakan [`tests/test_model_trainer.py`](tests/test_model_trainer.py).

### Tahap 6: Visualisasi Grafik Laporan (`src/visualizer.py` → `output_figures/`)
1. Membuat 5 grafik resolusi 300 DPI untuk dokumentasi & presentasi (alur fitur sampel, PCA 2D, confusion matrix, bar chart metrik, dan grid prediksi).
2. Menguji modul plot lewat [`tests/test_visualizer.py`](tests/test_visualizer.py), lalu menjalankan [`main.py`](main.py).

### Tahap 7: Menyimpan Model & Membuat Aplikasi Prediksi (`models/model_hama.joblib`, `predict.py`, `app_gui.py`)
1. Menyimpan model terbaik beserta `scaler` dan kamus nama hama Indonesia ke [`models/model_hama.joblib`](models/model_hama.joblib).
2. Membuat [`predict.py`](predict.py) untuk pengujian cepat via terminal (menampilkan prediksi + Top-3 probabilitas).
3. Membuat [`app_gui.py`](app_gui.py) berbasis Tkinter agar pengguna dapat memilih foto lewat tombol klik dan melihat hasil prediksi serta nilai fitur matematisnya.

### Tahap 8: Menyusun Notebook Interaktif & Panduan Sidang
1. Menggunakan [`scripts/generate_notebook.py`](scripts/generate_notebook.py) untuk membuat [`deteksi_hama_sayuran.ipynb`](deteksi_hama_sayuran.ipynb).
2. Menggunakan [`scripts/generate_detailed_guide_pdf.py`](scripts/generate_detailed_guide_pdf.py) untuk membuat panduan presentasi dan tanya jawab dosen di [`docs/`](docs/).
3. Menulis dokumentasi lengkap di [`README.md`](README.md).

---

## 🚀 Cara Menjalankan & Menguji Aplikasi

### 1. Aplikasi Desktop GUI (Paling Mudah)
```bash
py -3.11 app_gui.py
```
- Klik **"📁 Pilih / Upload Foto Hama (.jpg, .png)"** untuk menguji foto sendiri, atau **"🎲 Uji Sampel Acak dari Dataset"**.

### 2. Prediksi Melalui Terminal (`predict.py`)
```bash
# Uji gambar tertentu:
py -3.11 predict.py "path/ke/foto_hama.jpg"

# Atau uji otomatis 1 sampel acak dari dataset test:
py -3.11 predict.py
```

### 3. Menjalankan Ulang Pipeline Training & Visualisasi (`main.py`)
```bash
py -3.11 main.py
```

### 4. Menjalankan Semua Unit Test
```bash
py -3.11 tests/test_dataset_loader.py
py -3.11 tests/test_feature_extractor.py
py -3.11 tests/test_model_trainer.py
py -3.11 tests/test_visualizer.py
```

### 5. Jupyter Notebook / Google Colab
Buka [`deteksi_hama_sayuran.ipynb`](deteksi_hama_sayuran.ipynb) dan jalankan seluruh sel secara berurutan. Pada **Bagian 9**, gunakan `prediksi_gambar_hama(path_foto)` untuk menguji gambar baru.

---

## 📊 Ringkasan Hasil Evaluasi

| Model Pengenal Pola | Akurasi | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
|---|:---:|:---:|:---:|:---:|
| **Support Vector Machine (SVM - RBF Kernel)** | 16.67% | 15.67% | 16.67% | 15.61% |
| **Random Forest Classifier (Ensemble)** | **18.06%** | 14.72% | **18.06%** | **15.86%** |

*Catatan Analisis:*
- Pada klasifikasi 12 kelas, peluang tebakan acak (*random baseline*) adalah **8.33%**, sehingga kedua model berhasil melampaui performa acak (lebih dari 2× lipat pada Random Forest).
- Kelas dengan warna dan bentuk khas seperti *Bees* dan *Earthworms* lebih mudah dikenali dibandingkan serangga kecil yang warnanya mirip latar dedaunan.
- Seluruh grafik analisis tersimpan pada folder [`output_figures/`](output_figures/).
