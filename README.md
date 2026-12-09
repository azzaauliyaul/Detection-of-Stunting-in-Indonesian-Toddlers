# KLASIFIKASI STATUS GIZI UNTUK DETEKSI STUNTING PADA BALITA DI INDONESIA

Repository ini berisi dokumentasi dan implementasi eksperimen Machine Learning untuk klasifikasi status gizi dan deteksi dini stunting pada balita di Indonesia berdasarkan parameter antropometri.

Proyek ini dikembangkan dengan mengimplementasikan beberapa algoritma Machine Learning, mulai dari model dasar (*Baseline Model*), model adnavce Advanced *Tree-Based Model*, hingga *Deep Learning Model*.

Seluruh tahapan pengembangan mengikuti siklus hidup Machine Learning **L-M-O-P (Learning Problem, Model Design, Optimization, Predict & Evaluate)** untuk memastikan proses eksperimen dilakukan secara sistematis, terukur, dan dapat dievaluasi.

---

## ANGGOTA TIM / KELOMPOK

**Nama Kelompok: 9**

| No. | Nama Anggota | NIM |
|:---:|:---|:---:|
| 1. | Azza Auliyaul Fitri | 244311006 |
| 2. | Edwin Nur Cahyo | 244311012 |

---

## RINGKASAN PROYEK

Stunting merupakan salah satu permasalahan kesehatan yang berkaitan dengan gangguan pertumbuhan pada anak akibat kekurangan gizi kronis. Deteksi dini diperlukan agar balita yang mengalami gangguan pertumbuhan dapat memperoleh perhatian dan penanganan lebih lanjut.

Proyek ini bertujuan mengembangkan model klasifikasi berbasis Machine Learning yang dapat membantu mengidentifikasi status gizi balita berdasarkan parameter antropometri.

Model dikembangkan untuk mengklasifikasikan status gizi ke dalam empat kategori:

1. **Normal**
2. **Stunted**
3. **Severely Stunted**
4. **Tinggi**

Eksperimen dilakukan dengan membandingkan beberapa pendekatan algoritma untuk mengetahui model yang memberikan performa terbaik berdasarkan metrik evaluasi klasifikasi.

Pendekatan yang digunakan meliputi:

- **Baseline Model:** Decision Tree sebagai model awal yang sederhana dan mudah diinterpretasikan.
- **Advanced Tree-Based Model:** Random Forest, XGBoost, dan LightGBM untuk mempelajari pola hubungan non-linear pada data tabular.
- **Deep Learning Model:** Multilayer Perceptron (MLP) untuk mempelajari pola dan representasi fitur melalui jaringan saraf tiruan.

Hasil pengembangan diharapkan dapat menjadi dasar instrumen pendukung keputusan (*Decision Support System*) bagi kader posyandu dan tenaga kesehatan, bukan sebagai pengganti diagnosis medis.

---

## TUJUAN PROYEK

1. **Pengembangan Model Klasifikasi:** Mengembangkan model Machine Learning untuk mengklasifikasikan status gizi balita berdasarkan parameter antropometri.

2. **Perbandingan Algoritma:** Membandingkan performa beberapa algoritma Machine Learning dan Deep Learning untuk menentukan pendekatan yang paling sesuai.

3. **Penanganan Class Imbalance:** Mengidentifikasi dan menangani ketidakseimbangan distribusi kelas agar model tidak hanya berfokus pada kelas mayoritas.

4. **Optimasi Performa Model:** Melakukan optimasi hyperparameter untuk meningkatkan kemampuan generalisasi model terhadap data yang belum pernah dilihat.

5. **Evaluasi Berorientasi Kesehatan:** Memprioritaskan Macro F1-Score dan Recall, khususnya pada kategori stunted dan severely stunted, untuk membantu meminimalkan kesalahan klasifikasi kasus yang membutuhkan perhatian lebih lanjut.

6. **Decision Support System:** Mengembangkan dasar sistem pendukung keputusan berbasis data untuk membantu proses identifikasi awal status gizi balita.

---

## METODOLOGI PENGEMBANGAN (L-M-O-P)

Pengembangan proyek mengikuti empat tahapan utama dalam siklus hidup Machine Learning.

### 1. Learning Problem

Tahap ini berfokus pada perumusan permasalahan pembelajaran, meliputi:

- Identifikasi permasalahan stunting pada balita.
- Penentuan tujuan klasifikasi status gizi.
- Identifikasi variabel atau fitur antropometri yang digunakan.
- Penentuan target klasifikasi dengan empat kategori status gizi.
- Identifikasi karakteristik dan distribusi dataset.
- Penentuan metrik evaluasi yang sesuai dengan kebutuhan klasifikasi kesehatan.

### 2. Model Design

Tahap ini berfokus pada perancangan dan pembangunan model, meliputi:

- Exploratory Data Analysis (EDA).
- Data preprocessing dan pembersihan data.
- Encoding variabel kategorikal.
- Pembagian dataset menjadi data training, validation, dan testing.
- Pembangunan Baseline Model menggunakan Decision Tree.
- Pengembangan Advanced Tree-Based Model menggunakan Random Forest, XGBoost, dan LightGBM.
- Pengembangan Deep Learning Model menggunakan Multilayer Perceptron (MLP).

### 3. Optimization

Tahap optimasi bertujuan meningkatkan performa dan kemampuan generalisasi model melalui:

- Evaluasi performa awal setiap model.
- Penanganan ketidakseimbangan kelas (*Class Imbalance Handling*).
- Hyperparameter tuning.
- Perbandingan konfigurasi model.
- Analisis feature importance.
- Pemilihan model berdasarkan metrik evaluasi yang relevan.

### 4. Predict & Evaluate

Tahap akhir berfokus pada pengujian dan evaluasi model, meliputi:

- Pengujian menggunakan data testing.
- Perhitungan Accuracy, Precision, Recall, dan F1-Score.
- Evaluasi menggunakan Macro F1-Score.
- Analisis Confusion Matrix.
- Perbandingan performa antaralgoritma.
- Analisis kesalahan prediksi (*Error Analysis*).
- Evaluasi kemampuan model dalam mengidentifikasi kategori stunted dan severely stunted.

---

## SUMBER DATASET

Dataset yang digunakan merupakan dataset sekunder publik yang diperoleh melalui Kaggle.

| Informasi | Keterangan |
|---|---|
| Nama Dataset | Stunting Balita Detection (121k rows) |
| Kreator | Rendi Putra |
| Jumlah Data | 120.999 observasi |
| Jenis Data | Data tabular antropometri |
| Sumber | Kaggle |

**Tautan Dataset:** [Stunting Balita Detection (121k rows)](https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows)

Dataset digunakan sebagai sumber data untuk proses eksplorasi, preprocessing, pelatihan, optimasi, dan evaluasi model klasifikasi.

---

## ALGORITMA MACHINE LEARNING

Proyek ini menggunakan tiga pendekatan pemodelan untuk membandingkan kemampuan algoritma dalam menyelesaikan permasalahan klasifikasi multikelas.

| Tahapan | Algoritma | Tujuan |
|---|---|---|
| Baseline | Decision Tree | Menjadi acuan performa awal dan interpretasi model. |
| Advanced | Random Forest | Menggabungkan beberapa decision tree untuk meningkatkan stabilitas prediksi. |
| Advanced | XGBoost | Mempelajari pola data melalui pendekatan gradient boosting. |
| Advanced | LightGBM | Mengoptimalkan proses boosting untuk klasifikasi data tabular. |
| Deep Learning | Multilayer Perceptron (MLP) | Mempelajari pola kompleks melalui jaringan saraf tiruan. |

---

## METRIK EVALUASI

Evaluasi model dilakukan menggunakan beberapa metrik klasifikasi untuk mendapatkan gambaran performa secara menyeluruh.

| Metrik | Kegunaan |
|---|---|
| Accuracy | Mengukur proporsi prediksi yang benar dari seluruh data. |
| Precision | Mengukur ketepatan prediksi pada setiap kelas. |
| Recall | Mengukur kemampuan model dalam menemukan seluruh data aktual pada setiap kelas. |
| F1-Score | Mengukur keseimbangan antara Precision dan Recall. |
| Macro F1-Score | Mengukur rata-rata F1-Score seluruh kelas dengan bobot yang sama. |
| Confusion Matrix | Mengidentifikasi pola prediksi benar dan kesalahan klasifikasi. |

**Fokus evaluasi:** Macro F1-Score dan Recall pada kategori stunted serta severely stunted, sehingga performa model tidak hanya dinilai berdasarkan kelas mayoritas.

---

## STRUKTUR REPOSITORY

Dokumentasi dan laporan proyek disimpan dalam direktori `docs/`, sedangkan eksperimen Machine Learning disimpan dalam direktori `notebook/`.

```text
Detection-of-Stunting-in-Indonesian-Toddlers/
├── data/
│   ├── data_balita.csv                      # dataset mentah
│   ├── preprocessed_stunting_data.joblib    # data hasil preprocessing
│   └── dl_optimization_experiments.csv      # log eksperimen optimasi deep learning
├── docs/
│   ├── 09_LAMPIRAN_B.md
│   ├── 09_minggu9.md
│   └── Laporan_Proyek_ML_LMOP.md            # laporan proyek
├── img/                                     # visualisasi 
├── misclassified/                           # kesalahan deteksi per model
├── models/
│   ├── baseline_decision_tree.joblib
│   ├── tuned_random_forest.joblib
│   ├── tuned_xgboost.joblib
│   ├── tuned_lightgbm.joblib
│   └── mlp_stunting_final.keras
├── notebook/
│   ├── 01_learning_problem_eda.ipynb          # [L] definisi masalah & EDA
│   ├── 02_data_preparation.ipynb              # [L] preprocessing, simpan .joblib
│   ├── 03_baseline_decision_tree.ipynb        # [M] baseline Decision Tree
│   ├── 03_baseline_decision_tree_tuning.ipynb # [M+O] tuning Decision Tree
│   ├── 03_model_design_advanced_ml.ipynb      # [M] Random Forest, XGBoost, LightGBM
│   ├── 04_deep_learning_design.ipynb          # [M] desain MLP
│   ├── 04_tuning_advanced_ml.ipynb            # [O] tuning model advanced ML
│   ├── 05_deep_learning_optimization.ipynb    # [O] optimasi deep learning
│   └── 06_predict_and_evaluate.ipynb          # [P] prediksi, evaluasi, perbandingan model
├── README.md
├── app.py                                   # web interaktif (Streamlit) untuk model terbaik
└── requirements.txt
```


---

## DOKUMENTASI PROYEK

Dokumentasi utama proyek dapat ditemukan pada direktori `docs/`.

| Berkas | Deskripsi |
|---|---|
| [09_LAMPIRAN_B.md](docs/09_LAMPIRAN_B.md) | Dokumen pengajuan ide proyek yang mencakup rumusan masalah, tujuan klasifikasi, dataset, rencana eksperimen, keterkaitan dengan SDG 3, dan mitigasi risiko etika. |
| [09_minggu9.md](docs/09_minggu9.md) | Dokumentasi panduan tugas dan kriteria checkpoint tahap awal untuk perumusan Learning Problem. |
| [Laporan_Proyek_ML_LMOP.md](docs/Laporan_Proyek_ML_LMOP.md) | Laporan utama proyek yang mendokumentasikan tahapan Learning Problem, Model Design, Optimization, serta Predict & Evaluate. |

**Laporan lengkap:** [Laporan Proyek Machine Learning - L-M-O-P](docs/Laporan_Proyek_ML_LMOP.md)

---

## KETERKAITAN DENGAN SUSTAINABLE DEVELOPMENT GOALS (SDGs)

Proyek ini mendukung **Sustainable Development Goal 3 (Good Health and Well-Being)**, khususnya Target 3.2 yang berfokus pada upaya mengakhiri kematian yang dapat dicegah pada bayi baru lahir dan anak di bawah lima tahun.

Melalui pemanfaatan Machine Learning, proyek ini diharapkan dapat memberikan kontribusi dalam pengembangan teknologi pendukung identifikasi awal status gizi balita serta meningkatkan pemanfaatan data dalam bidang kesehatan.

---

## ETIKA DAN BATASAN PENGGUNAAN

Pengembangan model memperhatikan beberapa aspek etika berikut:

- Model digunakan sebagai instrumen pendukung keputusan, bukan pengganti diagnosis tenaga medis.
- Hasil prediksi perlu ditindaklanjuti dengan pengukuran antropometri dan pemeriksaan sesuai standar kesehatan.
- Kesalahan prediksi, khususnya false negative pada kategori stunted dan severely stunted, menjadi perhatian dalam evaluasi.
- Penggunaan data harus memperhatikan privasi dan keamanan informasi.
- Hasil klasifikasi tidak boleh dijadikan satu-satunya dasar dalam menentukan tindakan medis.

---

## TEKNOLOGI YANG DIGUNAKAN

Proyek dikembangkan menggunakan ekosistem Python dan pustaka Machine Learning untuk pengolahan data, pembangunan model, serta evaluasi eksperimen.

| Teknologi / Library | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama. |
| Pandas | Manipulasi dan pengolahan data. |
| NumPy | Komputasi numerik. |
| Matplotlib | Visualisasi data dan hasil eksperimen. |
| Seaborn | Visualisasi statistik. |
| Scikit-learn | Preprocessing, pemodelan, dan evaluasi Machine Learning. |
| XGBoost | Implementasi algoritma gradient boosting. |
| LightGBM | Implementasi algoritma Light Gradient Boosting Machine. |
| TensorFlow / Keras | Pengembangan model Deep Learning. |

---

## CARA MENJALANKAN PROYEK

1. Clone repository:

```bash
git clone https://github.com/azzaauliyaul/Detection-of-Stunting-in-Indonesian-Toddlers.git
```

2. Masuk ke direktori proyek:

```bash
cd Detection-of-Stunting-in-Indonesian-Toddlers
```

3. Instal library yang dibutuhkan sesuai dependensi notebook:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm tensorflow
```

4. Siapkan dataset dari [Kaggle](https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows).

5. Buka notebook menggunakan Jupyter Notebook atau Google Colab.

6. Jalankan setiap notebook secara berurutan sesuai tahapan eksperimen.

---

## LISENSI DAN PENGGUNAAN

Proyek ini dikembangkan untuk kepentingan akademik dan pembelajaran dalam bidang Machine Learning, khususnya penerapan algoritma klasifikasi untuk analisis status gizi balita.

Penggunaan dataset mengikuti ketentuan lisensi dan kebijakan yang ditetapkan oleh pemilik dataset di Kaggle.

---

**Dikembangkan oleh Kelompok 9**  
**Program Studi Teknologi Rekayasa Perangkat Lunak**  
**Politeknik Negeri Madiun**
