## INFORMASI PROYEK

**Judul Proyek:**  
Klasifikasi Status Gizi Untuk Deteksi Stunting pada Balita di Indonesia

- **Nama Mahasiswa:** Azza Auliyaul Fitri & Edwin Nur Cahyo
- **NIM:** 244311006 & 244311012
- **Program Studi:** Teknologi Rekayasa Perangkat Lunak
- **Mata Kuliah:** Data Science
- **Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
- **Tahun Akademik:** 2026, Semester 5
- **Link GitHub Repository:** [[https://github.com/azzaauliyaul/Detection-of-Stunting-in-Indonesian-Toddlers](https://github.com/azzaauliyaul/Detection-of-Stunting-in-Indonesian-Toddlers.git)]
- **Link Video Pembahasan:** [URL Video (YouTube/Drive)]
- **SDG yang Dipilih:** SDG 3 - Kehidupan Sehat dan Sejahtera
- **Target SDG yang Relevan:** Target 3.2 - Mengakhiri kematian bayi dan balita yang dapat dicegah, serta mengeliminasi segala bentuk malnutrisi pada balita pada tahun 2030.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Stunting merupakan salah satu ancaman terbesar terhadap perkembangan modal manusia di Indonesia. Gangguan pertumbuhan linier kronis pada masa balita tidak hanya menghambat perkembangan fisik, tetapi juga menyebabkan penurunan kapasitas kognitif permanen, kerentanan terhadap penyakit metabolik saat dewasa, serta penurunan produktivitas ekonomi jangka panjang. Menurut Febriyanti, Kusrini, dan Hartanto (2025) dalam penelitian Analisis Perbandingan Algoritma SVM, Random Forest dan Logistic Regression untuk Prediksi Stunting Balita, parameter antropometri seperti usia, berat badan, dan tinggi badan merupakan indikator fisis fundamental yang sangat efektif dimodelkan untuk mendeteksi deviasi pertumbuhan serta mengklasifikasikan risiko stunting pada balita.

Salah satu pendekatan yang dapat digunakan adalah Machine Learning, yaitu dengan memanfaatkan data rekam medis historis untuk memetakan hubungan kompleks antara parameter antropometri dan kategori status gizi. Penelitian Bimawan, Astuti, dan Arsi (2024) melalui Comparison of Random Forest, K-Nearest Neighbor, Decision Tree, and XGBoost Algorithms for Detecting Stunting in Toddlers menunjukkan bahwa algoritma pembelajaran mesin mampu mengenali pola pertumbuhan balita secara akurat pada dataset besar.

Dengan hal itu, proyek ini memiliki tujuan untuk mengembangkan dan membandingkan tiga model, yaitu Multinomial Logistic Regression, LightGBM Classifier, dan Multilayer Perceptron (MLP), untuk mengklasifikasikan status gizi balita ke dalam empat kategori (Normal, Stunted, Severely Stunted, dan Tinggi). Dataset utama terdiri atas 121.000 observasi balita di Indonesia, dengan variabel umur (bulan), jenis kelamin, tinggi badan (cm), dan label status gizi. Hasil penelitian diharapkan dapat menjadi instrumen pendukung keputusan (decision support system) bagi kader posyandu dan tenaga kesehatan dalam mitigasi stunting yang cepat, objektif, dan presisi, serta mendukung pencapaian SDG 3 (Kehidupan Sehat dan Sejahtera), khususnya Target 3.2 dalam mengakhiri masalah malnutrisi pada balita.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 3 - Kehidupan Sehat dan Sejahtera |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | Target 3.2 - Mengakhiri kematian bayi dan balita yang dapat dicegah, serta mengeliminasi segala bentuk malnutrisi pada balita pada tahun 2030. |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Gangguan pertumbuhan kronis (stunting) masih menjadi permasalahan kesehatan anak yang serius di Indonesia. Kader posyandu dan tenaga kesehatan di fasilitas primer membutuhkan sarana yang dapat membantu klasifikasi status gizi balita secara cepat dan konsisten berdasarkan data antropometri, guna menghindari kesalahan pencatatan manual serta mencegah keterlambatan intervensi gizi pada balita.  |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Model Machine Learning dan Deep Learning mampu mengenali pola pertumbuhan tersebut dari data historis skala besar secara instan, objektif, dan konsisten. Model berperan sebagai clinical decision support system dalam mengklasifikasikan status gizi ke dalam 4 kategori (Normal, Stunted, Severely Stunted, dan Tinggi) untuk mempercepat rujukan medis dan penanganan gizi |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Kontribusi proyek dilihat dari kemampuan model dalam mengklasifikasikan status gizi balita dengan tingkat akurasi yang terukur melalui Macro F1-Score dan Recall, khususnya dalam mengenali kategori stunting dan severely stunted. Hasilnya diharapkan dapat menjadi informasi pendukung bagi kader kesehatan dalam penentuan prioritas intervensi gizi anak. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | Kesalahan prediksi, khususnya false negative (balita stunting terprediksi normal), dapat menyebabkan keterlambatan penanganan medis yang berdampak pada tumbuh kembang anak. Oleh karena itu, hasil prediksi model perlu disertai evaluasi berbasis recall, dan tidak digunakan sebagai satu-satunya penentu diagnosis medis tanpa konfirmasi tenaga kesehatan. |

**Sumber ide:** Ide ini berasal dari permasalahan klasifikasi gizi balita di posyandu yang masih sering dilakukan secara manual menggunakan tabel kurva standar pertumbuhan fisik. dari permasalahan tersebut penerapan model klasifikasi machine learning dapat digunakan untuk membantu proses deteksi risiko stunting secara lebih cepat dan konsisten.

### 2.3 Ringkasan Alur Lifecycle Proyek
Proyek ini dijalankan mengikuti kerangka kerja Machine Learning Lifecycle (L-M-O-P) secara terstruktur dan bertahap. Pada tahap Learning Problem (L), masalah dirumuskan sebagai tugas klasifikasi multi-kelas untuk memprediksi status gizi balita menggunakan dataset dengan metrik keberhasilan utama berupa Macro F1-Score dan Recall pada kategori stunting. Pada tahap Model Design (M), dirancang tiga model komparatif yang meliputi Decision Tree sebagai model dasar linear, LightGBM Classifier sebagai model advanced berbasis gradient boosting, dan Multilayer Perceptron (MLP) sebagai model deep learning berlapis. Pada tahap Optimization (O), dilakukan penanganan ketidakseimbangan kelas menggunakan class weights, penyetelan hyperparameter (seperti learning rate dan kedalaman pohon), serta penerapan teknik regularisasi (dropout dan batch normalization) untuk menjaga kestabilan konvergensi. Pada tahap Predict & Evaluate (P), performa ketiga model diuji pada data uji independen (unseen test set) menggunakan matriks konfusi dan metrik evaluasi terkait. Apabila evaluasi pada tahap P menemukan tingginya angka false negative pada kelas balita berisiko, iterasi perbaikan akan dilakukan kembali ke tahap L/O melalui penyesuaian strategi pembobotan sampel atau penataan ulang fungsi objektif sebelum model akhir ditetapkan.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
Tuliskan 2–4 pernyataan masalah yang jelas dan spesifik.

**Contoh (universal):**
1. Model perlu mampu memprediksi nilai target dengan akurasi tinggi
2. Sistem harus dapat mengidentifikasi pola pada citra secara otomatis
3. Dataset memiliki noise sehingga perlu preprocessing yang tepat
4. Dibutuhkan model deep learning yang mampu belajar representasi fitur kompleks

**[Tulis problem statements Anda di sini]**
1. Model klasifikasi perlu mampu memprediksi status gizi balita (Normal, Stunted, Severely Stunted, Tinggi) secara akurat dan konsisten berdasarkan data antropometri dasar.
2. Dataset berpotensi mengalami ketidakseimbangan kelas (class imbalance) sehingga membutuhkan teknik optimasi dan preprocessing yang tepat.
3. Diperlukan model pembelajaran mesin yang memiliki sensitivitas (recall) tinggi pada kelas stunted untuk meminimalkan risiko false negative dalam intervensi medis.
4. Dibutuhkan model komparatif yang andal untuk dijadikan dasar instrumen pendukung keputusan bagi tenaga kesehatan.

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | **Target Kategori** : Status gizi balita yang terbagi dalam 4 kelas multikelas(Normal, Stunted, Severely Stunted, dan Tinggi). <br>**Jenis Tugas**: Klasifikasi Multi-Kelas (Multi-Class Classification) berbasis Supervised Learning. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | **Fungsi Kerugian (Loss Function)**: Meminimalkan Categorical Cross-Entropy / Log Loss. <br> **Metrik Keberhasilan** : <br>•Macro F1-Score: Mengukur keseimbangan performa & sensitivitas 4 kelas target. <br>•Recall: Meminimalkan angka false negative. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | **Sumber Data kaggle** : Stunting Balita Detection 121k rows oleh Rendi Putra. <br>**Jenis & Ukuran Data**: Data kuantitatif terstruktur (tabular) berjumlah 121.000 observasi. <br>**Asumsi Data**: <br>• Data diasumsikan i.i.d. (independent and identically distributed) antar-sampel individu balita. <br>• Train/Test Split: Menggunakan Stratified Sampling (misal: 80% train, 20% test) untuk menjaga rasio distribusi 4 kelas target tetap konsisten antara data latih dan data uji.|

### 3.3 Goals

1. **Membangun Model Klasifikasi Multi-Kelas yang Akurat dan Sensitif:** Mengembangkan model *Machine Learning* untuk mengklasifikasikan status gizi balita (*Normal*, *Stunted*, *Severely Stunted*, dan *Tinggi*) berdasarkan indikator antropometri (umur, tinggi badan, dan jenis kelamin) dan meminimalkan kesalahan deteksi (*false negative*).
2. **Evaluasi Komparatif Lima Pendekatan Model:** Mengukur dan membandingkan performa lima algoritma yang terbagi ke dalam tiga tingkatan kompleksitas: *Baseline Model* (**decision tree**), *Advanced Tree-Based Models* (**Random Forest Classifier**, **XGBoost Classifier**, dan **LightGBM Classifier**), serta *Deep Learning Model* (**Multilayer Perceptron / MLP**).
3. **Menentukan Model Optimal Berdasarkan Metrik Medis dan Efisiensi:** Memilih arsitektur model terbaik melalui evaluasi komprehensif (*Confusion Matrix*, *Macro F1-Score*, *Recall*, *Precision*, serta waktu pelatihan) dengan menerapkan penanganan ketidakseimbangan kelas (*class imbalance*).
4. **Menghasilkan Pipeline yang Reproducible dan Terstandar:** Membangun alur pemrosesan data (*preprocessing*, *stratified splitting*, *scaling*, dan *training*) yang terdokumentasi secara sistematis berdasarkan siklus hidup L-M-O-P sehingga dapat direplikasi dan diintegrasikan di masa depan.
5. **Kontribusi terhadap Pencapaian SDG 3 (Target 3.2):** Menghasilkan purwarupa instrumen pendukung keputusan (*clinical decision support system*) yang dapat dimanfaatkan oleh kader posyandu dan tenaga kesehatan untuk mendeteksi risiko *stunting* secara cepat, objektif, dan presisi, guna mendukung upaya mengakhiri segala bentuk malnutrisi pada balita pada tahun 2030.

---

### 3.4 Solution Approach **[M]**

#### **Model 1 – Baseline Model**
**Model yang dipilih:** **Decission tree**

**Alasan Pemilihan:**
- **Baseline Berbasis Aturan:** *Decision Tree* membagi data secara bertahap dengan ambang (*threshold*) pada satu fitur dalam satu waktu, dan langsung menangani klasifikasi 4 kategori status gizi tanpa asumsi linearitas.
- **Sesuai Karakteristik Data:** Data hanya memiliki tiga fitur (umur, jenis kelamin, tinggi badan), dan status gizi bergantung pada tinggi badan *relatif terhadap umur dan jenis kelamin*. Pola ambang bertingkat ini sesuai dengan cara kerja pohon keputusan, termasuk interaksi antar fitur yang tidak dapat ditangkap batas keputusan linear.
- **Interpretabilitas dan Efisiensi:** Aturan pemisahan dapat dibaca langsung, dan pelatihannya sangat cepat (sekitar 0,02 detik pada 27.597 data latih).
- **Pembanding Awal:** Hasilnya menjadi acuan (*benchmark*) untuk menilai apakah model yang lebih kompleks, seperti *Random Forest*, memberi peningkatan yang berarti dalam mengurangi *overfitting* pohon tunggal.

---

#### **Model 2 – Advanced / ML Model**
**Model yang dipilih:** Pendekatan *Tree-Based Ensemble Learning* yang membandingkan tiga algoritma sekaligus, yaitu **Random Forest Classifier**, **XGBoost Classifier**, dan **LightGBM Classifier**.

**Alasan Pemilihan:**
- **Kemampuan Memetakan Hubungan Non-Linear:** Pertumbuhan balita mengikuti kurva standar WHO (Z-score) yang bersifat sangat non-linear (misalnya, tinggi badan tertentu bisa tergolong *Normal* pada usia 12 bulan, namun tergolong *Stunted* pada usia 24 bulan). Algoritma berbasis pohon keputusan (*decision tree*) sangat unggul dalam memetakan aturan batas (*threshold*) bersyarat seperti ini.
- **Perbandingan Dua Paradigma Ensemble (*Bagging* vs. *Boosting*):**
  1. **Random Forest Classifier (*Bagging*):** Membangun banyak pohon keputusan secara paralel dan independen untuk menghasilkan prediksi yang stabil, tahan terhadap *noise*, serta meminimalkan *overfitting*.
  2. **XGBoost Classifier (*Extreme Gradient Boosting*):** Membangun pohon secara sekuensial (*depth-wise*) di mana setiap pohon baru mengoreksi kesalahan prediksi pohon sebelumnya, serta memiliki dukungan *regularization* dan pembobotan kelas yang sangat presisi.
  3. **LightGBM Classifier (*Leaf-wise Gradient Boosting*):** Mengoptimalkan kecepatan pelatihan dan efisiensi memori pada dataset skala besar (121.000 observasi) dengan pertumbuhan pohon berbasis daun (*leaf-wise*) yang mampu menangkap pola detail pada kasus-kasus perbatasan (*borderline cases*) antar kategori status gizi.

---

#### **Model 3 – Deep Learning Model (WAJIB)**
**Model yang dipilih:** **A. Tabular Data – Multilayer Perceptron (MLP)**

**Alasan Pemilihan:**
- **Kesesuaian dengan Karakteristik Data Tabular:** Dataset yang digunakan terdiri atas fitur numerik terstruktur (*umur*, *tinggi badan*, *berat badan*) sehingga arsitektur *Multilayer Perceptron* (MLP) berbasis *Dense / Fully Connected Layers* merupakan pilihan arsitektur jaringan saraf tiruan yang paling tepat dan efisien tanpa risiko *overparameterization*.
- **Arsitektur Teratur dan Pencegahan Overfitting:** Model dirancang menggunakan minimal 2 hingga 3 *hidden layers* dengan fungsi aktivasi non-linear (**ReLU**), dilengkapi **Batch Normalization** untuk menstabilkan distribusi gradien antar lapisan, serta lapisan **Dropout** (rate 0.2–0.3) untuk mencegah *overfitting* selama proses pelatihan.
- **Klasifikasi Multi-Kelas dengan Softmax:** Lapisan keluaran (*output layer*) menggunakan 4 neuron dengan fungsi aktivasi **Softmax** dan *loss function* berbasis *Cross-Entropy* yang disesuaikan dengan *class weights* untuk menangani ketidakseimbangan distribusi kelas pada data balita.
- **Kepatuhan terhadap Standar Evaluasi:** Proses pelatihan akan dijalankan minimal 10–50 *epochs* dengan pencatatan waktu pelatihan (*training time*), visualisasi kurva *loss* dan metrik evaluasi per *epoch*, serta pengujian akhir pada *test set*.
---

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
Sebutkan sumber: [Kaggle - Stunting Balita Detection](https://www.kaggle.com/datasets/rendiputra/stunting-balita-detection-121k-rows)

**Deskripsi Dataset:**
- Jumlah baris (rows): 120.999
- Jumlah kolom (columns/features): 4
- Tipe data: Tabular
- Ukuran dataset: MB
- Format file: CSV 

### 4.2 Deskripsi Fitur
Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| Umur (bulan) | Integer | Usia (bulan) | `0`, `12`, `24`, `48` |
| Jenis Kelamin | Categorical | Jenis kelamin biologis balita (WHO) | `'laki-laki'`, `'perempuan'` |
| Tinggi Badan (cm) | Float | Ukuran panjang atau tinggi badan balita (cm) | `49.5`, `76.2`, `98.4` |
| Status Gizi | Categorical | status gizi balita | `'normal'`, `'stunted'`, `'severely stunted'`, `'tinggi'` |


### 4.3 Kondisi Data

Jelaskan kondisi dan permasalahan data:

- **Missing Values:** Tidak
- **Duplicate Data:** Ada, 81,574 Baris (67.42%)
- **Outliers:** Ada, pada fitur Tinggi Badan (cm)
- **Imbalanced Data:** Ada, pada label status gizi rasio kelas sekitar **5 : 1** antara kelas `normal` dan `stunted`
- **Noise:** Minim / Bersih
- **Data Quality Issues:** Tidak ditemukan Data Quality Issues
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):**
  - **Asumsi i.i.d.:** Setiap baris mewakili satu balita (0–60 bulan) secara independen dengan distribusi pertumbuhan yang seragam.
  - **Distribusi Train-Test:** Menggunakan Stratified Split (80:20) untuk menjaga proporsi kelas target tetap identik antara data latih dan uji.
  - **Potensi Data Leakage:** Sangat rendah karena seluruh fitur merupakan pengukuran fisik murni sebelum pelabelan, serta preprocessing (fit) hanya dilakukan pada data latih.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**
- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot


#### Visualisasi 1: Distribusi Kategori Status Gizi Balita
<img src="/img/bar-plot.png" width="500" alt="bar plot">

**Insight:**  
Terdapat ketimpangan kelas (class imbalance) yang cukup tinggi. Kelas **`normal`** mendominasi lebih dari separuh dataset yaitu sebanyak **67.755 data (56,00%)**, sedangkan kelas **`stunted`** hanya berjumlah **13.815 data (11,42%)**, diikuti **`severely stunted`** (**19.869 data / 16,42%**) dan **`tinggi`** (**19.560 data / 16,17%**). Rasio ketimpangan hampir 5 : 1 antara kelas `normal` dan `stunted` ini menandakan bahwa model berisiko bias ke kelas mayoritas apabila tidak ditangani dengan stratified splitting dan pembobotan kelas (class weights).

#### Visualisasi 2: Sebaran Tinggi Badan (cm) pada Setiap Status Gizi 

<img src="/img/box-plot.png" width="500" alt="box plot">

**Insight:**  
Meskipun nilai median tinggi badan terlihat meningkat secara bertahap dari `severely stunted` hingga `tinggi`, rentang kotak (IQR) keempat kategori saling tumpang tindih (*overlapping*) disertai beberapa titik pencilan di batas bawah. Hal ini membuktikan bahwa fitur `Tinggi Badan (cm)` **tidak dapat berdiri sendiri** untuk membedakan status gizi balita tanpa dikombinasikan dengan variabel `Umur (bulan)`.

#### Visualisasi 3: Umur vs Tinggi Badan (Sampel 3.000 Data)

<img src="/img/Scatter-plot.png" width="500" alt="scatter plot">

**Insight:**  
Titik-titik warna membentuk jalur pertumbuhan yang melengkung ke atas dan tersusun rapi menjadi empat lapisan dari bawah ke atas (severely stunted -> stunted -> normal -> tinggi). Terlihat bahwa batas pemisah antar-kelas berbentuk melengkung (*non-linear*) dan pita kategori `stunted` memiliki lebar margin yang sangat sempit di antara `severely stunted` dan `normal`.

---

## 5. DATA PREPARATION  **[L]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.
### 5.1 Data Cleaning
**Aktivitas:**
- Handling missing values
- Removing duplicates
- Handling outliers
- Data type conversion
**Contoh:**
```
Missing Values:
- Fitur 'age' memiliki 50 missing values (5% dari data)
- Strategi: Imputasi dengan median karena distribusi skewed
- Alasan: Median lebih robust terhadap outliers dibanding mean
```

Proses data cleaning yang dilakukan berdasarkan hasil temuan pada tahap Data Understanding adalah:
1. Removing duplicates: Sebanyak 81.574 baris duplikat (67,42%) dihapus sehingga tersisa 39.425 baris data. Alasannya adalah karena jika baris yang sama persis dibiarkan, data tersebut akan masuk ke dalam training set sekaligus validation/test set (data leakage).
2. Penyamaan format teks: Seluruh nilai teks pada kolom `Jenis Kelamin` dan `Status Gizi` diseragamkan menjadi huruf kecil dan dibersihkan dari spasi berlebih menggunakan `.str.strip().str.lower()`. Alasannya adalah untuk mencegah munculnya kategori ganda akibat perbedaan penulisan huruf kapital atau spasi tersembunyi sebelum data diubah menjadi angka.

### 5.2 Feature Engineering
**Aktivitas:**
- Creating new features
- Feature extraction
- Feature selection
- Dimensionality reduction

Proses rekayasa fitur yang dilakukan pada dataset adalah:
1. Pemilihan Fitur (Feature Selection): Ketiga fitur input yaitu `Umur (bulan)`, `Jenis Kelamin`, dan `Tinggi Badan (cm)` seluruhnya dipertahankan sebagai variabel prediktor. Alasannya adalah karena ketiganya merupakan indikator utama dalam standar antropometri WHO untuk menentukan status gizi berdasarkan indeks Tinggi Badan menurut Umur (TB/U).

### 5.3 Data Transformation

**Untuk Data Tabular:**
- Encoding (Label Encoding, One-Hot Encoding, Ordinal Encoding)
- Scaling (Standardization, Normalization, MinMaxScaler)

**Untuk Data Text:**
- Tokenization
- Lowercasing
- Removing punctuation/stopwords
- Stemming/Lemmatization
- Padding sequences
- Word embedding (Word2Vec, GloVe, fastText)

**Untuk Data Image:**
- Resizing
- Normalization (pixel values 0-1 atau -1 to 1)
- Data augmentation (rotation, flip, zoom, brightness, etc.)
- Color space conversion

**Untuk Time Series:**
- Creating time windows
- Lag features
- Rolling statistics
- Differencing

Proses transformasi data dilakukan setelah pembagian data (splitting) dengan melakukan `.fit()` hanya pada training set lalu menerapkan `.transform()` pada validation dan test set:
1. Encoding Fitur (`gender_encoder`): Kolom `Jenis Kelamin` diubah menjadi angka biner (`'laki-laki'` menjadi `0` dan `'perempuan'` menjadi `1`) menggunakan `LabelEncoder()`. Alasannya adalah agar fitur teks dapat diproses secara matematis oleh seluruh algoritma, sekaligus menghindari kebocoran informasi dengan hanya melakukan fit pada data latih.
2. Encoding Variabel Target (`target_encoder`): Kolom `Status Gizi` diubah menjadi label numerik (`'normal'` = `0`, `'severely stunted'` = `1`, `'stunted'` = `2`, dan `'tinggi'` = `3`) menggunakan instance `LabelEncoder()` yang terpisah dari encoder fitur. Alasannya adalah agar pemetaan fitur jenis kelamin tidak tertimpa oleh kamus label target.
3. Standardisasi Fitur Numerik (`StandardScaler`): Kolom `Umur (bulan)` dan `Tinggi Badan (cm)` diskalakan menggunakan `StandardScaler()` sehingga memiliki rata-rata 0 dan standar deviasi 1, sementara kolom biner `Jenis Kelamin` tidak ikut diskalakan. Alasannya adalah karena rentang nilai tinggi badan (40,01–128 cm) dan umur (0–60 bulan) jauh lebih besar daripada jenis kelamin (0–1), sehingga penyetaraan skala wajib dilakukan agar proses optimasi gradien pada Multinomial Logistic Regression dan MLP berjalan stabil dan cepat konvergen.

### 5.4 Data Splitting

**Strategi pembagian data:**
```
- Training set: [X]% ([jumlah] samples)
- Validation set: [X]% ([jumlah] samples) - jika ada
- Test set: [X]% ([jumlah] samples)
```
**Contoh:**
```
Menggunakan stratified split untuk mempertahankan distribusi kelas:
- Training: 80% (8000 samples)
- Test: 20% (2000 samples)
- Random state: 42 untuk reproducibility
```

> **Penting:** Test set hanya digunakan **sekali** pada tahap P (evaluasi akhir). Tuning pada tahap O hanya boleh memakai validation set / cross-validation. Fit scaler/encoder hanya pada data training untuk menghindari data leakage.

Dataset bersih sebanyak 39.425 observasi unik dibagi menjadi tiga bagian menggunakan teknik Stratified Splitting dua tahap dengan `random_state=42`:
1. Training Set (70% — 27.597 sampel): Digunakan untuk melatih seluruh model.
2. Validation Set (15% — 5.914 sampel): Digunakan untuk mengevaluasi performa selama pengembangan model dan proses hyperparameter tuning / early stopping.
3. Test Set (15% — 5.914 sampel): sebagai unseen data dan baru digunakan satu kali pada tahap evaluasi akhir di Bab 7.

Alasannya menggunakan parameter `stratify=y` adalah untuk menjamin proporsi keempat kelas status gizi terutama kelas minoritas `stunted` terbagi secara merata dan konsisten di seluruh bagian data.

### 5.5 Data Balancing (jika diperlukan)
**Teknik yang digunakan:**
- SMOTE (Synthetic Minority Over-sampling Technique)
- Random Undersampling
- Class weights
- Ensemble sampling

Untuk mengatasi ketidakseimbangan jumlah data antara kelas mayoritas `normal` (54,57%) dan kelas minoritas `stunted` (11,20%), metode yang digunakan adalah:
1. Pembobotan Kelas (Class Weights): Menghitung bobot penalti yang berbanding terbalik dengan frekuensi kelas dari `y_train` menggunakan `compute_class_weight(class_weight="balanced")`, yang menghasilkan bobot `0.4581` untuk `normal`, `1.5117` untuk `severely stunted`, `2.2313` untuk `stunted`, dan `1.4132` untuk `tinggi`.

### 5.6 Ringkasan Data Preparation

**Per langkah, jelaskan:**
1. **Apa** yang dilakukan
**[Jelaskan ]**
2. **Mengapa** penting
**[Jelaskan Mengapa ?]**
3. **Bagaimana** implementasinya
**[Jelaskan Bagaimana]**

| Langkah | Apa yang Dilakukan | Mengapa Penting | Bagaimana Implementasinya |
| :--- | :--- | :--- | :--- |
| 1. Data Cleaning | Menyeragamkan teks dan menghapus 81.574 baris duplikat hingga tersisa 39.425 data unik | Mencegah data leakage akibat baris identik masuk ke data latih sekaligus data uji | `.str.strip().str.lower()` dan `drop_duplicates().reset_index(drop=True)` sebelum splitting |
| 2. Data Splitting | Membagi 39.425 data menjadi 70% Train (27.597), 15% Val (5.914), dan 15% Test (5.914) | Menjaga rasio kelas minoritas `stunted` tetap konsisten dan mengisolasi test set untuk evaluasi akhir | Dua kali `train_test_split(..., stratify=y, random_state=42)` |
| 3. Encoding | Mengubah `Jenis Kelamin` dan `Status Gizi` menjadi angka dengan dua encoder terpisah | Memenuhi syarat input numerik model tanpa menimpa kamus pemetaan fitur dan target | `gender_encoder` dan `target_encoder` (`LabelEncoder`) yang di-`fit` hanya pada data train |
| 4. Feature Scaling | Menstandarkan nilai `Umur (bulan)` dan `Tinggi Badan (cm)` ke rata-rata 0 dan standar deviasi 1 | Mempercepat konvergensi gradien pada Logistic Regression dan MLP tanpa kebocoran statistik val/test | `StandardScaler()` di-`.fit_transform()` pada `X_train` lalu `.transform()` pada `X_val` dan `X_test` |
| 5. Data Balancing | Memberikan bobot penalti lebih tinggi pada kelas minoritas berdasarkan distribusi `y_train` | Meningkatkan sensitivitas (*Recall*) deteksi `stunted` tanpa menambah data sintetis yang bias | `compute_class_weight(class_weight="balanced", classes=classes, y=y_train)` |

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Decision Tree Classifier (CART)

**Teori Singkat:**
Decision Tree membagi data secara bertahap dengan pertanyaan ya/tidak pada satu fitur (misalnya "tinggi badan ≤ X?"). Pada setiap langkah dipilih pertanyaan yang paling baik memisahkan kelas (diukur dengan *Gini impurity*), dan proses diulang sampai tiap cabang berisi satu kelas. Prediksi dibuat dengan menelusuri pohon dari akar ke daun, dan model langsung menangani 4 kategori status gizi.

**Alasan Pemilihan:**
- Data hanya memiliki tiga fitur (umur, jenis kelamin, tinggi badan), dan status gizi bergantung pada tinggi badan *relatif terhadap umur dan jenis kelamin*. Pola ambang bertingkat ini sesuai dengan cara kerja pohon keputusan, termasuk interaksi antar fitur.
- Model sederhana, sangat cepat dilatih (sekitar 0,08 detik pada 27.597 data latih), dan aturannya dapat dibaca.
- Hasilnya menjadi acuan (*benchmark*) untuk menilai apakah model yang lebih kompleks, seperti Random Forest, memberi peningkatan yang berarti, khususnya dalam mengurangi *overfitting* pohon tunggal.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Model non-parametrik berbasis pohon (*tree-based*), dengan struktur yang tumbuh sesuai data.
- **Hypothesis space:** Himpunan fungsi *piecewise-constant*, yaitu ruang fitur dibagi menjadi kotak-kotak sejajar sumbu (*axis-aligned*) dan tiap kotak diberi satu kelas. Kapasitasnya naik seiring `max_depth`. Dengan `max_depth=None`, pohon dapat menghafal data latih.
- **Inductive bias / asumsi:** (1) batas keputusan dapat didekati dengan pemisahan sejajar sumbu pada satu fitur dalam satu waktu; (2) titik yang berdekatan cenderung berkelas sama (kekonstanan lokal); (3) pemisahan dipilih secara *greedy* per simpul, tanpa asumsi linearitas dan tanpa asumsi distribusi fitur.
- **Implikasi terhadap dataset Anda:** Asumsi ini cukup cocok. Hasil eksperimen menunjukkan batas antar kelas non-linear dan bergantung pada ambang tinggi badan pada umur tertentu, yang dapat didekati dengan pemisahan bertingkat. Konsekuensinya, batas yang melengkung di ruang umur-tinggi hanya didekati dengan "tangga", sehingga pohon membutuhkan banyak percabangan (kedalaman 21, 1.069 daun) dan cenderung *overfitting* ringan.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.tree import DecisionTreeClassifier

model_baseline = DecisionTreeClassifier(
    criterion='gini',
    max_depth=None,
    class_weight=class_weights,
    random_state=RANDOM_STATE
)
model_baseline.fit(X_train, y_train)
y_pred_baseline = model_baseline.predict(X_val)   # validation set; test set dievaluasi di Bab 7
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** Di setiap simpul, pohon memilih pemisahan (fitur dan ambang) yang paling menurunkan ketidakmurnian kelas secara *greedy*, dengan `class_weight` agar kelas minoritas tidak diabaikan. Baseline memakai *Gini impurity*. Pada tahap tuning, *Gini* dibandingkan dengan *entropy*, dan kombinasi hyperparameter dipilih dengan memaksimalkan **F1 macro hasil 5-fold stratified cross-validation pada data train**.

**Metode tuning:** Grid Search dengan 400 kombinasi x 5 fold (2.000 pelatihan, sekitar 1 menit).

| Hyperparameter | Search space |
|---|---|
| `criterion` | gini, entropy |
| `max_depth` | 10, 15, 20, 25, None |
| `min_samples_leaf` | 1, 2, 3, 5, 10 |
| `min_samples_split` | 2, 5, 10, 20 |
| `class_weight` | balanced, None |

**Parameter yang digunakan:**

| Parameter | Sebelum tuning (baseline) | Sesudah tuning (best) |
|---|---|---|
| `criterion` | gini | **entropy** |
| `max_depth` | None | **20** |
| `min_samples_split` | 2 | 2 |
| `min_samples_leaf` | 1 | 1 |
| `class_weight` | balanced | balanced |
| `random_state` | 42 | 42 |

F1 macro CV terbaik: **0,9765 ± 0,0036**. Lima kombinasi teratas hanya berbeda pada `max_depth` (20, 25, None) dan `class_weight` (balanced 0,9765 vs None 0,9758), dengan selisih jauh di bawah simpangan baku antar fold. Artinya pemilihan parameter tidak terlalu menentukan hasil.

**Regularisasi:** Baseline tidak memakai regularisasi eksplisit. Hasil tuning memilih `min_samples_leaf=1` dan `min_samples_split=2` (nilai default), sehingga penambahan regularisasi tidak memberi manfaat. Nilai `max_depth=20` pun tidak menjadi batas yang aktif, karena kedalaman aktual pohon hasil tuning hanya 17. Analisis `max_depth` pada baseline menunjukkan F1 macro validation berhenti naik di kedalaman 20 (0,9813), sama dengan `None`. Parameter `ccp_alpha` tidak diuji dalam grid.

#### 6.1.5 Hasil Awal  **[O → P]**

**a. Hasil baseline sebelum tuning (validation set, 5.914 sampel)**

| Metrik | Nilai |
|---|---|
| Accuracy | 0,9868 |
| Precision (macro) | 0,9820 |
| Recall (macro) | 0,9806 |
| F1 (macro) | 0,9813 |
| F1 (weighted) | 0,9868 |

F1 per kelas: normal 0,9926 | severely stunted 0,9846 | stunted 0,9600 | tinggi 0,9880.

**b. Perbandingan sebelum vs sesudah tuning (validation set)**

| Metrik | Sebelum tuning | Sesudah tuning | Selisih |
|---|---|---|---|
| Accuracy | 0,9866 | 0,9870 | +0,0004 |
| Recall (macro) | 0,9802 | 0,9806 | +0,0004 |
| F1 (macro) | 0,9811 | 0,9808 | -0,0003 |
| F1 (macro) train | 1,0000 | 1,0000 | 0 |
| Gap train-validation | 0,0189 | 0,0192 | +0,0003 |
| Kedalaman pohon | 21 | 17 | -4 |
| Jumlah daun | 1.067 | 961 | -106 (sekitar 10%) |


**Interpretasi:** Tuning **tidak meningkatkan performa**. Selisih seluruh metrik (maksimal 0,0004) jauh lebih kecil daripada simpangan baku antar fold (0,0036), sehingga tidak dapat dianggap peningkatan nyata, dan F1 macro bahkan turun sangat tipis. Satu-satunya perubahan yang konsisten adalah pohon yang lebih ringkas (kedalaman 17 dan 961 daun), yang berasal dari penggantian kriteria ke *entropy*, bukan dari regularisasi. Gap overfitting tidak berubah. Karena itu **baseline dengan parameter default dipertahankan**.

**Diagnosis kecocokan model:** F1 macro train = 1,0000 dan validation = 0,9813 (gap sekitar 0,019). Artinya model *overfitting ringan* (menghafal data latih), tetapi tidak *underfitting* karena skor validation tetap tinggi. Kelas `stunted` menjadi yang terlemah (F1 0,9600). Fitur paling berpengaruh adalah tinggi badan (0,5177), lalu umur (0,4232), dan jenis kelamin (0,0591).

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**1. Random Forest Classifier**
- **Teori Singkat:**  
  Random Forest merupakan algoritma *ensemble learning* berbasis *bagging* (*Bootstrap Aggregating*) yang membangun sekumpulan pohon keputusan (*Decision Trees*) secara paralel dan independen. Setiap pohon dilatih menggunakan sampel acak dengan pengembalian (*bootstrap sample*) dari data latih serta memilih subset fitur secara acak pada setiap titik pemisahan (*node split*). Prediksi akhir ditentukan melalui pemungutan suara mayoritas (*majority voting*), yang secara efektif menurunkan varians dibandingkan pohon keputusan tunggal.
- **Alasan Pemilihan:**  
  Sangat andal dalam memetakan batas ambang (*threshold*) non-linear standar pertumbuhan WHO pada fitur `Umur (bulan)`, `Jenis Kelamin`, dan `Tinggi Badan (cm)` tanpa memerlukan penskalaan fitur, serta mendukung `class_weight="balanced"` untuk menangani ketidakseimbangan kelas.
- **Keunggulan:**
  - Stabil dan tahan terhadap *outlier* maupun *noise* berkat agregasi banyak pohon independen.
  - Tidak memerlukan normalisasi atau standardisasi fitur numerik.
  - Mampu menangkap interaksi non-linear antarfitur secara alami dengan konfigurasi bawaan yang sudah sangat kompetitif.
- **Kelemahan:**
  - Tanpa pembatasan kedalaman (`max_depth=None`), pohon tumbuh hingga daun murni sehingga cenderung menghafal data latih (*Train Accuracy* mencapai `1,0000`).
  - Ukuran model lebih besar dan waktu pelatihan lebih lama dibandingkan model *boosting* berbasis histogram.

**2. XGBoost (*Extreme Gradient Boosting*) Classifier**
- **Teori Singkat:**  
  XGBoost merupakan algoritma *ensemble learning* berbasis *Gradient Boosted Decision Trees* (GBDT) yang membangun pohon keputusan secara sekuensial (*boosting*). Setiap pohon baru dilatih untuk mengoreksi kesalahan (*residual/gradient*) dari gabungan pohon sebelumnya dengan meminimalkan fungsi objektif yang terdiri atas *multi-class log loss* dan suku regularisasi ($L_1$ dan $L_2$) menggunakan pendekatan ekspansi Taylor orde kedua.
- **Alasan Pemilihan:**  
  Mampu menangkap interaksi kompleks antarfitur antropometri secara bertahap, mendukung pembobotan sampel (`sample_weight`) untuk menangani kelas minoritas (`stunted`), serta dilengkapi mekanisme regularisasi bawaan yang kuat untuk menekan *overfitting*.
- **Keunggulan:**
  - Akurasi dan *F1-Score* sangat tinggi pada data tabular terstruktur dengan batas keputusan non-linear.
  - Dilengkapi regularisasi $L_1$ (`reg_alpha`), $L_2$ (`reg_lambda`), serta *pruning* berbasis `gamma` untuk mengontrol kompleksitas pohon.
  - Mendukung pemrosesan paralel (`n_jobs=-1`) sehingga pelatihan berjalan cepat.
- **Kelemahan:**
  - Memiliki banyak *hyperparameter* sehingga membutuhkan proses *tuning* untuk mencapai keseimbangan *bias-variance* yang optimal.
  - Pada konfigurasi *default* dengan pembobotan sampel, model cenderung agresif memprediksi kelas minoritas `stunted` sehingga *precision* pada kelas perbatasan sedikit menurun.

**3. LightGBM (*Light Gradient Boosting Machine*) Classifier**
- **Teori Singkat:**  
  LightGBM merupakan kerangka kerja *Gradient Boosted Decision Trees* yang menggabungkan teknik *histogram-based splitting* (mengelompokkan fitur kontinu ke dalam *bin* diskrit) dan pertumbuhan pohon secara *leaf-wise* (*best-first*). Berbeda dengan pertumbuhan per tingkat kedalaman (*level-wise*), LightGBM memecah daun (*leaf*) yang memberikan penurunan *loss* terbesar secara langsung sehingga konvergensi kesalahan lebih cepat.
- **Alasan Pemilihan:**  
  Dipilih sebagai pembanding utama XGBoost karena efisiensi memorinya pada dataset berjumlah hampir 40.000 sampel, kecepatan pelatihan tercepat di antara ketiganya, serta dukungan parameter `class_weight="balanced"` secara langsung.
- **Keunggulan:**
  - Kecepatan pelatihan paling efisien berkat diskritisasi fitur berbasis histogram.
  - Strategi *leaf-wise* mampu menangkap pola batas keputusan yang detail dengan jumlah pemisahan (*splits*) lebih sedikit.
  - Mendukung pembobotan kelas otomatis untuk menangani ketidakseimbangan distribusi label.
- **Kelemahan:**
  - Pertumbuhan *leaf-wise* berisiko memicu *overfitting* apabila `num_leaves` dan `min_child_samples` tidak dikontrol dengan baik.
  - Seperti XGBoost, performa *default*-nya masih dapat ditingkatkan secara signifikan melalui *hyperparameter tuning* terutama untuk menaikkan *precision* kelas `stunted`.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Tree-Based Ensemble Learning*, yang terbagi menjadi *Bagged Decision Tree Ensemble* (Random Forest) dan *Gradient Boosted Decision Trees* (XGBoost & LightGBM).
- **Hypothesis space:** Himpunan fungsi agregasi dari $K$ pohon keputusan ($F(x) = \sum_{k=1}^{K} f_k(x)$ atau pemungutan suara mayoritas pada Random Forest), di mana setiap pohon mempartisi ruang fitur menjadi wilayah hiper-persegi panjang (*axis-aligned hyper-rectangles*) untuk membentuk fungsi keputusan non-linear *piecewise constant* serta menangkap interaksi antarfitur secara otomatis.
- **Inductive bias / asumsi:**
  1. *Axis-aligned threshold splits:* Mengasumsikan batas keputusan antarkelas status gizi dapat didekati secara akurat melalui serangkaian aturan ambang batas (*threshold*) ortogonal pada masing-masing fitur (misalnya kombinasi rentang `Umur (bulan)` dan ambang `Tinggi Badan (cm)` untuk masing-masing `Jenis Kelamin`).
  2. *Variance reduction vs Sequential residual correction:* Random Forest mengasumsikan rata-rata prediksi dari banyak pohon dalam yang didekorelasikan akan menekan varians, sedangkan XGBoost dan LightGBM mengasumsikan kesalahan pada iterasi awal dapat diperbaiki secara bertahap melalui pembaruan gradien dengan penalti regularisasi bobot daun.
  3. *Histogram discretization (khusus LightGBM):* Mengasumsikan pengelompokan nilai kontinu ke dalam *bin* histogram tetap mempertahankan informasi batas ambang kritis kurva pertumbuhan balita.
- **Perbandingan dengan baseline (Decision Tree CART):**  
  Model *baseline* **Decision Tree (CART)** tunggal memiliki *inductive bias* pemisahan ambang batas non-linear (*axis-aligned splits*), namun karena hanya mengandalkan satu pohon dengan pemecahan lokal berbasis impuritas (*Gini/Entropy*), CART tunggal memiliki **varians yang tinggi** (batas keputusan kaku/berundak kasar dan sensitif terhadap variasi sampel latih). Ketiga model *advanced* mengatasi keterbatasan CART tunggal dengan dua cara berbeda:
  1. **Random Forest** menggabungkan ratusan pohon CART yang dilatih pada sampel *bootstrap* dan subset fitur acak sehingga varians prediksi turun drastis dan batas keputusan antarkelas menjadi jauh lebih halus dan stabil.
  2. **XGBoost dan LightGBM** membangun rangkaian pohon secara bertahap untuk mengoreksi kesalahan klasifikasi sampel-sampel sulit di area perbatasan status gizi, sekaligus menerapkan optimasi fungsi objektif global (*multi-class log loss*) dengan regularisasi ($L_1$/$L_2$) yang tidak dimiliki oleh algoritma CART standar.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
import numpy as np
from xgboost import XGBClassifier

sample_weights = np.array([class_weights[label] for label in y_train])

model_rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_val)

model_advanced = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)
model_advanced.fit(X_train, y_train, sample_weight=sample_weights)
y_pred_advanced = model_advanced.predict(X_val)

model_lgbm = LGBMClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
model_lgbm.fit(X_train, y_train)
y_pred_lgbm = model_lgbm.predict(X_val)
```
#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter Utama yang Dioptimasi:**
- **Random Forest:** `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- **XGBoost:** `n_estimators`, `max_depth`, `learning_rate`, `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`
- **LightGBM:** `n_estimators`, `num_leaves`, `max_depth`, `learning_rate`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`

**Konfigurasi Hyperparameter Tuning:**
- **Metode:** *Randomized Search* (`RandomizedSearchCV`) dengan `n_iter=25` untuk Random Forest dan `n_iter=30` untuk XGBoost serta LightGBM, dilanjutkan *refit* menggunakan *early stopping* (`early_stopping_rounds=30`) pada XGBoost dan LightGBM.
- **Search Space:**
  - *Random Forest:* `n_estimators` $\in \{100, 200, 300\}$, `max_depth` $\in \{10, 15, 20, 25, \text{None}\}$, `min_samples_split` $\in \{2, 5, 10\}$, `min_samples_leaf` $\in \{1, 2, 4, 8\}$, `max_features` $\in \{\text{'sqrt'}, \text{'log2'}, \text{None}\}$.
  - *XGBoost:* `n_estimators` $\in \{100, 200, 300, 400\}$, `max_depth` $\in \{4, 6, 8, 10\}$, `learning_rate` $\in \{0.03, 0.05, 0.1, 0.15\}$, `min_child_weight` $\in \{1, 3, 5, 7\}$, `subsample` $\in \{0.7, 0.8, 0.9, 1.0\}$, `colsample_bytree` $\in \{0.7, 0.8, 0.9, 1.0\}$, `gamma` $\in \{0, 0.1, 0.2, 0.5\}$, `reg_alpha` $\in \{0, 0.01, 0.1, 1.0\}$, `reg_lambda` $\in \{1.0, 1.5, 2.0, 5.0\}$.
  - *LightGBM:* `n_estimators` $\in \{100, 200, 300, 400\}$, `num_leaves` $\in \{15, 31, 63, 127\}$, `max_depth` $\in \{-1, 6, 8, 10, 12\}$, `learning_rate` $\in \{0.03, 0.05, 0.1, 0.15\}$, `min_child_samples` $\in \{10, 20, 30, 50\}$, `subsample` $\in \{0.7, 0.8, 0.9, 1.0\}$, `colsample_bytree` $\in \{0.7, 0.8, 0.9, 1.0\}$, `reg_alpha` $\in \{0, 0.01, 0.1, 1.0\}$, `reg_lambda` $\in \{0, 1.0, 2.0, 5.0\}$.
- **Skema Validasi:** *5-Fold Stratified Cross-Validation* (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) pada data latih ($N = 27.597$) dengan metrik optimasi utama **Macro F1-Score**, serta evaluasi dan pemantauan *early stopping* pada *validation set* ($N = 5.914$) tanpa menyentuh *test set*.
- **Best Parameters:**
  - *Random Forest* (`Best CV Macro F1 = 0.9842`): `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='log2'`.
  - *XGBoost* (`Best CV Macro F1 = 0.9654`): `max_depth=10`, `learning_rate=0.1`, `min_child_weight=1`, `subsample=0.7`, `colsample_bytree=1.0`, `gamma=0`, `reg_alpha=0.01`, `reg_lambda=1.5`, dengan jumlah pohon optimal **442 iterasi** hasil *early stopping*.
  - *LightGBM* (`Best CV Macro F1 = 0.9723`): `num_leaves=127`, `max_depth=-1`, `learning_rate=0.05`, `min_child_samples=10`, `subsample=1.0`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_alpha=0`, `reg_lambda=2.0`, dengan jumlah pohon optimal **404 iterasi** hasil *early stopping*.

**Skor Validasi Sebelum vs Sesudah Tuning:**

| Metrik Evaluasi | RF Default | RF Tuned | XGB Default | XGB Tuned | LGBM Default | LGBM Tuned |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train Accuracy** | 1,0000 | 1,0000 | 0,9870 | 0,9922 | 0,9814 | 0,9920 |
| **Val Accuracy** | 0,9899 | 0,9899 | 0,9777 | **0,9856** | 0,9713 | **0,9844** |
| **Overfit Gap (*Train - Val*)** | 0,0101 | 0,0101 | 0,0093 | **0,0065** | 0,0101 | **0,0075** |
| **Val Macro F1** | 0,9865 | 0,9864 | 0,9711 | **0,9805** | 0,9620 | **0,9781** |
| **Val Weighted F1** | 0,9899 | 0,9899 | 0,9779 | **0,9857** | 0,9719 | **0,9845** |
| **Val Macro Precision** | 0,9866 | 0,9865 | 0,9628 | **0,9773** | 0,9505 | **0,9749** |
| **Val Macro Recall** | 0,9863 | 0,9863 | 0,9801 | **0,9839** | 0,9762 | **0,9814** |

#### 6.2.5 Kontrol Overfitting  **[O]**

Untuk memastikan ketiga model *advanced* memiliki kemampuan generalisasi yang baik dan tidak sekadar menghafal data latih, diterapkan beberapa mekanisme pengendalian *overfitting* berikut:
1. **Early Stopping pada Gradient Boosting:** Pada XGBoost dan LightGBM diterapkan `early_stopping_rounds=30` dengan memantau *multi-class log loss* pada *validation set*. Pelatihan dihentikan otomatis ketika *validation loss* tidak mengalami perbaikan selama 30 iterasi berturut-turut, sehingga XGBoost berhenti optimal pada **iterasi ke-442** dan LightGBM pada **iterasi ke-404**.
2. **Regularisasi Bobot Daun ($L_1$ dan $L_2$):** Penambahan penalti `reg_lambda=1.5` dan `reg_alpha=0.01` pada XGBoost serta `reg_lambda=2.0` pada LightGBM membatasi besarnya skor koreksi pada setiap daun pohon agar tidak bereaksi berlebihan terhadap *noise*.
3. **Subsampling Baris dan Fitur:** XGBoost menggunakan `subsample=0.7` (melatih tiap pohon pada 70% sampel acak), sedangkan LightGBM menggunakan `colsample_bytree=0.9` (memilih 90% fitur secara acak) untuk menurunkan korelasi antarpohon dan menekan varians.
4. **Pembatasan Ukuran Daun Minimum & Agregasi Bootstrap:** LightGBM membatasi minimum sampel per daun melalui `min_child_samples=10`, sedangkan Random Forest mereduksi varians melalui agregasi 200 pohon keputusan independen berbasis *bootstrap sampling* dan pemilihan subset fitur `max_features='log2'`.

Hasil kontrol tersebut tercermin dari menurunnya *Overfit Gap* (*Train Accuracy - Val Accuracy*) pada XGBoost dari `0,0093` menjadi `0,0065` dan pada LightGBM dari `0,0101` menjadi `0,0075`, sementara Random Forest tetap stabil pada *gap* `0,0101`.

#### 6.2.6 Hasil Model  **[O → P]**

Berdasarkan evaluasi pada *validation set* ($N = 5.914$), proses *hyperparameter tuning* memberikan peningkatan performa yang signifikan pada keluarga model *gradient boosting*, sementara Random Forest tetap mempertahankan posisi tertinggi:

| Kelas Target | Metrik | Tuned Random Forest | Tuned XGBoost | Tuned LightGBM |
| :--- | :--- | :---: | :---: | :---: |
| **normal** *(n=3.227)* | Precision / Recall / F1 | 0,9932 / 0,9944 / **0,9938** | 0,9953 / 0,9873 / 0,9913 | 0,9944 / 0,9882 / 0,9913 |
| **severely stunted** *(n=978)* | Precision / Recall / F1 | 0,9898 / 0,9898 / **0,9898** | 0,9847 / 0,9857 / 0,9852 | 0,9866 / 0,9765 / 0,9815 |
| **stunted** *(n=663)* | Precision / Recall / F1 | 0,9715 / 0,9774 / **0,9744** | 0,9473 / 0,9759 / 0,9614 | 0,9322 / 0,9744 / 0,9528 |
| **tinggi** *(n=1.046)* | Precision / Recall / F1 | 0,9913 / 0,9837 / **0,9875** | 0,9819 / 0,9866 / 0,9843 | 0,9866 / 0,9866 / 0,9866 |

**Analisis Ringkas Hasil Validasi:**
- **Peningkatan pada Boosting:** *Tuning* meningkatkan *Val Macro F1* XGBoost sebesar **+0,0094** (dari `0,9711` menjadi `0,9805`) dan LightGBM sebesar **+0,0161** (dari `0,9620` menjadi `0,9781`). Peningkatan terbesar terjadi pada *Precision* kelas minoritas `stunted` (XGBoost naik dari `0,8997` ke `0,9473`; LightGBM naik dari `0,8451` ke `0,9322`), sehingga kesalahan klasifikasi balita `normal` sebagai `stunted` berkurang drastis.
- **Performa Terbaik Model Advanced:** **Tuned Random Forest** mencatat skor tertinggi pada *validation set* dengan *Val Accuracy* **98,99%** dan *Val Macro F1* **0,9864**, diikuti ketat oleh **Tuned XGBoost** (*Val Accuracy* **98,56%**, *Val Macro F1* **0,9805**) dan **Tuned LightGBM** (*Val Accuracy* **98,44%**, *Val Macro F1* **0,9781**). Pengujian akhir menggunakan *test set* akan dilakukan pada Bab 7.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** MLP

** (Centang) Jenis Deep Learning: **
- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
MLP cocok karena data berbentuk tabular dengan tiga fitur per sampel (umur, jenis kelamin, tinggi badan) yang tidak memiliki struktur spasial maupun sekuensial. MLP mampu mempelajari interaksi non-linear antar fitur (umur x tinggi x jenis kelamin) tanpa feature engineering. 

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** MLP tidak mengasumsikan struktur spasial atau sekuensial. Asumsinya hanya bahwa fungsi target relatif halus (ReLU membentuk fungsi piecewise-linear) dan bahwa semua fitur dapat berinteraksi karena lapisannya terhubung penuh. Bias yang minimal ini sesuai untuk data tabular dengan tiga fitur tanpa struktur khusus.  
**Hypothesis space:** Fungsi piecewise-linear dari 3 fitur ke 4 kelas yang dapat dibentuk MLP dengan 4 hidden layer (128-128-64-32) dan 27.492 parameter, dengan kapasitas besar yang dikendalikan lewat EarlyStopping.
**Deskripsi Layer:**

| No | Layer | Output shape | Parameter | Perhitungan |
|---|---|---|---|---|
| 1 | Input | (None, 3) | 0 | umur, jenis kelamin, tinggi badan |
| 2 | Dense 128 + ReLU (hidden 1) | (None, 128) | 512 | 3x128 + 128 |
| 3 | Dense 128 + ReLU (hidden 2) | (None, 128) | 16.512 | 128x128 + 128 |
| 4 | Dense 64 + ReLU (hidden 3) | (None, 64) | 8.256 | 128x64 + 64 |
| 5 | Dense 32 + ReLU (hidden 4) | (None, 32) | 2.080 | 64x32 + 32 |
| 6 | Dense 4 + Softmax (output) | (None, 4) | 132 | 32x4 + 4 |

```
Total parameters        : 27.492 (107,39 KB)
Trainable parameters    : 27.492
Non-trainable parameters: 0
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** `(3,)` per sampel, yaitu `(None, 3)` per batch. Fitur: Umur (bulan), Jenis Kelamin, Tinggi Badan (cm), bertipe `float32`. 
**Preprocessing khusus untuk DL:**
- **Normalisasi:** `StandardScaler` pada Umur dan Tinggi Badan (di-fit hanya pada data train), agar skala fitur seragam dan optimasi gradient descent stabil.
- **Jenis Kelamin:** label-encoding biner (laki-laki = 0, perempuan = 1), tanpa one-hot karena hanya dua kategori.
- **Label target:** integer hasil `LabelEncoder` (0-3), dipakai dengan loss `sparse_categorical_crossentropy`.
- **Ketidakseimbangan kelas:** `class_weight` balanced (normal 0,458; severely stunted 1,512; stunted 2,231; tinggi 1,413).
- **Augmentasi:** tidak dipakai, karena data tabular dan perubahan nilai tinggi/umur dapat mengubah label.
- **Split:** 70/15/15 stratified (Train 27.597 | Val 5.914 | Test 5.914).

#### 6.3.4 Optimization: Konfigurasi Training **[O]**

**Training Configuration:**

```text
- Optimizer        : Adam
- Learning rate    : 0.001
- Loss function    : sparse_categorical_crossentropy
- Metrics          : accuracy
- Batch size       : 256
- Epochs           : 200
- Validation split : Menggunakan validation set terpisah (Xva, y_val)
- Callbacks        :
  1. ReduceLROnPlateau
     - monitor = val_loss
     - factor = 0.5
     - patience = 6
     - min_lr = 1e-6
  2. EarlyStopping
     - monitor = val_loss
     - patience = 20
     - restore_best_weights = True
- Regularisasi     : Tidak menggunakan Dropout dan BatchNormalization
                     pada konfigurasi model terbaik.
```

**Eksperimen Optimasi:**

Empat konfigurasi eksperimen dilakukan untuk membandingkan pengaruh learning rate, batch size, regularisasi, dan kompleksitas arsitektur terhadap performa model.

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Accuracy |
|------------|---------------|------------|--------------|----------|--------------|
| Exp-1 Baseline | 0.001 | 256 | Tidak ada | 0.0188 | 0.9934 |
| Exp-2 Regularized | 0.001 | 256 | Dropout 0.2 + BatchNorm | 0.1518 | 0.9319 |
| Exp-3 Fine-Grained | 0.0005 | 128 | Dropout 0.1 | 0.0523 | 0.9800 |
| Exp-4 Compact | 0.001 | 256 | Tidak ada | 0.0317 | 0.9868 |

**Analisis Hasil Eksperimen:**
- Exp-1 Baseline memperoleh performa terbaik dengan Val Loss  0.0188 dan Val Accuracy 99.34%.
- Exp-2 menggunakan Dropout dan BatchNormalization, tetapi menghasilkan performa yang lebih rendah dibandingkan konfigurasi baseline.
- Exp-3 menggunakan learning rate lebih kecil(0.0005), dan batch size 128.
- Exp-4 menggunakan arsitektur yang lebih sederhana dengan jumlah hidden layer lebih sedikit.

Hasil menunjukkan bahwa penambahan regularisasi atau perubahan konfigurasi arsitektur belum bisa meningkatkan performa model baseline. Jadi Exp-1 dipilih sebagai konfigurasi model final karena menghasilkan Val Loss paling rendah dan Val Accuracy paling tinggi.

---

**Perbandingan Model Design (Notebook 04) dengan Model Optimization (Notebook 05):**

| Aspek | Notebook 04 - Deep Learning Design | Notebook 05 - Deep Learning Optimization |
|---|---|---|
| Tujuan | Merancang model MLP baseline | Mengoptimalkan dan membandingkan konfigurasi training |
| Arsitektur baseline | 4 hidden layer: 128, 128, 64, 32 neuron | Menggunakan arsitektur baseline dan beberapa variasi |
| Optimizer | Adam | Adam |
| Learning Rate Baseline | 0.001 | 0.001 |
| Batch Size Baseline | 256 | 256 |
| Loss Function | sparse_categorical_crossentropy | sparse_categorical_crossentropy |
| Metrics | Accuracy | Accuracy |
| Regularisasi Baseline | Tidak menggunakan Dropout dan BatchNormalization | Dibandingkan dengan konfigurasi yang menggunakan Dropout dan BatchNormalization |
| Eksperimen | Model baseline | 4 konfigurasi eksperimen |
| Hasil Akhir | Model rancangan awal | Exp-1 dipilih sebagai model terbaik |

**Analisis Perbandingan:**

Pada Notebook 05 model baseline digunakan kembali sebagai Exp-1 untuk acuan perbandingan dengan tiga konfigurasi lainnya(Exp-2 Regularized, Exp-3 Fine-Grained, Exp-4 Compact). Exp-1 tetap menghasilkan performa terbaik.

Proses optimasi tidak selalu harus menghasilkan konfigurasi yang berbeda dari model awal. Hasil eksperimen menunjukkan bahwa konfigurasi baseline merupakan pilihan terbaik berdasarkan metrik validasi.

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras 2.21.0
```python
def build_mlp(input_dim, num_classes, units=(128, 128, 64, 32), dropout=0.0, use_bn=False, lr=1e-3):
    inputs = keras.Input(shape=(input_dim,), name='fitur')
    x = inputs
    for i, u in enumerate(units, 1):          # 4 iterasi = 4 hidden layer
        x = layers.Dense(u, kernel_initializer='he_normal', name=f'dense_{i}')(x)
        x = layers.Activation('relu', name=f'relu_{i}')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    model = keras.Model(inputs, outputs, name='mlp_stunting')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

mlp = build_mlp(Xtr.shape[1], NUM_CLASSES)
history = mlp.fit(Xtr, y_train, validation_data=(Xva, y_val), epochs=200, batch_size=256,
                  class_weight=class_weights, callbacks=callbacks, verbose=2)
```

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:**

Model final menggunakan konfigurasi Exp-1 Baseline dengan waktu training sebesar **125.70 detik atau sekitar 2 menit 6 detik**. Proses training dilakukan selama 200 epoch.

Berikut perbandingan waktu training dari seluruh eksperimen:

| Eksperimen | Jumlah Epoch | Waktu Training |
|------------|--------------|----------------|
| Exp-1 Baseline | 200 | 125.70 detik |
| Exp-2 Regularized | 101 | 107.05 detik |
| Exp-3 Fine-Grained | 86 | 102.30 detik |
| Exp-4 Compact | 200 | 77.36 detik |

**Computational Resource:**

```text
- Operating System : Linux 6.6.159+
- Compute Device   : CPU (x86_64)
- CPU Cores        : 2 logical cores
- Total RAM        : 12.67 GB
- Python Version   : 3.13.18
- TensorFlow       : 2.21.0
- Platform         : Lingkungan Linux
```

**Training History Visualization:**

1. **Training & Validation Loss** menunjukkan perubahan nilai loss pada data training dan validation selama proses pembelajaran. Penurunan nilai loss menunjukkan bahwa model semakin baik dalam mempelajari pola data.

3. **Training & Validation Accuracy** menunjukkan perubahan akurasi model pada data training dan validation. Peningkatan akurasi menunjukkan bahwa model semakin baik dalam melakukan klasifikasi.

<img src="/img/dl_optimization_learning_curves.png" width="900" alt="curver-dl">

**Analisis Training:**
- Apakah model mengalami overfitting?

  Tidak terdapat indikasi overfitting berdasarkan evaluasi metrik. Training Accuracy 99.43%, dan Val Accuracy 99.34%. Gap-nya hanya 0.09 percentage points. Nilai Test Accuracy 99.19% juga menunjukkan performa yang mendekati hasil validasi.
- Apakah model sudah converge?

  Ya, ditunjukkan oleh penurunan loss pada training dan validation serta peningkatan akurasi hingga mendekati 99%. Pada epoch berikutnya, perubahan performa relatif kecil.
- Apakah perlu lebih banyak epoch? 

  Tidak, karena model sudah menjalani training selama 200 epoch dan menghasilkan performa yang tinggi.
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)?

  Loss stabil, Exp-1 menghasilkan Val Loss yang rendah(0.0188), dan Val Accuracy yang tinggi(0.9934), menunjukkan model memiliki performa validasi yang baik.

#### 6.3.7 Model Summary

Model final yang dipilih adalah **MLP Stunting** dengan arsitektur empat hidden layer. Setiap hidden layer menggunakan fungsi aktivasi ReLU, sedangkan output layer menggunakan fungsi aktivasi Softmax untuk melakukan klasifikasi ke dalam empat kelas.

**Ringkasan Arsitektur Model:**

```text
Model: "mlp_stunting"

Layer (Type)       Output Shape       Param #
------------------------------------------------
InputLayer         (None, 3)                 0
Dense              (None, 128)             512
ReLU               (None, 128)               0
Dense              (None, 128)          16,512
ReLU               (None, 128)               0
Dense              (None, 64)            8,256
ReLU               (None, 64)                0
Dense              (None, 32)            2,080
ReLU               (None, 32)                0
Dense              (None, 4)               132
------------------------------------------------

Total params       : 82,478
Trainable params   : 27,492
Non-trainable      : 0
Optimizer params   : 54,986
```

**Evaluasi Model Final:**

| Metrik | Hasil |
|--------|-------|
| Test Loss | 0.0223 |
| Test Accuracy | 0.9919 |
| Macro Average F1-Score | 0.9882 |
| Weighted Average F1-Score | 0.9919 |

**Penyimpanan Model:**

Model final disimpan menggunakan format Keras dengan nama file:


[mlp_stunting_final.keras](/data/mlp_stunting_final.keras)


Selain model final, hasil perbandingan eksperimen juga disimpan dalam file:


[dl_optimization_experiments.csv](/data/dl_optimization_experiments.csv)


**Kesimpulan:**

Model MLP Stunting final memiliki empat hidden layer dengan jumlah neuron masing-masing 128, 128, 64, dan 32. Model menggunakan 27,492 trainable parameters dengan fungsi aktivasi ReLU pada hidden layer dan Softmax pada output layer untuk melakukan klasifikasi empat kelas.


---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

#### **Metrik yang digunakan:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision(macro)**: ketepatan prediksi dengan memberikan bobot yang sama pada seluruh kelas.
- **Recall(macro)**: menemukan seluruh data yang benar pada setiap kelas.
- **F1-Score(macro)**: keseimbangan antara precision dan recall.
- **F1-Score(weighted)**: Mean F1-Score berdasarkan jumlah sampel.
- **Confusion Matrix**: Visualisasi prediksi
- **Log Loss**: kualitas probabilitas prediksi yang dihasilkan model.

**Justifikasi pemilihan metrik:** Pemilihan metrik evaluasi sesuai dengan Bab 3.2, yaitu membangun model klasifikasi multikelas untuk mengidentifikasi status gizi balita ke dalam empat kategori: normal, severely stunted, stunted, dan tinggi.

Accuracy digunakan untuk mengukur ketepatan prediksi model secara keseluruhan. Namun, accuracy saja tidak cukup karena distribusi kelas pada dataset tidak seimbang, sehingga model berpotensi memperoleh accuracy tinggi tanpa memberikan performa yang baik pada seluruh kategori.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
- Accuracy              : 0.9855
- Precision (Macro)     : 0.9794
- Recall (Macro)        : 0.9784
- F1-Score (Macro)      : 0.9789
- F1-Score (Weighted)   : 0.9855
- Recall (stunted)      : 0.9532
- Recall (severely stunted) : 0.9826
- Log Loss              : 0.5241
- Inference Time        : 15.9849 ms
```

**Confusion Matrix / Visualization:**  
<img src="/img/cm_decision_tree_baseline.png" width="400" alt="cm_baseline">

#### 7.2.2 Model 2 (Advanced/ML)

**A. Random Forest (Tuned)**
**Metrik:**
```
- Accuracy              : 0.9883
- Precision (Macro)     : 0.9840
- Recall (Macro)        : 0.9831
- F1-Score (Macro)      : 0.9836
- F1-Score (Weighted)   : 0.9883
- Recall (stunted)      : 0.9622
- Recall (severely stunted) : 0.9877
- Log Loss              : 0.0348
- Inference Time        : 218.3236 ms
```

**Confusion Matrix / Visualization:**  
<img src="/img/cm_random_forest_tuned.png" width="400" alt="cm_randomforest">

**B. LightGBM (Tuned)**
**Metrik:**
```
- Accuracy              : 0.9851
- Precision (Macro)     : 0.9761
- Recall (Macro)        : 0.9825
- F1-Score (Macro)      : 0.9792
- F1-Score (Weighted)   : 0.9852
- Recall (stunted)      : 0.9743
- Recall (severely stunted) : 0.9765
- Log Loss              : 0.0450
- Inference Time        : 2013.2866 ms
```

**Confusion Matrix / Visualization:**  
<img src="/img/cm_lightgbm_tuned.png" width="400" alt="cm_LGBM">

**C. XGBoost (Tuned)**
**Metrik:**
```
- Accuracy              : 0.9839
- Precision (Macro)     : 0.9744
- Recall (Macro)        : 0.9809
- F1-Score (Macro)      : 0.9775
- F1-Score (Weighted)   : 0.9840
- Recall (stunted)      : 0.9653
- Recall (severely stunted) : 0.9796
- Log Loss              : 0.0427
- Inference Time        : 472.6534 ms
```

**Confusion Matrix / Visualization:**  
<img src="/img/cm_xgboost_tuned.png" width="400" alt="cm_XGB">

**Feature Importance (jika applicable):**  
<img src="/img/importantfeauture_advance.png" width="600" alt="importantfeauture_advance">

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Accuracy              : 0.9919
- Precision (Macro)     : 0.9865
- Recall (Macro)        : 0.9901
- F1-Score (Macro)      : 0.9882
- F1-Score (Weighted)   : 0.9919
- Recall (stunted)      : 0.9924
- Recall (severely stunted) : 0.9826
- Log Loss              : 0.0223
- Inference Time        : 662.0633 ms
```

**Classification Report per Kelas:**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9963 | 0.9950 | 0.9957 | 3.228 |
| Severely Stunted | 0.9969 | 0.9826 | 0.9897 | 978 |
| Stunted | 0.9549 | 0.9924 | 0.9733 | 662 |
| Tinggi | 0.9981 | 0.9904 | 0.9942 | 1.046 |
| **Macro Average** | **0.9865** | **0.9901** | **0.9882** | **5.914** |
| **Weighted Average** | **0.9921** | **0.9919** | **0.9919** | **5.914** |

**Confusion Matrix / Visualization:**  
<img src="/img/cm_mlp_neural_network_tuned.png" width="400" alt="cm_mlp">

**Training History:**  
<img src="/img/dl_optimization_learning_curves.png" width="900" alt="curver-dl">

**Test Set Predictions:**  

**5 Contoh Prediksi Benar (Test Set)**

| Index | Umur (bulan) | Jenis Kelamin | Tinggi Badan (cm) | Label Aktual | Prediksi Model | Confidence (%) |
|---|---:|---|---:|---|---|---:|
| 0 | 42.0 | perempuan | 106.900000 | normal | normal | 100.0 |
| 1 | 22.0 | perempuan | 82.700000 | normal | normal | 100.0 |
| 2 | 15.0 | perempuan | 69.900000 | stunted | stunted | 100.0 |
| 3 | 0.0 | laki-laki | 55.511469 | normal | normal | 62.0 |
| 5 | 50.0 | perempuan | 88.600000 | severely stunted | severely stunted | 100.0 |

**5 Contoh Prediksi Salah (Test Set)**

| Index | Umur (bulan) | Jenis Kelamin | Tinggi Badan (cm) | Label Aktual | Prediksi Model | Confidence (%) |
|---|---:|---|---:|---|---|---:|
| 4 | 58.0 | perempuan | 122.500000 | tinggi | normal | 90.989998 |
| 29 | 4.0 | perempuan | 55.500000 | severely stunted | stunted | 64.779999 |
| 143 | 7.0 | perempuan | 74.300000 | tinggi | normal | 64.519997 |
| 334 | 54.0 | laki-laki | 93.300000 | severely stunted | stunted | 77.709999 |
| 516 | 1.0 | perempuan | 49.869821 | normal | stunted | 60.810001 |

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Inference Time |
|---|---:|---:|---:|---:|---:|
| Decision Tree (Baseline) | 0.9855 | 0.9794 | 0.9784 | 0.9789 | 15.9849 ms |
| Random Forest (Tuned) | 0.9883 | 0.9840 | 0.9831 | 0.9836 | 218.3236 ms |
| LightGBM (Tuned) | 0.9851 | 0.9761 | 0.9825 | 0.9792 | 2013.2866 ms |
| XGBoost (Tuned) | 0.9839 | 0.9744 | 0.9809 | 0.9775 | 472.6534 ms |
| MLP Neural Network (Tuned) | 0.9919 | 0.9865 | 0.9901 | 0.9882 | 662.0633 ms |

**Visualisasi Perbandingan:**  
<img src="/img/barchart_all_model.png" width="900" alt="barchart_all_model">

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   MLP Neural Network (Tuned), Karena memperoleh Accuracy 0.9919, Precision (Macro) 0.9865, Recall (Macro) 0.9901, F1-Score (Macro) 0.9882, dan menghasilkan Log Loss terendah 0.0223

2. **Perbandingan dengan Baseline:**  
   Model baseline Decision Tree memperoleh Accuracy 0.9855 dan F1-Score (Macro) 0.9789.
   - MLP Neural Network mengalami peningkatan Accuracy 0.0064, dan F1-Score (Macro) meningkat 0.0093.
   - Random Forest menunjukkan peningkatan performa dibandingkan baseline dengan F1-Score (Macro) 0.9836.
   - LightGBM dan XGBoost menghasilkan F1-Score (Macro) 0.9792 dan 0.9775, sehingga belum melampaui baseline.

3. **Trade-off:**  
   Hasil evaluasi menunjukkan perbedaan performa dan efisiensi antarmodel. MLP memperoleh F1-Score (Macro) tertinggi 0.9882 dengan waktu inferensi 662.06 ms dan training 125.70 detik. Decision Tree memiliki inferensi tercepat (15.98 ms), sedangkan Random Forest menawarkan keseimbangan dengan F1-Score 0.9836 dan inferensi 218.32 ms. Dengan demikian, MLP unggul dalam akurasi klasifikasi, Decision Tree dalam kecepatan, dan Random Forest sebagai alternatif seimbang.

4. **Error Analysis:**  
   Berdasarkan hasil evaluasi MLP Neural Network, terdapat 48 sampel yang mengalami kesalahan klasifikasi(0.81% dari seluruh data pengujian).
   Kesalahan yang ditemukan antara lain:
   - Kategori `severely stunted` diprediksi sebagai `stunted`.
   - Kategori `tinggi` diprediksi sebagai `normal`.
   - Kategori `normal` diprediksi sebagai `stunted`.

   Kesalahan tersebut menunjukkan bahwa beberapa data memiliki karakteristik yang sulit dibedakan oleh model berdasarkan fitur yang tersedia.
   Selain itu, terdapat data dengan label aktual `normal` yang diprediksi sebagai `stunted` dengan confidence sebesar 0.9382. Ini berarti confidence yang tinggi tidak menjamin prediksi model benar.

5. **Overfitting/Underfitting & Generalization Gap:**  

| Model | Training Accuracy | Validation Accuracy | Gap | Test Accuracy | Indikasi |
|---|---:|---:|---:|---:|---|
| Decision Tree | 1.0000 | 0.9868 | 1.32 pp | 0.9855 | Kecenderungan overfitting ringan |
| Random Forest | 1.0000 | 0.9899 | 1.01 pp | 0.9883 | Kecenderungan overfitting ringan |
| XGBoost | 0.9922 | 0.9856 | 0.65 pp | 0.9839 | Generalisasi baik |
| LightGBM | 0.9920 | 0.9844 | 0.76 pp | 0.9851 | Generalisasi baik |
| MLP Neural Network | 0.9943 | 0.9934 | 0.09 pp | 0.9919 | Generalisasi sangat baik |

**Keterangan:** Gap merupakan selisih Training Accuracy dan Validation Accuracy. Nilai pp menunjukkan poin persentase.


6. **Kesesuaian Inductive Bias:**  
   Setiap model memiliki asumsi yang berbeda.

   - **Decision Tree:** Menggunakan pendekatan pembelajaran berbasis aturan dan pemisahan fitur. Waktu inferensinya paling cepat, tetapi performanya masih di bawah MLP dan Random Forest.
   - **Random Forest:** Menggabungkan beberapa decision tree untuk menghasilkan prediksi yang lebih stabil. Hasil evaluasi menunjukkan peningkatan performa dibandingkan baseline.
   - **LightGBM:** Menggunakan pendekatan gradient boosting berbasis pohon keputusan. Memperoleh Recall (Macro) 0.9825, tetapi waktu inferensinya paling lama.
   - **XGBoost:** Menggunakan pendekatan boosting untuk meningkatkan kemampuan klasifikasi. Memperoleh Recall (Macro) 0.9809, tetapi F1-Score (Macro) masih berada di bawah baseline.
   - **MLP Neural Network:** Mempelajari pola hubungan nonlinier melalui jaringan neuron. Evaluasi menunjukkan model memiliki performa terbaik berdasarkan Accuracy, Precision (Macro), Recall (Macro), dan F1-Score (Macro).

   Berdasarkan hasil tersebut, karakteristik pembelajaran MLP Neural Network menunjukkan kesesuaian yang baik terhadap pola data yang digunakan dalam eksperimen ini.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|---|---|---|---|
| Decision Tree memiliki F1-Score (Macro) lebih rendah dibandingkan MLP | [M] Model | Menggunakan MLP Neural Network sebagai model utama | F1-Score meningkat dari 0.9789 menjadi 0.9882 |
| Random Forest memiliki Recall kelas stunted sebesar 0.9622 | [L] Data | Melakukan pemeriksaan distribusi kelas dan mengevaluasi kebutuhan penanganan ketidakseimbangan data | Perlu dievaluasi kembali melalui eksperimen lanjutan |
| Terdapat 48 kesalahan klasifikasi pada MLP | [L] Data | Melakukan analisis terhadap sampel yang salah diklasifikasikan dan memeriksa kualitas fitur | Bertujuan mengurangi kesalahan prediksi |
| Beberapa model memiliki waktu inferensi lebih tinggi | [O] Optimasi | Melakukan optimasi waktu inferensi dan pengujian ulang model | Bertujuan meningkatkan efisiensi prediksi |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
MLP Neural Network (Tuned)

**Alasan:**  
 karena menghasilkan performa tertinggi pada sebagian besar metrik evaluasi yang digunakan. Pada test set(5.914 sampel), model memperoleh Accuracy 0.9919, Precision (Macro) 0.9865, Recall (Macro) 0.9901, F1-Score (Macro) 0.9882, dan menghasilkan Log Loss terendah 0.0223.

**Pencapaian Goals:**  
| Goal | Tercapai/Tidak | Keterangan/Penjelasan |
|---|---|---|
| Membangun model klasifikasi multikelas yang akurat dan sensitif | Tercapai | MLP berhasil mengklasifikasikan empat kategori status gizi dengan Recall Macro 0.9901. |
| Evaluasi komparatif lima model | Tercapai | Lima model berhasil dibandingkan pada test set yang sama, dengan MLP sebagai model terbaik. |
| Menentukan model optimal berdasarkan metrik dan efisiensi | Tercapai | MLP unggul dalam performa klasifikasi, dan Decision Tree unggul dalam inferensi tercepat. |
| Menghasilkan pipeline yang reproducible dan terstandar | Tercapai | Tahapan preprocessing hingga evaluasi telah didokumentasikan di GitHub |
| Kontribusi terhadap SDG 3 | Tercapai | Model berpotensi membantu identifikasi awal status gizi balita. |

### 8.2 Key Insights

**Insight dari Data:**
- Ketidakseimbangan distribusi kelas: pada dataset awal kategori normal mendominasi dengan 67.755 data (56,00%), dan kategori stunted 13.815 data (11,42%). Rasionya mendekati 5:1. Karena itu perlu adanya stratified splitting dan class weighting agar model tidak bias pada kelas mayoritas.
- Pentingnya kombinasi fitur antropometri: Tinggi badan tidak dapat digunakan secara terpisah karena distribusi tinggi badan antar kategori saling tumpang tindih.
- Hubungan antarfitur bersifat nonlinier, terlihat dari pola pertumbuhan umur dan tinggi badan yang melengkung serta batas antarkategori yang tidak sepenuhnya linear.

**Insight dari Modeling:**
- Model Deep Learning memberikan performa terbaik dengan Accuracy 0.9919 dan Macro F1-Score 0.9882, lebih tinggi dibanding Decision Tree sebagai baseline.
- Kompleksitas model tidak menjamin performa lebih tinggi. Random Forest mendekati MLP, sedangkan LightGBM dan XGBoost belum melampaui baseline. Penambahan Dropout dan Batch Normalization juga menurunkan Validation Accuracy MLP dari 0.9934 menjadi 0.9319.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|---|---|---|
| **L – Learning Problem** | Klasifikasi empat kategori status gizi, menghapus 81.574 duplikasi, memilih tiga fitur, stratified splitting 70:15:15, dan class weighting. | Kualitas data, pemilihan fitur, dan penanganan kelas minoritas memengaruhi performa model. |
| **M – Model Design** | Mengembangkan Decision Tree, Random Forest, XGBoost, LightGBM, dan MLP. | Setiap algoritma memiliki karakteristik berbeda; MLP mampu mempelajari hubungan nonlinier. |
| **O – Optimization** | Melakukan tuning model advanced dan menguji empat konfigurasi MLP. Exp-1 dipilih sebagai konfigurasi final. | Optimasi tidak selalu meningkatkan performa sehingga perlu dibuktikan melalui validasi. |
| **P – Predict & Evaluate** | Menguji lima model pada 5.914 sampel menggunakan Accuracy, Precision, Recall, F1-Score, Confusion Matrix, dan Log Loss. MLP menjadi model terbaik. | Evaluasi perlu memperhatikan Macro F1-Score dan Recall, terutama pada kelas minoritas. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Proyek ini menghasilkan model klasifikasi status gizi balita berbasis Machine Learning dan Deep Learning yang dapat dimanfaatkan sebagai dasar pengembangan sistem pendukung keputusan (decision support system) bagi kader posyandu dan tenaga kesehatan.

**Kontribusi terhadap SDGs:**  
Proyek ini mendukung Sustainable Development Goal (SDG) 3 – Kehidupan Sehat dan Sejahtera, Kontribusi proyek diwujudkan melalui pengembangan model klasifikasi status gizi berdasarkan data antropometri balita. Hasil tersebut menunjukkan potensi model dalam membantu proses identifikasi stunting pada balita.

**Pembelajaran yang didapat:**  
Melalui proyek ini, diperoleh pemahaman bahwa Machine Learning tidak hanya berfokus pada algoritma, tetapi juga keseluruhan prosesnya mulai dari perumusan masalah, karakteristik data, preprocessing, perancangan model, optimasi, hingga evaluasi.

---

## 9. FUTURE WORK (Opsional)

## 9. FUTURE WORK

Saran pengembangan untuk proyek selanjutnya:

**Data:**
- [x] Mengumpulkan lebih banyak data
- [x] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Alasan:** Penambahan jumlah dan variasi data diperlukan agar model dapat mempelajari karakteristik balita yang lebih beragam dan meningkatkan kemampuan generalisasi.

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [x] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Alasan:** Mengembangkan arsitektur dan tuning hyperparameter untuk memperoleh performa yang lebih optimal. 

**Deployment:**
- [x] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Alasan:** Memudahkan integrasi model dengan aplikasi lain sehingga prediksi dapat dilakukan secara otomatis.

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [x] Improving inference speed
- [ ] Reducing model size

**Alasan:** Mengurangi waktu prediksi MLP agar lebih efisien ketika digunakan dalam aplikasi.

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [[https://github.com/azzaauliyaul/Detection-of-Stunting-in-Indonesian-Toddlers](https://github.com/azzaauliyaul/Detection-of-Stunting-in-Indonesian-Toddlers.git)]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
Detection-of-Stunting-in-Indonesian-Toddlers/
├── data/
│   ├── data_balita.csv                      # dataset mentah
│   ├── preprocessed_stunting_data.joblib    # data hasil preprocessing
│   └── dl_optimization_experiments.csv      # log eksperimen optimasi deep learning
├── docs/
│   ├── 09_LAMPIRAN_B.md
│   ├── 09_minggu9.md
│   └── Laporan_Proyek_ML_LMOP.md            # laporan proyek
├── img/
│   ├── Scatter-plot.png                     # visualisasi data (EDA)
│   ├── bar-plot.png
│   ├── box-plot.png
│   ├── cm_decision_tree_baseline.png        # confusion matrix per model
│   ├── cm_random_forest_tuned.png
│   ├── cm_xgboost_tuned.png
│   ├── cm_lightgbm_tuned.png
│   ├── cm_mlp_neural_network_tuned.png
│   ├── importantfeauture_advance.png
│   └── dl_optimization_learning_curves.png  # kurva belajar optimasi DL
├── misclassified/                           # kesalahan deteksi per model
│   ├── wrong_decision_tree_baseline.csv
│   ├── wrong_random_forest_tuned.csv
│   ├── wrong_xgboost_tuned.csv
│   ├── wrong_lightgbm_tuned.csv
│   └── wrong_mlp_neural_network_tuned.csv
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

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==2.4.6
pandas==2.2.3
scikit-learn==1.6.1
matplotlib==3.10.0


# Deep Learning Framework (pilih salah satu)
tensorflow==2.21.0  

# Additional libraries (sesuaikan)
xgboost==3.4.1
lightgbm==4.6.0
joblib 1.6.0
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [x] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
