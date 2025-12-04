# Laporan Proyek Machine Learning - Rizka Nandya Septian
Judul Proyek : **Prediksi Dampak Perubahan Iklim terhadap Hasil Pertanian Menggunakan Model Regresi dan Klasifikasi**

## Domain Proyek
### Latar Belakang
Perubahan iklim merupakan tantangan global yang berdampak luas terhadap berbagai sektor kehidupan, salah satunya adalah sektor pertanian. Perubahan suhu rata-rata, fluktuasi curah hujan, peningkatan kejadian cuaca ekstrem, serta meningkatnya konsentrasi karbon dioksida (CO₂) di atmosfer, semuanya berkontribusi terhadap penurunan produktivitas pertanian. Sektor ini sangat rentan terhadap ketidakpastian iklim karena tanaman memiliki siklus hidup yang panjang dan sangat tergantung pada kondisi lingkungan yang stabil dan dapat diprediksi.

Menurut laporan Darwin (1995) dari US Department of Agriculture, perubahan iklim global dapat mengakibatkan redistribusi hasil pertanian secara geografis dan mempengaruhi ketahanan pangan dunia. Penelitian lainnya oleh Smith et al. (2007) dalam laporan IPCC menyatakan bahwa sektor pertanian tidak hanya menjadi korban perubahan iklim, tetapi juga memiliki potensi untuk menjadi bagian dari solusi melalui adaptasi dan mitigasi yang tepat.

Seiring dengan meningkatnya kebutuhan akan ketahanan pangan yang berkelanjutan, penting untuk membekali pembuat kebijakan dan pelaku pertanian dengan alat prediksi yang andal untuk memperkirakan hasil panen berdasarkan faktor-faktor iklim dan agronomis. Pendekatan berbasis Predictive Analytics dengan dukungan Machine Learning memungkinkan identifikasi pola tersembunyi dan prediksi berbasis data historis, yang dapat memberikan wawasan untuk pengambilan keputusan yang lebih baik dalam manajemen pertanian.

### Mengapa dan Bagaimana Permasalahan Diselesaikan
* Ketidakpastian iklim berdampak langsung pada ketersediaan pangan dan pendapatan petani.
* Pengelolaan sumber daya seperti air, pupuk, dan pestisida membutuhkan informasi prediktif untuk efisiensi.
* Kegagalan panen dapat mengakibatkan kerugian ekonomi yang signifikan dan kelangkaan pangan.
* Dengan membangun model prediktif berbasis algoritma machine learning seperti Linear Regression, Random Forest, Gradient Boosting, dan SVR, kita dapat mengevaluasi dan memilih model terbaik yang mampu memprediksi hasil panen secara akurat berdasarkan variabel iklim, agronomis, dan lainnya.

### Referensi
* Darwin, R. (1995). World agriculture and climate change: Economic adaptations (No. 703). US Department of Agriculture, Economic Research Service.
* Smith, P., Martino, Z., & Cai, D. (2007). 'Agriculture', in Climate change 2007: mitigation.

## Business Understanding
### Problem Statements
1. Bagaimana pengaruh perubahan iklim terhadap hasil panen (crop yield)?
2. Dapatkah model machine learning memprediksi hasil panen dengan akurasi yang baik?
3. Bagaimana prediksi hasil panen dikategorikan?

### Goals
1. Mengetahui hubungan antara variabel iklim dan hasil panen.
2. Membangun model prediktif yang akurat untuk memprediksi hasil panen.
3. Melakukan klasifikasi terhadap kategori hasil panen menggunakan confusion matrix.

### Solution Statements
1. Menerapkan dan mengevaluasi beberapa model regresi: **Linear Regression**, **Random Forest**, **Gradient Boosting**, dan **Support Vector Regression (SVR)**.
2. Mengukur performa model menggunakan **Mean Squared Error (MSE)** dan **R² Score**.
3. Menerapkan evaluasi klasifikasi menggunakan **Confusion Matrix**.

## Data Understanding
Dataset digunakan dari Kaggle, terkait dampak perubahan iklim terhadap pertanian.
**Sumber data**: Kaggle Dataset - 🌍 Climate Change Impact on Agriculture 🌱 (*https://www.kaggle.com/datasets/waqi786/climate-change-impact-on-agriculture*)

### Variabel-variabel pada dataset:
1. `Year`: Tahun pengamatan
2. `Country`: Negara pengamatan
3. `Region`: Wilayah atau benua tersebut
4. `Crop_Type`: Jenis tanaman 
5. `Average_Temperature_C`: Suhu rata-rata tahunan
6. `Total_Precipitation_mm`: Total curah hujan tahunan
7. `CO2_Emission_MT`: Emisi karbon dioksida
8. `Crop_Yield_MT_per_HA`: Hasil panen dalam metrik ton per hektar
9. `Extreme_Weather_Events`: Jumlah kejadian cuaca ekstrem
10. `Irrigation_Access_%`: Persentase akses irigasi pada area pertanian
11. `Pesticide_Use_KG_per_HA`: Jumlah pestisida yang digunakan per hektar dalam kilogram
12. `Fertilizer_Use_KG_per_HA`: Jumlah pupuk yang digunakan per hektar dalam kilogram
13. `Soil_Health_Index`: Indeks kualitas tanah
14. `Adaptation_Strategies`: Strategi adaptasi yang diterapkan
15. `Economic_Impact_Million_USD`: Dampak ekonomi akibat perubahan iklim dalam juta USD

### Tipe Data Setiap Variabel:
![Tipe Data Variabel](image-2.png)

### Ringkasan Dataset
* Total data: 10.000 baris
* Kolom numerik: 11 kolom (float64 + int64)
* Kolom kategorikal: 4 kolom (Country, Region, Crop_Type, Adaptation_Strategies)

### Fitur yang Digunakan
1. Seluruh kolom numerik kecuali Year dan Crop_Yield_MT_per_HA.

### Exploratory Data Analysis (EDA)
**Langkah eksplorasi data (EDA)**:
1. **Pemeriksaan Awal Dataset**: Mengecek dimensi data, tipe data tiap kolom, dan statistik deskriptif.
2. **Visualisasi dan Distribusi Fitur Numerik**: Visualisasi distribusi dilakukan untuk melihat penyebaran nilai tiap fitur numerik menggunakan histogram.
3. **Deteksi dan Visualisasi Outlier**: Menggunakan boxplot untuk fitur numerik.
4. **Korelasi Antar Fitur**: Menggunakan heatmap untuk melihat hubungan antar variabel numerik.
5. **Scatter Plot Fitur Penting terhadap Target**: Untuk memahami pola hubungan non-linear antara fitur penting dan hasil panen.
6. **Distribusi Data Per Tahun**: Memeriksa distribusi data berdasarkan tahun untuk melihat potensi ketimpangan data.
7. **Visualisasi rata-rata hasil panen per tahun**: Langkah ini dilakukan untuk melihat bagaimana produktivitas pertanian (dalam metrik ton per hektar) berubah dari waktu ke waktu.
8. **Insights**:
* Dataset terdiri dari 10.000 baris data.
* Distribusi data per tahun relatif merata, namun terdapat beberapa tahun dengan jumlah data lebih sedikit yang dapat menjadi perhatian.

## Data Preparation
1. **Pemeriksaan Missing dan Duplicate Value**: Memeriksa setiap kolom yang terdapat data yang hilang ataupun duplikat. *Alasan*: Pemeriksaan missing dan duplicate value merupakan langkah awal yang krusial dalam pembersihan data (data cleaning) karena memengaruhi keakuratan, efisiensi, dan hasil akhir model machine learning. Pada dataset yang digunakan tidak terdapat data yang hilang ataupun duplikat, maka langkah selanjutnya bisa langsung dilakukan tanpa perlu mengatasi missing dan duplicate value.
2. **Drop Variabel Kategorikal**: Beberapa kolom kategorikal seperti Country, Region, Adaptation_Strategies, dan Crop_Type dihapus untuk menyederhanakan model dan menghindari encoding yang terlalu kompleks. *Alasan*:
* Kolom seperti Adaptation_Strategies sulit diencode secara numerik karena isinya berupa teks bebas atau kategori banyak.
* Country dan Region memiliki cardinality tinggi yang dapat mempersulit model jika tidak dilakukan encoding dengan teknik kompleks.
3. **Scaling Numeric Columns**: Semua fitur numerik (selain Year) di-scale menggunakan StandardScaler. *Alasan*:
Model seperti Support Vector Regression (SVR) dan Gradient Boosting sensitif terhadap skala data. Proses scaling ini penting untuk memastikan performa optimal dan stabilitas model machine learning, serta menjaga agar setiap fitur memiliki kontribusi yang adil dalam proses pelatihan. Kolom Year tidak dilakukan scaling karena Year merepresentasikan waktu (urutan kronologis) dan bukan fitur numerik dalam konteks variabel independen berskala.
4. **Hasil Data Preparation**:
* Dataset terdiri dari:
** 1 kolom waktu: Year
** 10 kolom fitur numerik: hasil dari proses StandardScaler, artinya semua fitur numerik memiliki mean ≈ 0 dan standar deviasi ≈ 1
* Variasi Data Terlihat Jelas pada Beberapa Fitur.
5. **Split Data**: Data dibagi menjadi data latih (80%) dan data uji (20%) dengan train_test_split dan parameter random_state=42 untuk menjaga konsistensi hasil.

## Modeling
**Model yang digunakan**:
1. **Linear Regression**: Linear Regression adalah model regresi yang mencari hubungan linear antara variabel independen (fitur) dan variabel dependen (target). Model ini berusaha menemukan koefisien β sehingga prediksi meminimalkan kesalahan kuadrat antara nilai prediksi dan nilai aktual.
2. **Random Forest**: Random Forest adalah metode ensemble learning yang membangun banyak pohon keputusan (decision trees) secara acak (bagging). Setiap pohon dilatih pada subset data dan subset fitur yang berbeda, kemudian prediksi akhir diperoleh dengan rata-rata prediksi semua pohon. 
3. **Gradient Boosting**: Gradient Boosting adalah teknik ensemble boosting yang membangun model secara berurutan, di mana setiap model baru berusaha memperbaiki kesalahan model sebelumnya dengan meminimalkan loss function secara gradien. 
4. **Support Vector Regressor (SVR)**: SVR adalah metode regresi berbasis Support Vector Machine yang mencari fungsi regresi dengan margin kesalahan maksimum, artinya meminimalkan kesalahan prediksi dalam batas toleransi tertentu (epsilon-insensitive tube). 

**Proses**:
1. **Tujuan Pemodelan**: Tujuan dari tahap pemodelan ini adalah untuk memprediksi hasil panen pertanian (Crop_Yield_MT_per_HA) berdasarkan sejumlah fitur numerik yang telah melalui proses data preparation. 
2. **Definisi Target dan Fitur**:
* Target (variabel yang diprediksi): Crop_Yield_MT_per_HA
* Fitur (variabel input): seluruh kolom numerik hasil data preparation, kecuali Crop_Yield_MT_per_HA (target) dan Year.
3. **Inisialisasi Model**: Linear Regression, Random Forest, Gradient Boosting, dan SVR yang digunakan diinisialisasi di dalam models.
* *Linear Regression*: Model ini digunakan dengan pengaturan default dari library scikit-learn tanpa perubahan parameter.
* *Random Forest Regressor*: Model Random Forest diinisialisasi menggunakan random_state=42 untuk memastikan reprodusibilitas hasil. Parameter lain seperti n_estimators, max_depth, dan min_samples_split dibiarkan pada nilai default dari pustaka scikit-learn.
* *Gradient Boosting Regressor*: Sama seperti Random Forest, model ini juga menggunakan random_state=42 untuk konsistensi percobaan. Parameter lainnya masih menggunakan nilai default pada tahap awal ini.
* *Support Vector Regressor (SVR)*:  Model SVR digunakan dengan semua parameter default. Tidak ada pengaturan random_state karena SVR tidak bersifat stokastik dalam implementasinya.
4. **Melatih model**: Empat algoritma regresi dipilih untuk dievaluasi performanya. Setiap model dilatih menggunakan data latih dan dievaluasi terhadap data uji menggunakan metrik:
* Mean Squared Error (MSE) – semakin kecil semakin baik.
* R² Score (Coefficient of Determination) – semakin mendekati 1 semakin baik.
5. **Hasil Evaluasi Model**:
* Linear Regression = MSE 0.4590 | R² Score 0.5651
* Random Forest     = MSE 0.4015 | R² Score 0.6196
* Gradient Boosting = MSE 0.3827 | R² Score 0.6374
* SVR               = MSE 0.4514 | R² Score 0.5724
6. **Membandingkan Model**: Melihat hasil evaluasi awal model untuk menentukan model yang terbaik. Berdasarkan nilai R² Score, Gradient Boosting menunjukkan performa terbaik.
7. **Hyperparameter Tuning (Improvement)**: Karena Gradient Boosting memberikan performa terbaik, dilakukan peningkatan model (model improvement) dengan GridSearchCV untuk mencari kombinasi hyperparameter terbaik. 
* Grid Search akan mencoba setiap kombinasi parameter yang sudah ditentukan di dalam grid (daftar nilai parameter) secara sistematis. 
Parameter Grid Search:
* n_estimators: Jumlah pohon keputusan dalam ensemble. Nilai dicoba adalah 100 dan 200.
* learning_rate: Tingkat kontribusi masing-masing pohon baru pada model akhir, dengan nilai 0.05, 0.1, dan 0.2. Semakin kecil nilai ini, model belajar lebih lambat tapi lebih stabil.
* 'max_depth': Kedalaman maksimum setiap pohon keputusan, dengan nilai 3, 5, dan 7.
* Cross-validation (cv=3) digunakan untuk memastikan model tidak overfitting pada data latih, dengan membagi data latih menjadi 3 bagian, melatih model pada 2 bagian dan menguji pada 1 bagian secara bergantian.
* Scoring Metric:
Menggunakan r2 (Coefficient of Determination) sebagai metrik evaluasi utama, yang menunjukkan seberapa baik model menjelaskan variabilitas data.
8. **Hasil Hyperparameter Tuning**:
Model dengan kombinasi parameter ini memberikan peningkatan performa, dengan *R² meningkat* dari 0.6374 menjadi 0.6402 pada data uji.

**Kelebihan dan Kekurangan**:
1. **Linear Regression**:
* (+) Cepat dan mudah diinterpretasikan.
* (-) Kurang akurat dan tidak menangkap pola non-linear.
2. **Random Forest**:
* (+) Akurat dan tahan terhadap overfitting.
* (-) Kurang transparan dan lebih lambat dari model linear.
3. **Gradient Boosting**:
* (+) Paling akurat dalam prediksi berdasarkan R² dan MSE.
* (-) Waktu pelatihan lebih lama dan butuh tuning parameter.
4. **SVR**:
* (+) Efektif untuk data kecil dan toleransi error sempit.
* (-) Performanya masih kalah dibanding model ensemble.

**Kesimpulan Pemodelan**:
Model terbaik adalah **Gradient Boosting Regressor**. Alasan pemilihan:
* Memiliki R² Score tertinggi dan MSE terendah dibanding model lain pada evaluasi awal.
* Setelah dilakukan hyperparameter tuning, performanya meningkat menjadi R² = 0.6402, menunjukkan kemampuan model yang lebih akurat dalam memprediksi hasil panen.

## Evaluation
**Metrik Evaluasi**:
1. Model Regresi (untuk memprediksi Crop Yield MT per HA), dengan metrik evaluasi: Mean Squared Error (MSE) dan R-squared (R²).
2. Model Klasifikasi: berdasarkan prediksi model Gradient Boosting yang dikonversi menjadi kelas (Low/High) menggunakan median target. Metrik evaluasi: Accuracy, Precision, Recall, F1 Score, Confusion Matrix, Classification Report.

**Penjelasan Metrik Evaluasi**:
Metrik Evaluasi untuk Regresi :
1. **Mean Squared Error (MSE)**:
MSE mengukur rata-rata kuadrat dari selisih antara nilai aktual (yᵢ) dan nilai prediksi (ŷᵢ) dari model.
* MSE memberikan penalti lebih besar terhadap kesalahan prediksi yang jauh dari nilai sebenarnya karena kuadrat dari error.
* Nilai MSE lebih kecil menandakan performa model yang lebih baik.
* Cocok untuk meminimalkan error secara umum, tetapi sensitif terhadap outlier.
2. **R² Score (Coefficient of Determination)**:
R² menunjukkan seberapa besar proporsi variansi dari variabel target yang dapat dijelaskan oleh model.
* Nilai R² berada antara 0 dan 1.
* R² = 1 artinya model memprediksi data dengan sempurna.
* R² = 0 berarti model tidak menjelaskan variansi target sama sekali.
Metrik Evaluasi untuk Klasifikasi: 
3.  **Accuracy**
Mengukur proporsi prediksi yang benar dibandingkan dengan seluruh data.
* Cocok digunakan ketika distribusi kelas seimbang.
* Tidak cukup jika data tidak seimbang, karena bisa menyesatkan.
4. **Precision**:
Mengukur seberapa akurat model dalam memprediksi kelas positif.
* Berguna ketika false positive memiliki konsekuensi tinggi.
* Semakin tinggi precision, semakin sedikit kesalahan prediksi positif.
5. **Recall**:
Mengukur seberapa baik model menangkap seluruh data positif aktual.
* Penting saat false negative lebih berisiko (misalnya, dalam diagnosis penyakit).
* Recall tinggi berarti model tidak banyak melewatkan data positif.
6. **F1 Score**:
Menggabungkan precision dan recall dalam satu nilai metrik.
* Memberikan keseimbangan antara precision dan recall.
* Berguna saat data tidak seimbang atau ketika kita ingin menghindari trade-off yang ekstrem antara precision dan recall.
7. **Confusion Matrix**:
Menampilkan jumlah TP, TN, FP, dan FN secara langsung untuk mengevaluasi model klasifikasi.
* Membantu memahami kesalahan prediksi lebih rinci.
* Menjadi dasar untuk menghitung metrik lain seperti accuracy, precision, recall, dan F1-score.

**Hasil Metrik Evaluasi**:
1. Model Regresi - sebelum Tuning:
* Linear Regression = MSE	0.4590 | R² 0.5651
* Random Forest = MSE 0.4015 | R² 0.6196
* Gradient Boosting = MSE 0.3827 | R² 0.6374
* SVR = MSE 0.4514 | R² 0.5724
* Perbandingan Hasil Metrik Model Regresi sebelum Tuning ![Perbandingan 4 Model](image-1.png)
2. Model Regresi - Setelah Tuning Gradient Boosting
Model Gradient Boosting di-tuning menggunakan GridSearchCV dengan parameter: 
* 'n_estimators': [100, 200]
* 'learning_rate': [0.05, 0.1, 0.2]
* 'max_depth': [3, 5, 7]
* Cross-validation: cv=3
* Scoring: 'r2'
* Hasil evaluasi model setelah tuning:
MSE: 0.3801 | 
R²: 0.6402 
2. Model Klasifikasi - Gradient Boosting
* Accuracy: 0.7830
* Precision: 0.78
* Recall: 0.78
* F1 Score: 0.79
7. Confusion Matrix
[[747 225]
 [209 819]]

![Confusion Matrix - Gradien Booster](image.png)

**Insights**:
1. False Negative (209): Ada 209 kasus di mana hasil panen sebenarnya tinggi, tapi diprediksi rendah. 
2. False Positive (225): Ada 225 kasus di mana model memprediksi hasil panen tinggi, padahal sebenarnya rendah. 
3. Model klasifikasi ini mampu mengategorikan hasil panen (tinggi/rendah) dengan akurasi dan F1 Score yang cukup baik. Namun, jumlah False Positive dan False Negative yang cukup tinggi menunjukkan bahwa Model masih memiliki ruang untuk ditingkatkan (misalnya dengan tuning hyperparameter atau feature selection).