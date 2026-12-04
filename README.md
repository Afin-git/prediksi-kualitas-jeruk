# 🍊 Orange Quality Classifier

Aplikasi web berbasis **Machine Learning** untuk mengklasifikasikan kualitas jeruk (**Bagus**, **Sedang**, atau **Jelek**) berdasarkan karakteristik fisik dan informasi asal jeruk. Model dilatih menggunakan **Logistic Regression** dan ditampilkan lewat antarmuka interaktif **Streamlit**.

## 📌 Fitur Utama

- Input karakteristik jeruk lewat sidebar interaktif (slider dan dropdown)
- Ringkasan karakteristik jeruk yang dimasukkan
- Prediksi kualitas jeruk dengan satu klik
- Menampilkan **confidence score** (probabilitas tertinggi dari model)
- Visualisasi **probabilitas setiap kelas** (bar chart dan tabel)
- Tampilan responsif dengan tema oranye

## 📂 Struktur Project

```
.
├── app.py                           # Aplikasi Streamlit
├── Belajar_Klasifikasi_Jeruk.ipynb  # Notebook eksplorasi data dan pelatihan model
├── jeruk_balance_500.csv            # Dataset
├── model_klasifikasi_jeruk.joblib   # Model hasil pelatihan (dibuat dari notebook)
├── requirements.txt                 # Daftar dependensi
└── README.md
```

## 📊 Dataset

Dataset `jeruk_balance_500.csv` berisi data karakteristik jeruk dengan kolom berikut:

| Kolom         | Tipe        | Keterangan                          |
| ------------- | ----------- | ----------------------------------- |
| `diameter`    | Numerik     | Diameter jeruk (cm)                 |
| `berat`       | Numerik     | Berat jeruk (gram)                  |
| `tebal_kulit` | Numerik     | Tebal kulit jeruk (cm)              |
| `kadar_gula`  | Numerik     | Kadar gula (°Brix)                  |
| `asal_daerah` | Kategorikal | Kalimantan, Jawa Barat, Jawa Tengah |
| `warna`       | Ordinal     | hijau, kuning, oranye               |
| `musim_panen` | Kategorikal | kemarau, hujan                      |
| `kualitas`    | **Target**  | Bagus, Sedang, Jelek                |

## 🧠 Alur Pemodelan

Seluruh proses ada di notebook `Belajar_Klasifikasi_Jeruk.ipynb`:

1. **Eksplorasi data**: cek dimensi, tipe data, statistik deskriptif, dan distribusi tiap kategori
2. **Visualisasi**: scatter plot _Diameter vs Berat_ dan _Tebal Kulit vs Kadar Gula_ berdasarkan kelas kualitas
3. **Preprocessing** (dengan `ColumnTransformer`):
   - `StandardScaler` untuk fitur numerik
   - `OneHotEncoder` untuk `asal_daerah` dan `musim_panen`
   - `OrdinalEncoder` untuk `warna` (hijau → kuning → oranye)
4. **Pelatihan model**: `LogisticRegression` dalam satu `Pipeline` bersama preprocessing
5. **Pembagian data**: 80% data latih dan 20% data uji (`random_state=42`)
6. **Evaluasi**: accuracy, classification report, dan confusion matrix
7. **Penyimpanan model**: diekspor ke `model_klasifikasi_jeruk.joblib` dengan `joblib`

> **Hasil evaluasi:** _isi dengan nilai accuracy dari notebook kamu, misalnya `Accuracy: xx%`_

## 🛠️ Teknologi yang Digunakan

- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib
- Matplotlib (untuk visualisasi di notebook)

## 🚀 Cara Menjalankan

### 1. Clone repository

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

### 2. (Opsional) Buat virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Pastikan file model tersedia

File `model_klasifikasi_jeruk.joblib` harus berada di folder yang sama dengan `app.py`. Jika belum ada, jalankan seluruh sel pada notebook `Belajar_Klasifikasi_Jeruk.ipynb` untuk menghasilkannya.

> ⚠️ Gunakan versi `scikit-learn` yang sama dengan saat model dilatih agar model bisa dimuat tanpa error.

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

## 🖥️ Cara Menggunakan Aplikasi

1. Atur parameter jeruk pada **sidebar**: diameter, berat, tebal kulit, kadar gula, asal daerah, warna, dan musim panen.
2. Lihat ringkasan karakteristik di bagian kiri.
3. Klik tombol **🍊 PREDIKSI KUALITAS JERUK**.
4. Hasil prediksi, confidence score, dan probabilitas tiap kelas akan muncul di bagian kanan.

## ⚠️ Catatan

- Confidence score adalah probabilitas tertinggi yang dihasilkan model, **bukan jaminan** bahwa prediksi pasti benar.
- Project ini dibuat untuk tujuan pembelajaran, sehingga hasilnya sebaiknya tidak dijadikan satu-satunya acuan untuk menentukan kualitas jeruk secara nyata.

## 📄 Refrensi

(https://www.youtube.com/watch?v=1X9uogcEl8g&t=3400s)

## 👤 Pembuat

**Afin Faza**
