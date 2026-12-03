# IF3070_G03_Johanes

Repository Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial oleh Kelompok 03 - Johanes. Repository ini berisi dua persoalan:

1. **Klasifikasi phishing**: memprediksi peluang sebuah URL merupakan situs phishing. Modelnya adalah Decision Tree Learning (C4.5), Logistic Regression (L1, L2, Elastic Net), dan Naive Bayes.
2. **Prediksi rating pemain bola**: memprediksi rating keseluruhan pemain. Modelnya adalah Linear Regression (normal equation, gradient descent, dan mini-batch gradient descent dengan regularisasi L1 dan L2).

Semua model diimplementasikan from scratch dengan NumPy, lalu dibandingkan dengan scikit-learn.

## Struktur Repository

```
IF3070_G03_Johanes/
├── data/
│   ├── klasifikasi/          # train.csv, test.csv, sample_submission.csv (phishing)
│   └── regresi/              # train.csv, test.csv, sample_submission.csv (bola)
├── docs/                     # laporan
├── output/
│   ├── klasifikasi/          # submission dan model hasil notebook klasifikasi
│   └── regresi/              # submission, model, dan hasil CV notebook regresi
├── src/
│   ├── models/               # implementasi model from scratch
│   │   ├── dtl.py            
│   │   ├── logistic_regression.py
│   │   ├── naive_bayes.py
│   │   └── linear_regression.py
│   ├── notebooks/
│   │   ├── klasifikasi_v2.ipynb   # notebook klasifikasi phishing
│   │   └── regresi.ipynb          # notebook prediksi rating pemain
│   └── tests/                # pengujian model
├── pytest.ini
└── README.md
```

## Setup

1. Pasang Python 3.10 atau lebih baru.
2. Clone repository ini.
   ```
   git clone <url-repository>
   cd IF3070_G03_Johanes
   ```
3. (Opsional) Buat virtual environment.
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Linux / macOS
   ```
4. Pasang library yang dibutuhkan. scikit-learn hanya dipakai untuk preprocessing di notebook klasifikasi, validasi, dan pembanding.
   ```
   pip install numpy pandas matplotlib scikit-learn jupyter pytest
   ```
5. Pastikan dataset ada di `data/klasifikasi/` dan `data/regresi/`, masing-masing berisi `train.csv`, `test.csv`, dan `sample_submission.csv`.

## Cara Menjalankan

Notebook harus dijalankan dari dalam folder repository karena notebook mencari folder `src/` dan `data/` secara otomatis.

1. Buka Jupyter dari root repository.
   ```
   jupyter notebook
   ```
2. **Klasifikasi phishing**: buka `src/notebooks/klasifikasi_v2.ipynb`, lalu jalankan semua sel (Run All). Hasil submission tersimpan di `output/klasifikasi/submission.csv`.
3. **Prediksi rating pemain**: buka `src/notebooks/regresi.ipynb`, lalu jalankan semua sel (Run All). Hasil submission dan model tersimpan di `output/regresi/`.

Kedua notebook memakai seed tetap (42) sehingga hasilnya dapat direproduksi.

Untuk menjalankan pengujian model:
```
pytest
```

## Pembagian Tugas

| Nama | NIM | Tugas |
| --- | --- | --- |
| Keisha Sakura Widjaja | 18224002 | Implementasi DTL |
| Indanna Halwah Raqiqah Masyhur | 18224014 | Validasi eksperimen Linear Regression, perbandingan Linear Regression dengan scikit-learn, integrasi notebook regresi bola |
| Claudia Melati Krid | 18224032 | Implementasi Logistic Regression, integrasi notebook phishing |
| Zahra Zahidah Putri Ruchwijaya | 18224058 | Implementasi Naive Bayes, integrasi notebook phishing |
| Johanes Sebastian Siddhadeza | 18224062 | Implementasi Linear Regression from scratch, implementasi Regression Processor, integrasi notebook regresi bola |
