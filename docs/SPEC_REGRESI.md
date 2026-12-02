# SPEC REGRESI (Rating Pemain Sepak Bola), IF3070_G03

Versi 2. Menggantikan tabel kesepakatan awal. Taruh di repo: `docs/SPEC_REGRESI.md`.

## 1. Fakta data (dari eksplorasi train.csv dan test.csv)

| Hal | Temuan |
|---|---|
| Ukuran | train 12.883 baris x 50 kolom; test 5.522 baris x 49 kolom (tanpa `target`) |
| Target | `target` integer 47–91, mean 65,7, std 7,0 |
| Format submit | `id,target` (float), 5.522 baris, urutan `id` sama persis dengan `test.csv` |
| Duplikat | 0 baris duplikat; `id` unik |
| Nilai negatif | tidak ada |
| Kategori hanya di test | tidak ada (`posisi_utama`, `tipe_badan`, `kaki_dominan`) |

Missing value di train (di test proporsinya mirip):

| Kolom | Missing |
|---|---|
| `nilai_pasar` | 1.866 (14,5%) |
| `tipe_badan` | 1.427 (11,1%) |
| `klausul_pelepasan` | 992 (7,7%) |
| `posisi_utama` | 566 (4,4%) |
| `berat_kg` | 520 (4,0%) |
| `tinggi_cm` | 512 (4,0%) |
| `akselerasi` | 385 (3,0%) |
| `kiper_posisi` | 282 (2,2%) |
| `kiper_refleks` | 139 (1,1%) |
| `level_liga` | 61 (0,5%) |

Temuan yang menentukan keputusan preprocessing:

1. **`level_liga` bernoise.** Nilainya 1.0–4.0 dengan simpangan ke bilangan bulat maksimal 0,08, jadi dibulatkan ke 1/2/3/4. Rata-rata target per level: 66,2; 66,0; 62,7; 60,0.
2. **`nilai_pasar`, `gaji`, `klausul_pelepasan` sangat miring** (skewness 8,6; 7,2; 9,0), sehingga di-`log1p`. Ada 66 baris `nilai_pasar=0` dan 61 baris `gaji=0`, jadi dibuat flag `_nol`. Missing dibuat flag `_na`.
3. **`tipe_badan`** berformat `<bentuk> (<kelompok tinggi>)`, misalnya `Kurus (170-185)`, plus kategori `Unik` (81 baris, rata-rata target 80,2 vs 65,7 keseluruhan, sinyal kuat). Kelompok tinggi sudah terwakili `tinggi_cm`, jadi hanya `bentuk_badan` yang dipakai (Kurus/Normal/Kekar/Unik/Tidak Diketahui).
4. **Kiper bisa dideteksi dari atribut.** Aturan `kiper_menyelam > 40` dan `tekel_berdiri < 30` cocok sempurna dengan 1.395 baris berlabel `Kiper` (0 salah di baris non-kiper), dan menemukan 63 kiper di antara baris `posisi_utama` kosong. Missing `kiper_*` tersebar acak (sekitar 2% di semua posisi), jadi bukan missing struktural dan cukup diimputasi median.
5. **Rating kiper dan non-kiper ditentukan atribut berbeda.** Korelasi `reaksi` dengan target 0,88, tertinggi. Model linear tunggal akan lebih baik dengan interaksi `atribut x is_kiper`.
6. Korelasi target tertinggi: `reaksi` 0,88; `ketenangan` 0,69; `potensi` 0,66; `gaji` 0,62; `lompatan` 0,59.

**Angka orientasi** (eksplorasi saya dengan scikit-learn, 5-fold, seed 42, preprocessing di-fit sebelum CV, jadi hanya perkiraan kasar, bukan target wajib):

| Konfigurasi | RMSE CV |
|---|---|
| Linear, tanpa log | sekitar 1,70 |
| + log1p + flag missing | sekitar 1,37 |
| + interaksi sebagian dengan is_kiper | sekitar 1,29 |
| Ridge(alpha=10) + interaksi penuh dengan is_kiper | sekitar 1,22 |
| + kuadrat usia, potensi, reaksi | sekitar 1,20 |

Alpha Ridge sekitar 10 pada n sekitar 10.300 setara `lam` sekitar 0,001 pada objektif kita. Gunakan sebagai pusat grid, bukan hasil akhir.

## 2. Pembagian file (mengikuti struktur repo)

| File | Isi | Pemilik |
|---|---|---|
| `src/models/linear_regression.py` | `LinearRegressionScratch` | Orang A |
| `src/preprocessing/cleaning.py` | fungsi cleaning (tipe, nilai, kategori, duplikat) | Orang B |
| `src/preprocessing/transformation.py` | log, flag, encoding, interaksi, standarisasi | Orang B |
| `src/preprocessing/feature_selection.py` | filter korelasi dan varians | Orang B |
| `src/preprocessing/dim_reduction.py` | PCA from scratch (NumPy, SVD) | Orang B |
| `src/preprocessing/regression_preprocessor.py` | `RegressionPreprocessor` (merangkai semua) | Orang B |
| `src/utils/regression_metrics.py` | `mae`, `rmse`, `r2` | Orang B |
| `src/run_experiments_regression.py` | CV, grid, perbandingan sklearn, submission | bersama |
| `src/notebooks/` | notebook (hanya memanggil kode `src`) | bersama |
| `output/regresi/` | tabel, plot, model `.npz`, file submission | bersama |
| `tests/` | `pytest` untuk verifikasi (Tahap E) | bersama |

Pembacaan CSV dilakukan di notebook atau runner, tidak di file algoritma.

## 3. Model: `LinearRegressionScratch`

Library: hanya NumPy dan standard library. scikit-learn tidak boleh diimpor di `src/models/` maupun `src/preprocessing/`.

Constructor:
`LinearRegressionScratch(solver='gd', penalty='none', lam=0.0, learning_rate=0.01, n_epochs=1000, batch_size=None, tol=1e-8, random_state=42)`

- `solver`: `'gd'` (full batch), `'minibatch'`, atau `'normal'`
- `penalty`: `'none'`, `'l2'`, atau `'l1'`
- `batch_size=None` berarti full batch
- Validasi: `solver`/`penalty` tidak dikenal, `lam < 0`, atau `learning_rate <= 0` melempar `ValueError`. `solver='normal'` dengan `penalty='l1'` juga `ValueError`.

Method: `fit(X, y)` mengembalikan `self`; `predict(X)` mengembalikan array 1D float64; `save(path)` menulis `.npz`; `load(path)` (classmethod) mengembalikan objek siap pakai. Tidak ada `predict_proba`.

Atribut setelah fit: `coef_` (bentuk d), `intercept_` (skalar), `loss_history_` (list J penuh per epoch, termasuk suku penalti), `n_iter_` (jumlah epoch yang dijalankan).

Input: `X` array 2D float64 tanpa NaN dan tanpa string; `y` array 1D float64 berisi rating asli (tidak distandarisasi). Model tidak menstandarisasi sendiri. Input yang salah bentuk atau mengandung NaN melempar `ValueError`.

Objektif (bias tidak dipenalti):
`J(w,b) = (1/2n) Σ (y − b − Xw)² + (lam_l2/2)·‖w‖² + lam_l1·‖w‖₁`
`lam` dipakai sebagai `lam_l2` bila `penalty='l2'` dan sebagai `lam_l1` bila `penalty='l1'`.

Inisialisasi: `w = 0`, `b = mean(y)`.

Algoritma:
- **gd / minibatch:** gradient descent pada bagian halus; shuffle tiap epoch dengan `np.random.default_rng(random_state)` untuk minibatch. Berhenti dini bila |J_epoch − J_epoch_sebelumnya| < `tol`.
- **L1:** proximal gradient. Setelah langkah gradient pada bagian halus, terapkan soft-thresholding pada `w` dengan ambang `learning_rate·lam`. Intercept tidak di-threshold.
- **normal, penalty none:** `np.linalg.lstsq` pada data yang dipusatkan (tahan kolinearitas one-hot).
- **normal, L2:** pada data terpusat `Xc, yc`, selesaikan `(XcᵀXc/n + lam·I) w = Xcᵀyc/n`, lalu `b = mean(y) − mean(X)·w`.
- **Learning rate:** hitung `L = λ_max(XᵀX/n)`; bila `learning_rate > 1/L`, keluarkan `warnings.warn` karena GD berpotensi divergen.

Pemetaan ke scikit-learn (X sama, sudah terstandarisasi):

| Scratch | scikit-learn |
|---|---|
| `penalty='none'` | `LinearRegression()` |
| `penalty='l2'`, `lam` | `Ridge(alpha = n·lam)` |
| `penalty='l1'`, `lam` | `Lasso(alpha = lam)` |

`n` adalah jumlah baris data latih yang dipakai fit saat itu.

## 4. Preprocessing: `RegressionPreprocessor`

`fit(df_train)` mengembalikan `self`. `transform(df)` mengembalikan array NumPy float64 tanpa NaN dan jumlah barisnya sama dengan `df`. `get_feature_names()` mengembalikan nama kolom hasil. Kolom `id` dan `target` tidak ikut menjadi fitur; target diambil di notebook. Semua statistik di-fit pada train saja (median, mean, std, kategori, batas IQR, parameter PCA). Kategori yang hanya muncul di test menjadi vektor nol. Tidak ada baris test yang dibuang. `save(path)` dan `load(path)` disediakan.

Parameter constructor (semuanya juga menjadi bahan ablasi di eksperimen):

| Parameter | Default | Arti |
|---|---|---|
| `use_log` | True | `log1p` pada `nilai_pasar`, `gaji`, `klausul_pelepasan` |
| `use_kiper_interaction` | True | tambah `kolom x is_kiper` untuk semua kolom numerik kontinu |
| `clip_outliers` | False | winsorize memakai batas IQR 1,5 dari train |
| `drop_corr_threshold` | None | buang salah satu dari pasangan fitur dengan abs(r) di atas ambang |
| `drop_low_variance` | True | buang kolom konstan di train |
| `pca_variance` | None | jumlah komponen PCA yang mempertahankan proporsi varians ini |

Urutan langkah di `transform`:
1. Cleaning: `level_liga` dibulatkan; `tipe_badan` dipecah menjadi `bentuk_badan`; teks dirapikan (strip, huruf).
2. Flag: `nilai_pasar_na`, `klausul_pelepasan_na`, `nilai_pasar_nol`, `gaji_nol`.
3. Log (jika `use_log`), lalu imputasi median (nilai median dihitung di train).
4. `is_kiper` dari aturan di bagian 1; `posisi_utama` kosong menjadi `Tidak Diketahui`.
5. One-hot: `posisi_utama`, `bentuk_badan`, `kaki_dominan` (satu kolom `kaki_kiri`).
6. Interaksi kiper (jika aktif).
7. Clip outlier (jika aktif).
8. Standarisasi z-score pada kolom numerik kontinu saja (tidak pada biner atau one-hot).
9. Feature selection lalu PCA (jika aktif).

Keputusan per kolom dicatat di docstring kelas dan dikutip di laporan.

## 5. Metrik: `regression_metrics.py`

`mae(y_true, y_pred)`, `rmse(y_true, y_pred)`, `r2(y_true, y_pred)`; masing-masing mengembalikan `float`. `r2 = 1 − SSE/SST`.

## 6. Evaluasi dan keluaran

- **Split:** 5-fold KFold, `shuffle=True`, `random_state=42`. Preprocessor di-fit ulang di setiap fold.
- **Pembanding:** `LinearRegression`, `Ridge`, `Lasso` dari scikit-learn pada X yang sama dengan model scratch.
- **Grid awal:** `lam` dalam {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}; `learning_rate` dalam {0.01, 0.03, 0.05} (dibatasi 1/L); `n_epochs` 3000 untuk `gd`; `batch_size` dalam {64, 256, 1024} untuk `minibatch`.
- **Ablasi preprocessing:** (a) tanpa log dan tanpa interaksi, (b) + log, (c) + interaksi kiper, (d) + `drop_corr_threshold`, (e) + PCA, (f) + `clip_outliers`.
- **Metrik utama** pemilihan model: RMSE (cek metrik evaluasi di halaman Kaggle regresi; ganti bila berbeda). Laporkan MAE, RMSE, R² (mean dan std antar-fold).
- **Plot:** predicted vs actual, residual plot, kurva `loss_history_`, jumlah koefisien nol pada L1 terhadap `lam`, koefisien terbesar (nama dari `get_feature_names()`).
- **Submission:** `output/regresi/submission_*.csv` dengan kolom `id,target`; prediksi di-clip ke [min, max] target train.
- **Reproducible:** seed 42 di semua proses acak; notebook dan runner menghasilkan file submission identik bila dijalankan ulang.

## 7. Referensi slide dan hal di luar slide

Rujukan utama (letakkan salindia di `docs/referensi/`):
- Materi08 (Intro to Data Science): data understanding, outlier IQR, missing value, duplikat, binning/diskretisasi, encoding, normalisasi, feature selection, dimensionality reduction, pembagian data, grid search.
- Materi11 (Linear and Logistic Regression): bentuk hipotesis `h(x) = θᵀx`, fungsi cost SSE, solusi analitik `∇J(θ) = 0`, gradient descent.
- Materi07 (Supervised Learning): induktif, overfitting, bias vs variance, generalisasi.
- Materi09: ide train/validation set dan grid search untuk hiperparameter.

**Di luar slide** (spesifikasi tugas memintanya, jadi tandai di kode dengan komentar `# [LUAR SLIDE]` dan cantumkan sumbernya di laporan):
- Standarisasi z-score (slide hanya membahas Min-Max).
- `log1p`.
- Suku regularisasi L1/L2 pada J, ridge closed-form, soft-thresholding / proximal gradient untuk L1.
- Algoritma PCA via SVD (slide hanya menyebut nama PCA).
- K-fold cross-validation (slide menyebut split latih/uji/validasi dan grid search).
- Rumus MAE, RMSE, R² (slide hanya menyebut nama MAE dan RMSE).
- Bound learning rate `1/L`.

## 8. Pertanyaan yang sebaiknya dikonfirmasi di Teams

- Apakah `pandas` boleh dipakai di `src/preprocessing/` (preprocessing bukan algoritma from scratch)?
- Apakah scikit-learn boleh dipakai hanya di tests dan runner untuk pembanding?
- Metrik evaluasi Kaggle regresi.
