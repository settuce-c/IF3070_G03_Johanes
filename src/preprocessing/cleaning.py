"""
Modul cleaning untuk preprocessing regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial ??? Tugas Besar 2 (Regresi)

Referensi utama: Materi08 ??? Introduction to Data Science
  Slide 48-49 : Pemeriksaan Kualitas Data & Noisy Data
  Slide 50    : Identifikasi Pencilan (aturan IQR)
  Slide 73    : A. Mengatasi Missing Values
  Slide 74    : B. Menghilangkan Duplikasi
  Slide 75    : C. Mengatasi Outliers
  Slide 76    : D. Memperbaiki Kesalahan Data

Keputusan desain yang dicatat di sini sesuai instruksi SPEC ??4:

1. MEDIAN untuk imputasi (bukan mean, bukan hapus baris)
   Materi08 Slide 73 menyebutkan median sebagai salah satu cara mengisi
   missing value. Median dipilih karena lebih tahan terhadap outlier
   dibanding mean, dan data ini memiliki distribusi skewed serta pencilan
   nyata. Menghapus baris test tidak diizinkan (Kaggle butuh 5.522 prediksi),
   sehingga opsi "hapus baris" hanya berlaku pada train bila benar-benar perlu.
   Nilai median di-fit HANYA dari train agar tidak terjadi kebocoran data test.

2. WINSORIZE (clip) bukan hapus baris untuk outlier
   Materi08 Slide 75: "Outliers biasanya dihapus dari data atau dilakukan
   imputasi seperti halnya data yang hilang." Karena tidak boleh ada baris
   test yang dibuang (SPEC ??4), strategi winsorize dipilih: nilai di luar
   batas IQR 1,5 di-clip ke batas tersebut. Batas dihitung dari TRAIN saja.

3. DUPLIKAT hanya dibuang di train
   Materi08 Slide 74: "baris yang duplikat perlu dihapus" untuk menghindari
   distorsi statistik dan overfitting. Data test TIDAK boleh dibuang barisnya
   (SPEC ??4; Kaggle butuh 5.522 prediksi), sehingga drop_duplicates_train
   hanya dipanggil pada df_train.

4. PEMBULATAN level_liga
   SPEC ??1 temuan 1: nilai level_liga adalah 1.0???4.0 dengan simpangan
   terhadap bilangan bulat maksimal 0.08 ??? noise entri data kecil.
   Materi08 Slide 49 (Attribute noise ??? kesalahan entri data): perbaikan
   dilakukan dengan membulatkan ke bilangan bulat terdekat.

5. RAPIKAN teks kategori
   Materi08 Slide 49 (Attribute noise ??? pengulangan whitespace): spasi
   ekstra dan inkonsistensi huruf besar/kecil diperbaiki dengan strip dan
   title-case. String kosong ('', '  ') dijadikan NaN agar tidak masuk
   sebagai kategori palsu.

Library yang diizinkan di src/preprocessing/: NumPy dan pandas (SPEC ??2).
scikit-learn tidak boleh diimpor di file ini.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konstanta nama kolom
# ---------------------------------------------------------------------------
COL_ID     = "id"
COL_TARGET = "target"
COL_LEVEL  = "level_liga"

# Kolom kategorikal yang teks-nya perlu dirapikan
COLS_KATEGORI = ["posisi_utama", "tipe_badan", "kaki_dominan"]

# Kolom numerik kontinu (Rasio/Interval besar) yang masuk perhitungan IQR.
# Kolom ordinal kecil (kaki_lemah 1-5, gerakan_skill 1-5,
# reputasi_internasional 1-5) TIDAK masuk daftar ini karena rentangnya
# sudah sempit dan winsorize IQR tidak bermakna di sana.
COLS_NUMERIK_KONTINU = [
    "potensi",
    "nilai_pasar",
    "gaji",
    "usia",
    "tinggi_cm",
    "berat_kg",
    "klausul_pelepasan",
    "umpan_silang",
    "penyelesaian",
    "akurasi_sundulan",
    "umpan_pendek",
    "tendangan_voli",
    "skill_dribel",
    "lengkung_bola",
    "akurasi_tendangan_bebas",
    "umpan_panjang",
    "kontrol_bola",
    "akselerasi",
    "kecepatan_sprint",
    "kelincahan",
    "reaksi",
    "keseimbangan",
    "kekuatan_tembakan",
    "lompatan",
    "stamina",
    "kekuatan",
    "tembakan_jarak_jauh",
    "agresivitas",
    "intersepsi",
    "posisi_mental",
    "visi",
    "penalti",
    "ketenangan",
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]

# Rentang wajar untuk validate_ranges
_RANGE_RULES: list[tuple[str, float, float]] = [
    ("usia",      15.0, 50.0),
    ("tinggi_cm", 140.0, 220.0),
    ("berat_kg",  40.0, 150.0),
    ("level_liga", 1.0,  4.0),
]

# Kolom yang tidak boleh bernilai negatif
_NONNEG_COLS = [
    "potensi", "nilai_pasar", "gaji", "klausul_pelepasan",
    "usia", "tinggi_cm", "berat_kg",
    "umpan_silang", "penyelesaian", "akurasi_sundulan",
    "umpan_pendek", "tendangan_voli", "skill_dribel",
    "lengkung_bola", "akurasi_tendangan_bebas", "umpan_panjang",
    "kontrol_bola", "akselerasi", "kecepatan_sprint", "kelincahan",
    "reaksi", "keseimbangan", "kekuatan_tembakan", "lompatan",
    "stamina", "kekuatan", "tembakan_jarak_jauh", "agresivitas",
    "intersepsi", "posisi_mental", "visi", "penalti", "ketenangan",
    "kesadaran_menjaga", "tekel_berdiri", "tekel_meluncur",
    "kiper_menyelam", "kiper_menangkap", "kiper_menendang",
    "kiper_posisi", "kiper_refleks",
]

# Kolom atribut keahlian yang seharusnya bernilai 0???100
_SKILL_COLS = [
    "umpan_silang", "penyelesaian", "akurasi_sundulan", "umpan_pendek",
    "tendangan_voli", "skill_dribel", "lengkung_bola",
    "akurasi_tendangan_bebas", "umpan_panjang", "kontrol_bola",
    "akselerasi", "kecepatan_sprint", "kelincahan", "reaksi",
    "keseimbangan", "kekuatan_tembakan", "lompatan", "stamina",
    "kekuatan", "tembakan_jarak_jauh", "agresivitas", "intersepsi",
    "posisi_mental", "visi", "penalti", "ketenangan",
    "kesadaran_menjaga", "tekel_berdiri", "tekel_meluncur",
    "kiper_menyelam", "kiper_menangkap", "kiper_menendang",
    "kiper_posisi", "kiper_refleks", "potensi",
]


# ===========================================================================
# 1. fit_cleaning_stats
# ===========================================================================

def fit_cleaning_stats(df_train: pd.DataFrame) -> dict:
    """
    Menghitung statistik cleaning dari data train:
    - Median tiap kolom numerik (untuk imputasi di tahap transformasi)
    - Batas IQR 1,5 (lower = Q1 - 1.5*IQR, upper = Q3 + 1.5*IQR)
      untuk kolom numerik kontinu
    - Min dan max target (bila kolom target ada)

    Referensi: Materi08
      Slide 50 ??? Identifikasi Pencilan:
        Low outlier < Q1 - 1.5*IQR
        High outlier > Q3 + 1.5*IQR
        IQR = Q3 - Q1
      Slide 73 ??? A. Mengatasi Missing Values: mengisi dengan median

    Semua statistik dihitung HANYA dari train agar tidak bocor ke data test.
    Fungsi ini TIDAK mengubah df_train.

    Parameters
    ----------
    df_train : DataFrame data latih (harus sudah memuat kolom target bila
               min/max target ingin dicatat)

    Returns
    -------
    dict dengan kunci:
      'median'    : {nama_kolom: nilai_median}  ??? semua kolom numerik non-id/target
      'iqr_bounds': {nama_kolom: (lower, upper)}  ??? kolom numerik kontinu
      'target_min': float atau None
      'target_max': float atau None
    """
    if not isinstance(df_train, pd.DataFrame):
        raise TypeError("df_train harus bertipe pandas DataFrame.")

    stats: dict = {
        "median"    : {},
        "iqr_bounds": {},
        "target_min": None,
        "target_max": None,
    }

    # --- Median semua kolom numerik (kecuali id dan target) ---
    # Referensi: Materi08 Slide 73 ??? mengisi dengan median
    num_cols = df_train.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if col in (COL_ID, COL_TARGET):
            continue
        s = df_train[col].dropna()
        stats["median"][col] = float(np.median(s.values)) if len(s) > 0 else np.nan

    # --- Batas IQR untuk kolom numerik kontinu ---
    # Referensi: Materi08 Slide 50
    # IQR = Q3 - Q1
    # lower_bound = Q1 - 1.5 * IQR
    # upper_bound = Q3 + 1.5 * IQR
    for col in COLS_NUMERIK_KONTINU:
        if col not in df_train.columns:
            continue
        s = df_train[col].dropna()
        if len(s) < 4:
            # Terlalu sedikit observasi untuk menghitung kuartil dengan andal
            continue
        q1  = float(np.percentile(s.values, 25))
        q3  = float(np.percentile(s.values, 75))
        iqr = q3 - q1
        stats["iqr_bounds"][col] = (
            q1 - 1.5 * iqr,    # lower_bound
            q3 + 1.5 * iqr,    # upper_bound
        )

    # --- Min dan max target ---
    if COL_TARGET in df_train.columns:
        t = df_train[COL_TARGET].dropna()
        if len(t) > 0:
            stats["target_min"] = float(t.min())
            stats["target_max"] = float(t.max())

    return stats


# ===========================================================================
# 2. clean_frame
# ===========================================================================

def clean_frame(df: pd.DataFrame, stats: dict | None = None) -> pd.DataFrame:
    """
    Membersihkan DataFrame tanpa mengubah objek input (salinan dibuat dulu):

    a. Rapikan teks kolom kategorikal (posisi_utama, tipe_badan, kaki_dominan):
       - strip whitespace di kiri dan kanan
       - normalisasi menjadi title-case (konsistensi huruf besar/kecil)
       - string kosong atau hanya whitespace ??? NaN
       Referensi: Materi08 Slide 49 ??? Noisy Data
         (pengulangan whitespace, inkonsistensi pengkodean).

    b. Bulatkan level_liga ke bilangan bulat terdekat; NaN tetap NaN.
       Referensi: Materi08 Slide 49 (attribute noise ??? kesalahan entri data);
       SPEC ??1 temuan 1 (noise < 0.08 dari bilangan bulat).

    c. Paksakan tipe numerik: kolom yang seharusnya numerik tetapi terbaca
       sebagai object di-coerce ke float64 (nilai tidak bisa diubah ??? NaN).
       Referensi: Materi08 Slide 76 ??? D. Memperbaiki Kesalahan Data.

    d. TIDAK mengisi missing value di sini.
       Imputasi (median) dilakukan di tahap transformasi karena median
       harus dihitung dari train saja dan baru diterapkan saat transform.

    Parameters
    ----------
    df    : DataFrame yang akan dibersihkan (tidak dimodifikasi)
    stats : dict hasil fit_cleaning_stats (opsional; disediakan untuk
            kompatibilitas pipeline; saat ini tidak dipakai di tahap ini)

    Returns
    -------
    DataFrame baru yang sudah bersih (salinan).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df harus bertipe pandas DataFrame.")

    out = df.copy()

    # a. Rapikan teks kategorikal
    # Referensi: Materi08 Slide 49 ??? Noisy Data
    for col in COLS_KATEGORI:
        if col not in out.columns:
            continue
        # pd.api.types.is_string_dtype menangani 'object', 'string', dan
        # StringDtype baru pandas 3.x sekaligus.
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            # Konversi ke object (str Python) dulu agar .str accessor konsisten
            # di semua versi pandas, lalu strip whitespace
            as_obj = out[col].astype(object)
            cleaned = as_obj.where(as_obj.isna(), as_obj.astype(str).str.strip())
            # String kosong atau hanya spasi ??? NaN
            cleaned = cleaned.replace("", np.nan)
            cleaned = cleaned.replace(r"^\s*$", np.nan, regex=True)
            # 'nan' literal yang muncul dari konversi NaN asli ??? NaN
            cleaned = cleaned.replace("nan", np.nan)
            # Title-case pada nilai yang bukan NaN
            mask = cleaned.notna()
            cleaned = cleaned.copy()
            cleaned.loc[mask] = cleaned.loc[mask].astype(str).str.title()
            out[col] = cleaned

    # b. Bulatkan level_liga
    # Referensi: Materi08 Slide 49; SPEC ??1 temuan 1
    if COL_LEVEL in out.columns:
        # to_numeric dulu agar aman (NaN tetap NaN)
        out[COL_LEVEL] = pd.to_numeric(out[COL_LEVEL], errors="coerce")
        # round(0) ??? float64 dengan nilai bulat; NaN tetap NaN
        out[COL_LEVEL] = out[COL_LEVEL].round(0)

    # c. Paksakan tipe numerik pada kolom yang seharusnya numerik
    # Referensi: Materi08 Slide 76 ??? D. Memperbaiki Kesalahan Data
    kandidat_numerik = [
        c for c in out.columns
        if c not in COLS_KATEGORI
        and c != COL_ID
        and out[c].dtype == object
    ]
    for col in kandidat_numerik:
        # errors='coerce': nilai non-numerik ??? NaN
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


# ===========================================================================
# 3. drop_duplicates_train
# ===========================================================================

def drop_duplicates_train(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    Membuang baris duplikat dari data train dengan mengabaikan kolom id.

    Referensi: Materi08 Slide 74 ??? B. Menghilangkan Duplikasi
      "Mengapa duplikasi data perlu dihilangkan:
       - Menghindari distorsi statistik (tidak akurat)
       - Mengurangi overfitting dalam model
       - Efisiensi pengolahan data
       - Menghindari bias dalam hasil analisis"

    Fungsi ini TIDAK boleh dipanggil pada data test karena:
      - Semua baris test harus menghasilkan prediksi (SPEC ??4).
      - Kaggle membutuhkan tepat 5.522 baris submission sesuai urutan id test.

    Kolom id diabaikan saat membandingkan duplikat karena id bersifat unik
    per baris sehingga dua baris dengan isi identik tetap terdeteksi sebagai
    duplikat meski id-nya berbeda (id adalah kunci teknis, bukan fitur).

    Parameters
    ----------
    df_train : DataFrame data latih

    Returns
    -------
    DataFrame tanpa baris duplikat (salinan baru; indeks di-reset).
    """
    if not isinstance(df_train, pd.DataFrame):
        raise TypeError("df_train harus bertipe pandas DataFrame.")

    # Kolom yang dipakai untuk mendeteksi duplikat (semua kecuali id)
    cols_check = [c for c in df_train.columns if c != COL_ID]

    n_sebelum = len(df_train)
    out = (
        df_train
        .drop_duplicates(subset=cols_check, keep="first")
        .reset_index(drop=True)
        .copy()
    )
    n_sesudah = len(out)

    if n_sebelum != n_sesudah:
        warnings.warn(
            f"drop_duplicates_train: {n_sebelum - n_sesudah} baris duplikat "
            f"dibuang dari train (tersisa {n_sesudah} baris).",
            UserWarning,
            stacklevel=2,
        )

    return out


# ===========================================================================
# 4. clip_by_iqr
# ===========================================================================

def clip_by_iqr(
    df: pd.DataFrame,
    bounds: dict,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Winsorize (clip) nilai kolom numerik menggunakan batas IQR dari train.

    Referensi: Materi08 Slide 75 ??? C. Mengatasi Outliers
      "Outliers biasanya dihapus dari data atau dilakukan imputasi seperti
       halnya data yang hilang."
    Karena data test tidak boleh dibuang barisnya (SPEC ??4), strategi yang
    dipilih adalah winsorize: nilai di luar batas di-clip ke nilai batas.

    # [LUAR SLIDE] Winsorize / clipping:
    #   Metode ini tidak disebutkan secara eksplisit di Materi08 (slide hanya
    #   menyebut "hapus" atau "imputasi" untuk outlier). Winsorize mengganti
    #   nilai di bawah lower_bound dengan lower_bound, dan nilai di atas
    #   upper_bound dengan upper_bound. Rumus: x' = max(lower, min(upper, x)).
    #   Mempertahankan semua observasi ??? tidak membuang baris.
    #   Referensi: SPEC_REGRESI.md ??4 parameter clip_outliers.

    Batas (bounds) HARUS berasal dari data train (dari fit_cleaning_stats)
    agar tidak terjadi kebocoran informasi test ke train.

    Parameters
    ----------
    df      : DataFrame yang akan di-clip (tidak dimodifikasi)
    bounds  : dict {nama_kolom: (lower_bound, upper_bound)}
              Biasanya stats['iqr_bounds'] dari fit_cleaning_stats.
    columns : Daftar kolom yang di-clip; None ??? semua kolom dalam bounds
              yang ada di df.

    Returns
    -------
    DataFrame baru dengan nilai ter-clip (salinan).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df harus bertipe pandas DataFrame.")
    if not isinstance(bounds, dict):
        raise TypeError("bounds harus bertipe dict.")

    out = df.copy()

    cols_to_clip = columns if columns is not None else list(bounds.keys())
    for col in cols_to_clip:
        if col not in out.columns:
            continue
        if col not in bounds:
            continue
        lower, upper = bounds[col]
        # clip() pandas: nilai < lower ??? lower; nilai > upper ??? upper; NaN tetap NaN
        out[col] = out[col].clip(lower=lower, upper=upper)

    return out


# ===========================================================================
# 5. validate_ranges
# ===========================================================================

def validate_ranges(df: pd.DataFrame) -> list[str]:
    """
    Memeriksa nilai-nilai tidak wajar pada DataFrame dan mengembalikan daftar
    peringatan teks. Fungsi ini TIDAK mengubah data.

    Pemeriksaan yang dilakukan:
    a. Nilai negatif pada kolom yang tak boleh negatif (atribut fisik, keahlian,
       nilai kontrak, dll.)
    b. Nilai di luar rentang wajar:
         usia      : 15???50 tahun (EDA train: 16???44; batas diberi toleransi)
         tinggi_cm : 140???220 cm  (EDA train: 156???210)
         berat_kg  : 40???150 kg   (EDA train: 47???105)
         level_liga: 1???4 (setelah pembulatan)
    c. Atribut keahlian > 100 (skala keahlian 0???100)

    Referensi: Materi08
      Slide 48 ??? Pemeriksaan Kualitas Data: "nilai yang tidak biasa"
      Slide 49 ??? Noisy Data: "Pelanggaran terhadap konstrain"
      Slide 76 ??? D. Memperbaiki Kesalahan Data

    Parameters
    ----------
    df : DataFrame yang akan diperiksa (tidak dimodifikasi)

    Returns
    -------
    list[str] ??? peringatan teks; list kosong berarti tidak ada nilai tak wajar.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df harus bertipe pandas DataFrame.")

    peringatan: list[str] = []

    # a. Nilai negatif
    for col in _NONNEG_COLS:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        n_neg = int((s < 0).sum())
        if n_neg > 0:
            peringatan.append(
                f"[PERINGATAN] '{col}': {n_neg} nilai negatif "
                f"(min = {float(s.min()):.4f})."
            )

    # b. Rentang wajar kolom tertentu
    for col, batas_bawah, batas_atas in _RANGE_RULES:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        n_bawah = int((s < batas_bawah).sum())
        n_atas  = int((s > batas_atas).sum())
        if n_bawah > 0:
            peringatan.append(
                f"[PERINGATAN] '{col}': {n_bawah} nilai < {batas_bawah} "
                f"(min = {float(s.min()):.2f})."
            )
        if n_atas > 0:
            peringatan.append(
                f"[PERINGATAN] '{col}': {n_atas} nilai > {batas_atas} "
                f"(max = {float(s.max()):.2f})."
            )

    # c. Atribut keahlian > 100
    for col in _SKILL_COLS:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        n_lebih = int((s > 100).sum())
        if n_lebih > 0:
            peringatan.append(
                f"[PERINGATAN] '{col}': {n_lebih} nilai > 100 "
                f"(max = {float(s.max()):.2f}). Atribut keahlian seharusnya 0-100."
            )

    return peringatan
