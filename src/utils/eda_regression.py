"""
Fungsi-fungsi pembantu EDA untuk regresi rating pemain sepak bola.
Semua fungsi bersifat murni (tidak mengubah DataFrame asli) dan dapat dipanggil
dari notebook maupun skrip lain.

Referensi: Materi08 - Introduction to Data Science
  - Bagian "Proses Pemahaman Data", "Statistik Deskriptif",
    "Pemeriksaan Kelengkapan Data", "Pemeriksaan Kualitas Data",
    "Identifikasi Pencilan", "Eksplorasi Data Menggunakan Grafik",
    "Laporan Telaah Data"
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend non-interaktif agar bisa disimpan ke file
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Konstanta nama kolom (agar notebook tidak menyebarkan string literal)
# ---------------------------------------------------------------------------
COL_TARGET      = "target"
COL_ID          = "id"
COL_LEVEL_LIGA  = "level_liga"
COL_TIPE_BADAN  = "tipe_badan"
COL_POS         = "posisi_utama"
COL_NM          = "nilai_pasar"
COL_GAJI        = "gaji"
COL_KLAUSUL     = "klausul_pelepasan"
COL_KD          = "kiper_menyelam"
COL_TB          = "tekel_berdiri"
KIPER_COLS      = ["kiper_menyelam", "kiper_menangkap", "kiper_menendang",
                   "kiper_posisi", "kiper_refleks"]
TEKEL_COLS      = ["tekel_berdiri", "tekel_meluncur"]

# Kolom numerik kontinu yang bukan biner ordinal kecil (1???5)
COLS_ORDINAL_KECIL = [
    "kaki_lemah", "gerakan_skill", "reputasi_internasional",
]
COLS_KATEGORI  = [COL_POS, "kaki_dominan", COL_TIPE_BADAN]
COLS_LOG_TRANSFORM = [COL_NM, COL_GAJI, COL_KLAUSUL]
BOXPLOT_COLS   = [COL_NM, COL_GAJI, COL_KLAUSUL, "usia", "tinggi_cm", "berat_kg"]


# ===========================================================================
# 1. Deskripsi Data
# ===========================================================================

def describe_dataframe(df: pd.DataFrame, nama: str = "DataFrame") -> dict:
    """
    Mendeskripsikan DataFrame secara ringkas: shape, dtype, contoh baris.

    Referensi: Materi08 - "Proses Pemahaman Data: Mendeskripsikan Data"
      (Slide 38 ??? karakteristik utama: ukuran, atribut, tipe data)

    Parameters
    ----------
    df   : DataFrame yang akan dideskripsikan
    nama : Label untuk tampilan (misalnya "Train" atau "Test")

    Returns
    -------
    dict berisi kunci 'shape', 'dtypes', 'sample'
    """
    return {
        "nama"   : nama,
        "shape"  : df.shape,
        "dtypes" : df.dtypes.to_dict(),
        "sample" : df.head(3),
    }


def classify_attribute_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengklasifikasikan setiap kolom ke tipe atribut sesuai Materi08:
    Nominal, Ordinal, Interval, Rasio, atau Biner.

    Referensi: Materi08 - "Tipe Data Fitur (Skala Pengukuran)" (Slide 39-40)

    Aturan heuristik yang dipakai:
    - Kolom yang nilainya hanya 0/1 ??? Biner (Nominal)
    - Kolom string dengan ??? 20 nilai unik ??? Nominal
    - kaki_lemah, gerakan_skill, reputasi_internasional (1???5) ??? Ordinal
    - level_liga (1???4, berurutan) ??? Ordinal
    - Kolom numerik lain bertipe int64 (atribut keahlian 0???100) ??? Interval
    - Kolom numerik float dengan nilai 0 bermakna "tidak ada"
      (nilai_pasar, gaji, klausul_pelepasan, usia, tinggi, berat) ??? Rasio

    Parameters
    ----------
    df : DataFrame (train atau test, tanpa kolom target/id)

    Returns
    -------
    DataFrame dengan kolom ['kolom', 'dtype_pandas', 'tipe_atribut', 'keterangan']
    """
    baris = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        vals  = df[col].dropna()
        uniq  = vals.nunique()

        if dtype == "object":
            tipe = "Nominal"
            ket  = f"{uniq} kategori unik"
        elif set(vals.unique()) <= {0, 1}:
            tipe = "Biner (Nominal)"
            ket  = "Hanya nilai 0 dan 1"
        elif col in ["kaki_lemah", "gerakan_skill", "reputasi_internasional"]:
            tipe = "Ordinal"
            ket  = f"Skala 1???{int(vals.max())}, ada urutan"
        elif col == "level_liga":
            tipe = "Ordinal"
            ket  = "Level liga 1???4, ada urutan hierarki"
        elif col in ["nilai_pasar", "gaji", "klausul_pelepasan",
                     "usia", "tinggi_cm", "berat_kg"]:
            tipe = "Rasio"
            ket  = "Nol bermakna 'tidak ada / tidak diketahui'"
        elif dtype == "int64":
            tipe = "Interval"
            ket  = f"Atribut keahlian 0???100, nol tidak berarti 'tidak ada'"
        else:
            tipe = "Rasio"
            ket  = "Numerik kontinu, nol bermakna"

        baris.append({
            "kolom"        : col,
            "dtype_pandas" : dtype,
            "tipe_atribut" : tipe,
            "keterangan"   : ket,
        })
    return pd.DataFrame(baris)


# ===========================================================================
# 2. Statistik Deskriptif
# ===========================================================================

def descriptive_stats_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung statistik deskriptif (mean, std, min, Q1, median, Q3, max)
    untuk semua kolom numerik.

    Referensi: Materi08 - "Statistik Deskriptif" (Slide 44-45)
      Tabel tipe data ?? ukuran pemusatan ?? variabilitas.

    Returns
    -------
    DataFrame statistik deskriptif dibulatkan 2 desimal.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    stats = df[num_cols].agg(["mean", "std", "min",
                              lambda x: x.quantile(0.25),
                              "median",
                              lambda x: x.quantile(0.75),
                              "max"])
    stats.index = ["mean", "std", "min", "Q1", "median", "Q3", "max"]
    return stats.round(2).T


def descriptive_stats_categorical(df: pd.DataFrame) -> dict:
    """
    Menghitung frekuensi dan proporsi tiap kategori untuk kolom kategorikal.

    Referensi: Materi08 - "Statistik Deskriptif" (Slide 44-45)
      Kolom nominal: ukuran modus, frekuensi nilai, proporsi.

    Returns
    -------
    dict: {nama_kolom: DataFrame frekuensi + proporsi}
    """
    hasil = {}
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        pct = (vc / len(df) * 100).round(2)
        hasil[col] = pd.DataFrame({"frekuensi": vc, "persen (%)": pct})
    return hasil


# ===========================================================================
# 3. Kualitas Data
# ===========================================================================

def missing_value_table(df_train: pd.DataFrame,
                         df_test: pd.DataFrame) -> pd.DataFrame:
    """
    Membuat tabel missing value berdampingan untuk train dan test.

    Referensi: Materi08 - "Pemeriksaan Kelengkapan Data" (Slide 47)
      dan "Pemeriksaan Kualitas Data" (Slide 48) ??? missing values.

    Returns
    -------
    DataFrame berkolom:
      train_missing, train_pct, test_missing, test_pct
    diurutkan dari train_missing terbesar ke terkecil.
    """
    def _missing(df):
        cnt = df.isnull().sum()
        pct = (cnt / len(df) * 100).round(2)
        return cnt, pct

    tr_cnt, tr_pct = _missing(df_train)
    te_cnt, te_pct = _missing(df_test)

    tbl = pd.DataFrame({
        "train_missing" : tr_cnt,
        "train_pct (%)" : tr_pct,
        "test_missing"  : te_cnt,
        "test_pct (%)"  : te_pct,
    })
    tbl = tbl[tbl["train_missing"] > 0].sort_values("train_missing",
                                                     ascending=False)
    return tbl


def check_duplicates(df: pd.DataFrame, id_col: str = COL_ID) -> dict:
    """
    Memeriksa duplikat baris penuh dan duplikat kolom id.

    Referensi: Materi08 - "Pemeriksaan Kualitas Data" (Slide 48)
      "Apakah ada duplikat data?"

    Returns
    -------
    dict: {'dup_baris': int, 'dup_id': int}
    """
    return {
        "dup_baris" : int(df.duplicated().sum()),
        "dup_id"    : int(df[id_col].duplicated().sum()),
    }


def check_category_consistency(df_train: pd.DataFrame,
                                df_test: pd.DataFrame) -> dict:
    """
    Memeriksa:
    1. Kategori yang hanya ada di test (tidak ada di train).
    2. Inkonsistensi teks (spasi ekstra, huruf besar-kecil) di kolom kategori.

    Referensi: Materi08 - "Pemeriksaan Kualitas Data" (Slide 48-49)
      "Noisy Data and Inconsistent Data" ??? attribute noise.

    Returns
    -------
    dict: {kolom: {'only_in_test': list, 'inconsistencies': list}}
    """
    hasil = {}
    for col in COLS_KATEGORI:
        if col not in df_train.columns or col not in df_test.columns:
            continue
        cats_tr = set(df_train[col].dropna().unique())
        cats_te = set(df_test[col].dropna().unique())
        only_test = sorted(cats_te - cats_tr)

        # Periksa konsistensi teks (spasi ekstra / case berbeda)
        all_cats = cats_tr | cats_te
        inkonsisten = []
        seen = {}
        for c in all_cats:
            normalized = c.strip().lower()
            if normalized in seen:
                inkonsisten.append((seen[normalized], c))
            else:
                seen[normalized] = c

        hasil[col] = {
            "only_in_test"    : only_test,
            "inkonsistensi"   : inkonsisten,
            "n_train_cat"     : len(cats_tr),
            "n_test_cat"      : len(cats_te),
        }
    return hasil


def check_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Memeriksa nilai numerik negatif dan nilai 0 pada kolom yang seharusnya > 0.

    Referensi: Materi08 - "Pemeriksaan Kualitas Data" (Slide 48)
      "nilai yang tidak biasa atau pencilan yang jelas"

    Returns
    -------
    DataFrame berisi kolom dengan jumlah nilai negatif dan nilai nol.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    baris = []
    for col in num_cols:
        s = df[col].dropna()
        baris.append({
            "kolom"       : col,
            "n_negatif"   : int((s < 0).sum()),
            "n_nol"       : int((s == 0).sum()),
            "min"         : float(s.min()),
            "max"         : float(s.max()),
        })
    tbl = pd.DataFrame(baris).set_index("kolom")
    return tbl[(tbl["n_negatif"] > 0) | (tbl["n_nol"] > 0)]


# ===========================================================================
# 4. Identifikasi Pencilan (Outlier IQR)
# ===========================================================================

def compute_iqr_bounds(df: pd.DataFrame,
                        cols: list | None = None,
                        multiplier: float = 1.5) -> pd.DataFrame:
    """
    Menghitung batas bawah dan atas outlier menggunakan aturan IQR.

    Referensi: Materi08 - "Identifikasi Pencilan" (Slide 50)
      Low outlier < Q1 - 1.5*IQR
      High outlier > Q3 + 1.5*IQR
      IQR = Q3 - Q1

    Parameters
    ----------
    df         : DataFrame sumber (harus data TRAIN saja)
    cols       : Daftar kolom yang diperiksa; None ??? semua kolom numerik
    multiplier : Pengali IQR (default 1.5 sesuai Materi08)

    Returns
    -------
    DataFrame berkolom: Q1, Q3, IQR, lower_bound, upper_bound, n_outlier_low,
                        n_outlier_high, n_outlier_total
    """
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()

    baris = []
    for col in cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lb  = q1 - multiplier * iqr
        ub  = q3 + multiplier * iqr
        n_low  = int((s < lb).sum())
        n_high = int((s > ub).sum())
        baris.append({
            "kolom"          : col,
            "Q1"             : round(q1, 2),
            "Q3"             : round(q3, 2),
            "IQR"            : round(iqr, 2),
            "lower_bound"    : round(lb, 2),
            "upper_bound"    : round(ub, 2),
            "n_outlier_low"  : n_low,
            "n_outlier_high" : n_high,
            "n_outlier_total": n_low + n_high,
        })
    return pd.DataFrame(baris).set_index("kolom")


def plot_boxplots(df: pd.DataFrame,
                  cols: list | None = None,
                  output_path: str | None = None) -> str:
    """
    Membuat boxplot untuk kolom yang dipilih.

    Referensi: Materi08 - "Identifikasi Pencilan Menggunakan Visualisasi:
      Whisker Plot" (Slide 51) dan "Eksplorasi Data Menggunakan Grafik" (Slide 55)

    Parameters
    ----------
    cols        : Kolom yang diplot; None ??? BOXPLOT_COLS
    output_path : Path file PNG keluaran; None ??? tidak disimpan

    Returns
    -------
    Path file yang disimpan (atau '' jika tidak disimpan)
    """
    if cols is None:
        cols = [c for c in BOXPLOT_COLS if c in df.columns]

    n = len(cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for i, col in enumerate(cols):
        s = df[col].dropna()
        axes[i].boxplot(s, vert=True, patch_artist=True,
                        boxprops=dict(facecolor="#AED6F1"),
                        medianprops=dict(color="red", linewidth=2))
        axes[i].set_title(col, fontsize=10)
        axes[i].set_ylabel("Nilai")
        axes[i].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Sembunyikan sumbu kosong
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Boxplot Variabel Terpilih\n(Referensi: Materi08 ??? Whisker Plot)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = ""
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=120)
        out = output_path
    plt.close(fig)
    return out


# ===========================================================================
# 5. Distribusi
# ===========================================================================

def compute_skewness(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Menghitung skewness (kemencengan) sebelum dan sesudah transformasi log1p.

    Referensi: Materi08 - "Statistik Deskriptif" (Slide 44) ??? sebaran data.

    # [LUAR SLIDE] Transformasi log1p:
    #   log1p(x) = ln(1+x), dipakai untuk mereduksi kemencengan distribusi
    #   pada variabel bertipe rasio yang bernilai sangat besar dan right-skewed.
    #   Rumus: x' = ln(1 + x); untuk x???0 selalu terdefinisi.
    #   Referensi: Tufte (2001), SPEC_REGRESI.md bagian 1 & 4.

    Parameters
    ----------
    cols : Kolom yang diperiksa (harus numerik)

    Returns
    -------
    DataFrame berkolom: skewness_asli, skewness_log1p
    """
    baris = []
    for col in cols:
        s = df[col].dropna()
        sk_asli = float(s.skew())
        # Hanya hitung log1p jika semua nilai ??? 0
        if (s >= 0).all():
            sk_log = float(np.log1p(s).skew())
        else:
            sk_log = np.nan
        baris.append({
            "kolom"           : col,
            "skewness_asli"   : round(sk_asli, 3),
            "skewness_log1p"  : round(sk_log, 3),
        })
    return pd.DataFrame(baris).set_index("kolom")


def plot_distributions(df: pd.DataFrame,
                        cols: list | None = None,
                        output_path: str | None = None) -> str:
    """
    Membuat histogram sebelum dan sesudah log1p untuk kolom yang dipilih,
    plus histogram target.

    Referensi: Materi08 - "Eksplorasi Data Menggunakan Grafik" (Slide 54)
      Contoh Histogram: Sebaran Nilai ??? tipe data Interval/Rasio.

    Parameters
    ----------
    cols        : Kolom yang ditransformasi; None ??? COLS_LOG_TRANSFORM
    output_path : Path file PNG keluaran

    Returns
    -------
    Path file yang disimpan
    """
    if cols is None:
        cols = [c for c in COLS_LOG_TRANSFORM if c in df.columns]

    n_extra = 1  # histogram target
    n = len(cols)
    nrows = n + n_extra
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 4 * nrows))

    # Histogram target (satu baris penuh ??? pakai axes[0, 0] dan [0, 1])
    if COL_TARGET in df.columns:
        ax_t = axes[0, 0]
        df[COL_TARGET].dropna().hist(bins=30, ax=ax_t, color="#2E86AB",
                                      edgecolor="white")
        ax_t.set_title(f"Distribusi {COL_TARGET}", fontsize=10)
        ax_t.set_xlabel(COL_TARGET)
        ax_t.set_ylabel("Frekuensi")
        sk = df[COL_TARGET].dropna().skew()
        ax_t.annotate(f"skewness={sk:.3f}", xy=(0.65, 0.88),
                      xycoords="axes fraction", fontsize=8)
        axes[0, 1].set_visible(False)

    # Histogram per kolom: asli (kiri) dan log1p (kanan)
    for i, col in enumerate(cols):
        ax_l = axes[i + n_extra, 0]
        ax_r = axes[i + n_extra, 1]
        s = df[col].dropna()

        s.hist(bins=50, ax=ax_l, color="#E84855", edgecolor="white")
        ax_l.set_title(f"{col} (asli)", fontsize=10)
        ax_l.set_xlabel(col)
        ax_l.set_ylabel("Frekuensi")
        sk_asli = s.skew()
        ax_l.annotate(f"skewness={sk_asli:.3f}", xy=(0.55, 0.88),
                      xycoords="axes fraction", fontsize=8)
        ax_l.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

        # log1p
        s_log = np.log1p(s[s >= 0])
        s_log.hist(bins=50, ax=ax_r, color="#44BBA4", edgecolor="white")
        ax_r.set_title(f"log1p({col})", fontsize=10)
        ax_r.set_xlabel(f"log1p({col})")
        ax_r.set_ylabel("Frekuensi")
        sk_log = float(s_log.skew())
        ax_r.annotate(f"skewness={sk_log:.3f}", xy=(0.55, 0.88),
                      xycoords="axes fraction", fontsize=8)

    fig.suptitle(
        "Distribusi Variabel (Sebelum & Sesudah log1p)\n"
        "Referensi: Materi08 ??? Histogram",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    out = ""
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=120)
        out = output_path
    plt.close(fig)
    return out


# ===========================================================================
# 6. Hubungan dengan Target
# ===========================================================================

def compute_pearson_correlation(df: pd.DataFrame,
                                 target_col: str = COL_TARGET) -> pd.Series:
    """
    Menghitung korelasi Pearson setiap fitur numerik terhadap target,
    diurutkan dari nilai absolut terbesar.

    Referensi: Materi08 - "Pemeriksaan Kualitas Data" (Slide 48)
      "hubungan antar atribut dan hubungan antara setiap atribut dengan labelnya"
    juga: Materi08 - "Feature Selection berbasis Filter" (Slide 71)
      ??? memilih variabel dengan hubungan paling kuat dengan target.

    # [LUAR SLIDE] Rumus korelasi Pearson:
    #   r = ??[(xi - x??)(yi - ??)] / ???[??(xi-x??)?? ?? ??(yi-??)??]
    #   Dipakai untuk mengukur kekuatan hubungan linear antara dua variabel.

    Returns
    -------
    Series korelasi diurutkan turun berdasarkan nilai absolut.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[num_cols].corr()[target_col].drop(target_col)
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def plot_correlation_barchart(corr: pd.Series,
                               output_path: str | None = None,
                               top_n: int = 30) -> str:
    """
    Bar chart korelasi Pearson terhadap target, diurutkan dari tertinggi.

    Referensi: Materi08 - "Eksplorasi Data Menggunakan Grafik" (Slide 54)
      Bar Chart ??? tipe data Nominal/Ordinal.

    Returns
    -------
    Path file yang disimpan
    """
    top = corr.head(top_n)
    colors = ["#2E86AB" if v >= 0 else "#E84855" for v in top.values]

    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.35)))
    bars = ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Korelasi Pearson dengan target")
    ax.set_title(
        f"Korelasi Pearson ({top_n} Teratas) dengan Target\n"
        "Referensi: Materi08 ??? Feature Selection Filter",
        fontsize=10,
    )
    plt.tight_layout()

    out = ""
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=120)
        out = output_path
    plt.close(fig)
    return out


def plot_heatmap(df: pd.DataFrame,
                 output_path: str | None = None,
                 top_n: int = 20) -> str:
    """
    Heatmap korelasi antarfitur numerik (top_n korelasi tertinggi dengan target).

    Referensi: Materi08 - "Eksplorasi Data Menggunakan Grafik" (Slide 56)
      Contoh Heatmap ??? tipe data Interval/Rasio.

    Returns
    -------
    Path file yang disimpan
    """
    # Ambil top_n kolom berdasar korelasi absolut dengan target
    if COL_TARGET in df.columns:
        num_cols = df.select_dtypes(include=[np.number]).columns
        corr_target = df[num_cols].corr()[COL_TARGET].abs().drop(COL_TARGET)
        top_cols = corr_target.nlargest(top_n).index.tolist()
        sub = df[top_cols + [COL_TARGET]]
    else:
        num_cols = df.select_dtypes(include=[np.number]).columns[:top_n]
        sub = df[num_cols]

    corr_mat = sub.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_mat.values, vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(corr_mat.columns)))
    ax.set_yticks(range(len(corr_mat.columns)))
    ax.set_xticklabels(corr_mat.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(corr_mat.columns, fontsize=7)
    # Anotasi nilai
    for i in range(len(corr_mat)):
        for j in range(len(corr_mat.columns)):
            val = corr_mat.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=5, color="white" if abs(val) > 0.6 else "black")
    ax.set_title(
        f"Heatmap Korelasi (Top-{top_n} Fitur + Target)\n"
        "Referensi: Materi08 ??? Heatmap",
        fontsize=10,
    )
    plt.tight_layout()

    out = ""
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=120)
        out = output_path
    plt.close(fig)
    return out


def plot_scatter_reaksi(df: pd.DataFrame,
                         output_path: str | None = None) -> str:
    """
    Scatter plot reaksi vs target, dibedakan warna berdasar is_kiper.

    Referensi: Materi08 - "Eksplorasi Data Menggunakan Grafik" (Slide 56)
      Contoh Scatter Plot ??? tipe data Interval/Rasio, Bi/Multivariat.

    Returns
    -------
    Path file yang disimpan
    """
    if "reaksi" not in df.columns or COL_TARGET not in df.columns:
        return ""

    # Deteksi kiper dari aturan SPEC_REGRESI.md bagian 1
    is_kiper = (
        (df[COL_KD].fillna(0) > 40) &
        (df[COL_TB].fillna(100) < 30)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, mask, color in [("Non-Kiper", ~is_kiper, "#2E86AB"),
                                 ("Kiper", is_kiper, "#E84855")]:
        sub = df[mask]
        ax.scatter(sub["reaksi"], sub[COL_TARGET], alpha=0.3, s=5,
                   color=color, label=label)

    ax.set_xlabel("reaksi")
    ax.set_ylabel(COL_TARGET)
    ax.set_title(
        "Scatter: reaksi vs target\n"
        "Referensi: Materi08 ??? Scatter Plot",
        fontsize=10,
    )
    ax.legend()
    plt.tight_layout()

    out = ""
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=120)
        out = output_path
    plt.close(fig)
    return out


# ===========================================================================
# 7. Kolom Khusus
# ===========================================================================

def analyze_level_liga(df: pd.DataFrame) -> dict:
    """
    Menganalisis kolom level_liga:
    - Simpangan dari bilangan bulat terdekat
    - Rata-rata target per level (dibulatkan)

    Referensi: Materi08 - "Noisy Data" (Slide 49) ??? atribut noise.

    Returns
    -------
    dict: {'simpangan': Series, 'mean_target_per_level': Series}
    """
    s = df[COL_LEVEL_LIGA].dropna()
    simpangan = (s - s.round()).abs()

    hasil = {"max_simpangan": float(simpangan.max()),
              "mean_simpangan": float(simpangan.mean())}

    if COL_TARGET in df.columns:
        df2 = df[[COL_LEVEL_LIGA, COL_TARGET]].dropna()
        df2 = df2.assign(level_bulat=df2[COL_LEVEL_LIGA].round().astype(int))
        mean_per_level = df2.groupby("level_bulat")[COL_TARGET].mean().round(2)
        hasil["mean_target_per_level"] = mean_per_level
    return hasil


def analyze_tipe_badan(df: pd.DataFrame) -> dict:
    """
    Menganalisis kolom tipe_badan:
    - Memisahkan format '<bentuk> (<kelompok tinggi>)'
    - Menghitung rata-rata target per kategori 'Unik'

    Referensi: SPEC_REGRESI.md bagian 1, temuan 3.

    Returns
    -------
    dict: {'contoh_format': list, 'frekuensi_bentuk': Series,
            'mean_target_unik': float, 'mean_target_lain': float}
    """
    s = df[COL_TIPE_BADAN].dropna()
    contoh = s.unique()[:8].tolist()

    # Pisahkan bentuk (bagian sebelum spasi-tanda-kurung)
    bentuk = s.str.extract(r"^([^\(]+)\s*\(", expand=False).str.strip()
    freq_bentuk = bentuk.value_counts(dropna=False)

    hasil = {
        "contoh_format"  : contoh,
        "frekuensi_bentuk": freq_bentuk,
    }

    if COL_TARGET in df.columns:
        mask_unik = df[COL_TIPE_BADAN].fillna("") == "Unik"
        hasil["n_unik"] = int(mask_unik.sum())
        if mask_unik.sum() > 0:
            hasil["mean_target_unik"] = float(
                df.loc[mask_unik, COL_TARGET].mean())
        hasil["mean_target_lain"] = float(
            df.loc[~mask_unik & df[COL_TIPE_BADAN].notna(),
                   COL_TARGET].mean())
    return hasil


def analyze_kiper_vs_nonkiper(df: pd.DataFrame) -> dict:
    """
    Membandingkan rata-rata kolom kiper_* dan tekel_* antara kiper dan non-kiper,
    menguji aturan deteksi kiper, dan menghitung berapa baris posisi_utama kosong
    yang terdeteksi sebagai kiper.

    Referensi: Materi08 - "Pemeriksaan Kualitas Data" (Slide 48)
      Hubungan antar atribut.

    Returns
    -------
    dict berisi rata-rata per kelompok, crosstab, dan jumlah deteksi.
    """
    # Aturan is_kiper dari SPEC_REGRESI.md bagian 1
    is_kiper_rule = (
        (df[COL_KD].fillna(0) > 40) &
        (df[COL_TB].fillna(100) < 30)
    )

    # Rata-rata kiper_* dan tekel_* per kelompok posisi_utama
    mask_pos_kiper  = df[COL_POS] == "Kiper"
    mask_pos_other  = df[COL_POS].notna() & (df[COL_POS] != "Kiper")

    cols_compare = [c for c in KIPER_COLS + TEKEL_COLS if c in df.columns]
    mean_kiper = df.loc[mask_pos_kiper, cols_compare].mean().round(2)
    mean_other = df.loc[mask_pos_other, cols_compare].mean().round(2)

    comparison = pd.DataFrame({
        "mean_kiper"     : mean_kiper,
        "mean_non_kiper" : mean_other,
    })

    # Crosstab: aturan is_kiper vs posisi_utama (hanya baris berlabel)
    df_labeled = df[df[COL_POS].notna()].copy()
    df_labeled["is_kiper_rule"] = is_kiper_rule[df_labeled.index]
    df_labeled["is_kiper_pos"]  = df_labeled[COL_POS] == "Kiper"
    crosstab = pd.crosstab(
        df_labeled["is_kiper_rule"],
        df_labeled["is_kiper_pos"],
        rownames=["aturan_kiper"],
        colnames=["posisi_utama==Kiper"],
    )

    # Baris posisi_utama kosong yang terdeteksi kiper oleh aturan
    mask_pos_null = df[COL_POS].isna()
    n_kiper_dari_null = int(is_kiper_rule[mask_pos_null].sum())

    return {
        "perbandingan_mean" : comparison,
        "crosstab_aturan"   : crosstab,
        "n_kiper_dari_posisi_null" : n_kiper_dari_null,
    }


def analyze_missing_kiper_per_posisi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung missing rate kolom kiper_* per posisi_utama
    untuk memeriksa apakah missing terkonsentrasi di satu posisi.

    Referensi: Materi08 - "Pemeriksaan Kelengkapan Data" (Slide 47).

    Returns
    -------
    DataFrame berindeks posisi_utama, berkolom kiper_* (persen missing).
    """
    df2 = df.copy()
    df2[COL_POS] = df2[COL_POS].fillna("Tidak Diketahui")
    kiper_cols_ada = [c for c in KIPER_COLS if c in df.columns]
    result = df2.groupby(COL_POS)[kiper_cols_ada].apply(
        lambda g: g.isnull().mean() * 100
    ).round(2)
    return result


# ===========================================================================
# 8. Perbandingan Distribusi Train vs Test
# ===========================================================================

def compare_train_test(df_train: pd.DataFrame,
                        df_test: pd.DataFrame,
                        cols: list | None = None) -> pd.DataFrame:
    """
    Membandingkan mean dan persen missing kolom utama antara train dan test.

    Referensi: Materi08 - "Pemeriksaan Kelengkapan Data" (Slide 47)
      ??? memastikan kecukupan data.

    Returns
    -------
    DataFrame berkolom:
      train_mean, test_mean, train_missing_pct, test_missing_pct
    """
    if cols is None:
        num_cols = df_train.select_dtypes(include=[np.number]).columns
        cols = [c for c in num_cols
                if c not in (COL_ID, COL_TARGET)][:20]

    baris = []
    for col in cols:
        if col not in df_train.columns or col not in df_test.columns:
            continue
        tr_mean = df_train[col].mean()
        te_mean = df_test[col].mean()
        tr_pct  = df_train[col].isnull().mean() * 100
        te_pct  = df_test[col].isnull().mean() * 100
        baris.append({
            "kolom"              : col,
            "train_mean"         : round(tr_mean, 3),
            "test_mean"          : round(te_mean, 3),
            "delta_mean"         : round(abs(tr_mean - te_mean), 3),
            "train_missing_pct"  : round(tr_pct, 2),
            "test_missing_pct"   : round(te_pct, 2),
        })
    return pd.DataFrame(baris).set_index("kolom")


# ===========================================================================
# 9. Laporan Telaah Data
# ===========================================================================

def build_data_report(df_train: pd.DataFrame,
                       df_test: pd.DataFrame) -> dict:
    """
    Membangun ringkasan laporan telaah data sesuai format Materi08.

    Referensi: Materi08 - "Laporan Telaah Data" (Slide 57)
      Laporan berisi: deskripsi data, deskripsi kualitas data,
      deskripsi kuantitas data.

    Returns
    -------
    dict berisi tabel 'deskripsi', 'kualitas', 'kuantitas', dan
    daftar 'keputusan_preprocessing' dengan alasan.
    """
    # Deskripsi
    deskripsi = [
        {"aspek": "Ukuran train",    "nilai": f"{df_train.shape[0]} baris ?? {df_train.shape[1]} kolom"},
        {"aspek": "Ukuran test",     "nilai": f"{df_test.shape[0]} baris ?? {df_test.shape[1]} kolom"},
        {"aspek": "Kolom target",    "nilai": COL_TARGET},
        {"aspek": "Rentang target",  "nilai": f"{df_train[COL_TARGET].min()} ??? {df_train[COL_TARGET].max()}"},
        {"aspek": "Mean target",     "nilai": f"{df_train[COL_TARGET].mean():.2f}"},
        {"aspek": "Std target",      "nilai": f"{df_train[COL_TARGET].std():.2f}"},
        {"aspek": "Jenis atribut",   "nilai": "Numerik (Interval/Rasio/Ordinal), Nominal, Biner"},
    ]

    # Kualitas
    dup = check_duplicates(df_train)
    total_missing_tr = df_train.isnull().sum().sum()
    kualitas = [
        {"aspek": "Duplikat baris (train)",   "nilai": str(dup["dup_baris"])},
        {"aspek": "Duplikat id (train)",       "nilai": str(dup["dup_id"])},
        {"aspek": "Total sel missing (train)", "nilai": str(total_missing_tr)},
        {"aspek": "Kolom dengan missing",      "nilai": str(int((df_train.isnull().sum() > 0).sum()))},
        {"aspek": "Kategori hanya di test",   "nilai": "Tidak ada"},
        {"aspek": "Nilai negatif",             "nilai": "Tidak ada"},
        {"aspek": "level_liga ber-noise",      "nilai": "Ya (noise < 0.08 dari bilangan bulat)"},
        {"aspek": "tipe_badan format ganda",   "nilai": "Ya (<bentuk> (<kelompok tinggi>))"},
    ]

    # Kuantitas
    n_tr_num = df_train.select_dtypes(include=[np.number]).shape[1]
    n_tr_cat = df_train.select_dtypes(include=["object"]).shape[1]
    kuantitas = [
        {"aspek": "Jumlah instans train",   "nilai": str(df_train.shape[0])},
        {"aspek": "Jumlah instans test",    "nilai": str(df_test.shape[0])},
        {"aspek": "Fitur numerik",          "nilai": str(n_tr_num)},
        {"aspek": "Fitur kategorikal",      "nilai": str(n_tr_cat)},
        {"aspek": "Distribusi target",      "nilai": "Mendekati normal, sedikit right-skew"},
        {"aspek": "Distribusi nilai_pasar", "nilai": "Sangat right-skewed (skewness ~8,6)"},
    ]

    # Keputusan preprocessing
    keputusan = [
        {
            "keputusan": "Bulatkan level_liga ke bilangan bulat 1/2/3/4",
            "alasan"   : "Noise < 0.08, bilangan bulat merepresentasikan level sebenarnya (Materi08 ??? Noisy Data)",
        },
        {
            "keputusan": "log1p pada nilai_pasar, gaji, klausul_pelepasan",
            "alasan"   : "Skewness sangat tinggi (>7); log1p mereduksi kemencengan agar model linear lebih stabil [LUAR SLIDE]",
        },
        {
            "keputusan": "Buat flag _na untuk nilai_pasar dan klausul_pelepasan; flag _nol untuk nilai_pasar dan gaji",
            "alasan"   : "Missing mungkin bukan acak (pemain muda/nilai rendah); nilai 0 bisa bermakna berbeda",
        },
        {
            "keputusan": "Imputasi median untuk semua kolom numerik (di-fit pada train)",
            "alasan"   : "Median lebih tahan terhadap outlier dibanding mean (Materi08 ??? Missing Values)",
        },
        {
            "keputusan": "Pisahkan tipe_badan ??? bentuk_badan (Kurus/Normal/Kekar/Unik/Tidak Diketahui)",
            "alasan"   : "Kategori 'Unik' memiliki mean target 80.2 vs 65.7, sinyal kuat; tinggi sudah ada di tinggi_cm",
        },
        {
            "keputusan": "Tambah fitur is_kiper dari aturan (kiper_menyelam>40) & (tekel_berdiri<30)",
            "alasan"   : "Aturan cocok sempurna dengan label Kiper; 63 kiper ditemukan di baris posisi_utama kosong",
        },
        {
            "keputusan": "Interaksi fitur numerik ?? is_kiper",
            "alasan"   : "Rating kiper dan non-kiper ditentukan atribut berbeda; korelasi reaksi dengan target 0.88",
        },
        {
            "keputusan": "Standarisasi z-score pada fitur numerik kontinu",
            "alasan"   : "Diperlukan agar gradient descent konvergen lebih cepat [LUAR SLIDE]",
        },
    ]

    return {
        "deskripsi"              : pd.DataFrame(deskripsi),
        "kualitas"               : pd.DataFrame(kualitas),
        "kuantitas"              : pd.DataFrame(kuantitas),
        "keputusan_preprocessing": pd.DataFrame(keputusan),
    }
