"""
Tes pytest untuk RegressionPreprocessor.
IF3070 Dasar Inteligensi Artifisial – Tugas Besar 2 (Regresi)

Mencakup kontrak SPEC §4:
  - dtype float64 tanpa NaN
  - jumlah baris test tidak berubah (5.522)
  - jumlah kolom train == test
  - kategori hanya di test → vektor nol
  - save → load menghasilkan transform identik
  - tidak ada kebocoran dari test ke statistik train
  - semua kombinasi flag berjalan tanpa error

Referensi: Materi08 Slide 63 (alur persiapan data), SPEC §4.
"""

from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Pastikan root repo ada di sys.path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.regression_preprocessor import RegressionPreprocessor
from src.preprocessing.transformation import POSISI_TERURUT

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PATH_TRAIN = os.path.join(ROOT, "data", "train.csv")
PATH_TEST = os.path.join(ROOT, "data", "test.csv")
N_TEST = 5522


# ===========================================================================
# Fixture
# ===========================================================================

@pytest.fixture(scope="module")
def df_train() -> pd.DataFrame:
    return pd.read_csv(PATH_TRAIN)


@pytest.fixture(scope="module")
def df_test() -> pd.DataFrame:
    return pd.read_csv(PATH_TEST)


@pytest.fixture(scope="module")
def preprocessor(df_train: pd.DataFrame) -> RegressionPreprocessor:
    """Preprocessor default (semua default parameter)."""
    return RegressionPreprocessor().fit(df_train)


# ===========================================================================
# 1. Validasi error sebelum fit
# ===========================================================================

def test_transform_sebelum_fit_runtime_error(df_test: pd.DataFrame) -> None:
    """
    transform dan get_feature_names sebelum fit harus melempar RuntimeError
    dengan pesan yang menyebut 'sebelum fit'.
    """
    pp = RegressionPreprocessor()
    with pytest.raises(RuntimeError, match="sebelum fit"):
        pp.transform(df_test)
    with pytest.raises(RuntimeError, match="sebelum fit"):
        pp.get_feature_names()


# ===========================================================================
# 2. Validasi kolom wajib hilang
# ===========================================================================

def test_kolom_wajib_hilang(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """
    fit tanpa kolom wajib harus melempar ValueError menyebut nama kolom.
    transform tanpa kolom wajib harus melempar ValueError menyebut nama kolom.
    """
    # fit tanpa reaksi (ada di COLS_NUMERIK_KONTINU via SKILL_COLS)
    tanpa_reaksi = df_train.drop(columns=["reaksi"])
    with pytest.raises(ValueError, match="reaksi"):
        RegressionPreprocessor().fit(tanpa_reaksi)

    # fit tanpa target
    tanpa_target = df_train.drop(columns=["target"])
    with pytest.raises(ValueError, match="target"):
        RegressionPreprocessor().fit(tanpa_target)

    # transform tanpa kiper_menyelam (kolom wajib transform; diperlukan make_is_kiper)
    pp = RegressionPreprocessor(
        use_log=False,
        use_position_interaction=False,
        position_imputer="unknown",
    ).fit(df_train)
    with pytest.raises((ValueError, RuntimeError), match="kiper_menyelam"):
        pp.transform(df_test.drop(columns=["kiper_menyelam"]))


# ===========================================================================
# 3. Output float64 tanpa NaN; baris test; jumlah kolom konsisten
# ===========================================================================

def test_output_float64_tanpa_nan_dan_baris_test(
    preprocessor: RegressionPreprocessor,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> None:
    """
    Kontrak utama transform:
    - dtype float64
    - tidak ada NaN / inf
    - baris test == 5.522
    - baris train sama dengan len(df_train)
    - jumlah kolom train == test
    - get_feature_names() panjangnya sama dengan jumlah kolom
    - kolom 'id', 'target', teks asli tidak ada
    - kolom biner wajib ada (flag, is_kiper, kaki_kiri)
    - ada kolom interaksi ('*' dalam nama)
    """
    assert len(df_test) == N_TEST, f"Ukuran test.csv harus {N_TEST}, bukan {len(df_test)}."

    X_train = preprocessor.transform(df_train)
    X_test = preprocessor.transform(df_test)

    # dtype dan kebersihan
    assert X_train.dtype == np.float64, "dtype train harus float64."
    assert X_test.dtype == np.float64, "dtype test harus float64."
    assert X_train.ndim == 2, "train harus array 2D."
    assert X_test.ndim == 2, "test harus array 2D."
    assert np.isfinite(X_train).all(), "X_train masih ada NaN / inf."
    assert np.isfinite(X_test).all(), "X_test masih ada NaN / inf."

    # Jumlah baris
    assert X_test.shape[0] == N_TEST, f"Baris test harus {N_TEST}."
    assert X_train.shape[0] == len(df_train), "Baris train harus sama dengan df_train."

    # Jumlah kolom konsisten
    assert X_train.shape[1] == X_test.shape[1], "Jumlah kolom train != test."

    # get_feature_names
    nama = preprocessor.get_feature_names()
    assert len(nama) == X_test.shape[1], "Panjang get_feature_names() != jumlah kolom."
    assert "id" not in nama, "'id' tidak boleh jadi fitur."
    assert "target" not in nama, "'target' tidak boleh jadi fitur."
    assert "posisi_utama" not in nama
    assert "tipe_badan" not in nama
    assert "bentuk_badan" not in nama

    # Kolom biner wajib
    for kolom in (
        "nilai_pasar_na",
        "klausul_pelepasan_na",
        "nilai_pasar_nol",
        "gaji_nol",
        "is_kiper",
        "kaki_kiri",
    ):
        assert kolom in nama, f"Kolom biner '{kolom}' tidak ada dalam get_feature_names()."

    # Ada kolom interaksi
    assert any("*" in k for k in nama), "Tidak ada kolom interaksi posisi×skill."


# ===========================================================================
# 4. Kategori hanya di test → vektor nol
# ===========================================================================

def test_kategori_hanya_di_test_vektor_nol(
    preprocessor: RegressionPreprocessor,
    df_test: pd.DataFrame,
) -> None:
    """
    Kategori yang tidak muncul di train (posisi, bentuk_badan, kaki) →
    kolom encoding bernilai 0.
    Referensi: SPEC §4 "Kategori yang hanya muncul di test menjadi vektor nol."
    """
    baris = df_test.iloc[[0]].copy()
    baris["posisi_utama"] = "Kapten Luar Negeri"      # posisi baru
    baris["tipe_badan"] = "Raksasa (200+)"            # bentuk baru
    baris["kaki_dominan"] = "Keduanya"                # kategori baru

    X = preprocessor.transform(baris)
    nama = preprocessor.get_feature_names()

    # Indeks kolom posisi, bentuk_badan, dan kaki_kiri
    indeks_encode = [
        i for i, k in enumerate(nama)
        if k == "kaki_kiri" or k.startswith("bentuk_badan_") or k in POSISI_TERURUT
    ]
    assert indeks_encode, "Kolom encoding kategori tidak ada pada hasil."
    assert np.all(X[0, indeks_encode] == 0.0), (
        "Kategori yang tidak ada di train harus menghasilkan vektor nol."
    )


def test_posisi_kosong_knn_berjumlah_1(
    preprocessor: RegressionPreprocessor,
    df_test: pd.DataFrame,
) -> None:
    """
    Baris dengan posisi_utama kosong + imputer=knn menghasilkan pecahan
    tetangga (jumlahnya 1,0 bukan nol).
    [LUAR SLIDE] Pecahan tetangga (slide memakai kelas mayoritas).
    """
    kosong = df_test.iloc[[0]].copy()
    kosong["posisi_utama"] = np.nan
    X_knn = preprocessor.transform(kosong)
    nama = preprocessor.get_feature_names()
    indeks_posisi = [i for i, k in enumerate(nama) if k in POSISI_TERURUT]
    assert indeks_posisi, "Kolom posisi tidak ada dalam get_feature_names()."
    assert np.isclose(X_knn[0, indeks_posisi].sum(), 1.0), (
        "Pecahan k-NN harus berjumlah 1,0 untuk baris posisi kosong."
    )


def test_posisi_unknown_vektor_nol(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> None:
    """
    Baris posisi kosong + imputer=unknown → kolom posisi semua 0.
    """
    pp = RegressionPreprocessor(
        use_log=False,
        use_position_interaction=False,
        position_imputer="unknown",
        clip_outliers=False,
        pca_variance=None,
    ).fit(df_train)

    baris = df_test.iloc[[0]].copy()
    baris["posisi_utama"] = None
    X = pp.transform(baris)
    nama = pp.get_feature_names()
    indeks_posisi = [i for i, k in enumerate(nama) if k in POSISI_TERURUT]
    assert indeks_posisi, "Kolom posisi tidak ada dalam get_feature_names()."
    assert np.all(X[0, indeks_posisi] == 0.0), (
        "imputer=unknown + posisi kosong harus menghasilkan vektor nol."
    )


# ===========================================================================
# 5. Save → load menghasilkan transform identik
# ===========================================================================

def test_save_load_identik(
    preprocessor: RegressionPreprocessor,
    df_test: pd.DataFrame,
    tmp_path,
) -> None:
    """
    save lalu load menghasilkan array identik secara byte (np.array_equal).
    get_feature_names() juga sama persis.
    """
    sebelum = preprocessor.transform(df_test)
    path = tmp_path / "preprocessor.pkl"
    preprocessor.save(path)

    dimuat = RegressionPreprocessor.load(path)
    sesudah = dimuat.transform(df_test)

    assert np.array_equal(sebelum, sesudah), (
        "Hasil transform setelah load tidak identik dengan sebelum save."
    )
    assert dimuat.get_feature_names() == preprocessor.get_feature_names(), (
        "get_feature_names() setelah load tidak identik."
    )


# ===========================================================================
# 6. Tidak ada kebocoran dari data test ke statistik train
# ===========================================================================

def test_tidak_ada_kebocoran_dari_test(
    preprocessor: RegressionPreprocessor,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> None:
    """
    Semua statistik (mean, median, bobot KNN) berasal dari train saja.
    Memodifikasi test tidak boleh mengubah statistik atau hasil transform.

    Referensi: SPEC §4 "Semua statistik di-fit pada train saja."
    """
    # Ambil snapshot statistik train sebelum menyentuh test.
    mean_reaksi_train = preprocessor._std_params["mean"]["reaksi"]
    median_berat_train = preprocessor._imputer_params["medians"]["berat_kg"]
    knn_X_train_snapshot = preprocessor._knn._X_train.copy()

    # Verifikasi statistik sesuai dengan train (bukan test).
    reaksi_arr = df_train["reaksi"].to_numpy(dtype=np.float64)
    reaksi_valid = reaksi_arr[np.isfinite(reaksi_arr)]
    assert mean_reaksi_train == pytest.approx(float(np.mean(reaksi_valid))), (
        "mean reaksi harus dari train, bukan test."
    )

    berat_arr = df_train["berat_kg"].to_numpy(dtype=np.float64)
    berat_valid = berat_arr[np.isfinite(berat_arr)]
    assert median_berat_train == pytest.approx(float(np.median(berat_valid))), (
        "median berat_kg harus dari train, bukan test."
    )

    # Simpan hasil transform asli.
    X_train_asli = preprocessor.transform(df_train)
    X_test_asli = preprocessor.transform(df_test)

    # Modifikasi test dengan nilai ekstrem.
    test_rusak = df_test.copy()
    test_rusak["reaksi"] = 0.0
    test_rusak["berat_kg"] = 1.0e9
    test_rusak["gaji"] = 1.0e12
    test_rusak["posisi_utama"] = "Kapten Asing"
    preprocessor.transform(test_rusak)  # Jangan simpan hasilnya.

    # Statistik tidak boleh berubah.
    assert preprocessor._std_params["mean"]["reaksi"] == mean_reaksi_train, (
        "mean reaksi berubah setelah transform test — ada kebocoran."
    )
    assert preprocessor._imputer_params["medians"]["berat_kg"] == median_berat_train, (
        "median berat_kg berubah setelah transform test — ada kebocoran."
    )
    assert np.array_equal(preprocessor._knn._X_train, knn_X_train_snapshot), (
        "Data train KNN berubah setelah transform test — ada kebocoran."
    )

    # Hasil transform sebelum dan sesudah modifikasi test harus identik.
    assert np.array_equal(preprocessor.transform(df_train), X_train_asli), (
        "Hasil transform(df_train) berubah setelah mengubah test."
    )
    assert np.array_equal(preprocessor.transform(df_test), X_test_asli), (
        "Hasil transform(df_test) berubah setelah mengubah test yang berbeda."
    )


# ===========================================================================
# 7. Semua kombinasi flag berjalan tanpa error
# ===========================================================================

def test_semua_kombinasi_flag(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """
    Semua kombinasi parameter berjalan tanpa error.
    Output memenuhi kontrak dtype, shape, NaN.
    Bila PCA aktif: nama fitur dimulai PC1 dan diakhiri PCk.
    Tampilkan jumlah fitur tiap konfigurasi.
    """
    assert len(df_test) == N_TEST, f"Ukuran test.csv harus {N_TEST}."

    hasil: list[dict] = []

    for use_log, interaksi, imputer, clip, corr, pca in itertools.product(
        (False, True),           # use_log
        (False, True),           # use_position_interaction
        ("knn", "unknown"),      # position_imputer
        (False, True),           # clip_outliers
        (None, 0.95),            # drop_corr_threshold
        (None, 0.95),            # pca_variance
    ):
        pp = RegressionPreprocessor(
            use_log=use_log,
            use_position_interaction=interaksi,
            position_imputer=imputer,
            clip_outliers=clip,
            drop_corr_threshold=corr,
            pca_variance=pca,
            random_state=42,
        ).fit(df_train)

        X_train = pp.transform(df_train)
        X_test = pp.transform(df_test)

        # Kontrak dtype.
        assert X_train.dtype == np.float64
        assert X_test.dtype == np.float64
        # Kontrak kebersihan.
        assert np.isfinite(X_train).all(), (
            f"NaN/inf di train: log={use_log} interaksi={interaksi} "
            f"imputer={imputer} clip={clip} corr={corr} pca={pca}"
        )
        assert np.isfinite(X_test).all(), (
            f"NaN/inf di test: log={use_log} interaksi={interaksi} "
            f"imputer={imputer} clip={clip} corr={corr} pca={pca}"
        )
        # Kontrak baris.
        assert X_test.shape[0] == N_TEST
        assert X_train.shape[0] == len(df_train)
        # Konsistensi kolom.
        assert X_train.shape[1] == X_test.shape[1]
        # get_feature_names.
        nama = pp.get_feature_names()
        assert len(nama) == X_test.shape[1]

        # Bila PCA aktif: nama harus PC1..PCk.
        if pca is not None:
            assert nama[0] == "PC1", f"Nama pertama harus 'PC1', bukan {nama[0]!r}."
            assert nama[-1] == f"PC{X_test.shape[1]}", (
                f"Nama terakhir harus 'PC{X_test.shape[1]}', bukan {nama[-1]!r}."
            )

        hasil.append(
            {
                "use_log": use_log,
                "use_position_interaction": interaksi,
                "position_imputer": imputer,
                "clip_outliers": clip,
                "drop_corr_threshold": corr,
                "pca_variance": pca,
                "n_fitur": int(X_test.shape[1]),
            }
        )

    # Cetak tabel ringkasan ke stdout (terlihat dengan pytest -s).
    print(
        "\n"
        "Jumlah fitur tiap konfigurasi\n"
        f"{'log':<5} {'interaksi':<10} {'imputer':<8} "
        f"{'clip':<6} {'corr':<6} {'pca':<5}  {'n_fitur':>7}"
    )
    for r in hasil:
        print(
            f"{str(r['use_log']):<5} {str(r['use_position_interaction']):<10} "
            f"{r['position_imputer']:<8} {str(r['clip_outliers']):<6} "
            f"{str(r['drop_corr_threshold']):<6} {str(r['pca_variance']):<5}  "
            f"{r['n_fitur']:>7}"
        )
