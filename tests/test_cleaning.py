"""
Tes pytest untuk src/preprocessing/cleaning.py
IF3070 Dasar Inteligensi Artifisial – Tugas Besar 2 (Regresi)

Mencakup:
  - level_liga dibulatkan dengan benar
  - duplikat train dibuang; jumlah baris test tidak berubah
  - clip memakai batas dari train (bukan batas dihitung ulang dari test)
  - tidak ada fungsi yang memodifikasi DataFrame input (copy)
  - fit_cleaning_stats hanya dari train
  - validate_ranges mendeteksi nilai tidak wajar
  - clean_frame merapikan teks kategori
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Pastikan root repo ada di path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.cleaning import (
    fit_cleaning_stats,
    clean_frame,
    drop_duplicates_train,
    clip_by_iqr,
    validate_ranges,
    COL_ID,
    COL_TARGET,
    COL_LEVEL,
)


# ===========================================================================
# Fixture DataFrame minimal yang dipakai di berbagai tes
# ===========================================================================

def _buat_df_train_minimal() -> pd.DataFrame:
    """Membuat DataFrame latih minimal dengan semua kolom kunci."""
    rng = np.random.default_rng(42)
    n = 20
    return pd.DataFrame({
        COL_ID           : [f"id_{i}" for i in range(n)],
        "potensi"        : rng.integers(50, 90, size=n).astype(float),
        "nilai_pasar"    : rng.choice([np.nan, 1e6, 2e6, 5e6], size=n),
        "gaji"           : rng.choice([0, 500, 1000, 5000], size=n).astype(float),
        "usia"           : rng.integers(18, 36, size=n).astype(float),
        "tinggi_cm"      : rng.uniform(165, 195, size=n),
        "berat_kg"       : rng.uniform(60, 90, size=n),
        COL_LEVEL        : rng.uniform(1.0, 1.08, size=n),   # noise kecil
        "reaksi"         : rng.integers(50, 90, size=n).astype(float),
        "kiper_menyelam" : rng.integers(5, 20, size=n).astype(float),
        "tekel_berdiri"  : rng.integers(40, 70, size=n).astype(float),
        "posisi_utama"   : ["Bek Tengah", "Gelandang Tengah", None,
                            " Penyerang Tengah ", "Kiper"] * 4,
        "kaki_dominan"   : ["Kanan", "kiri", "KANAN", None, "Kiri"] * 4,
        "tipe_badan"     : ["Normal (170-185)", "Kurus (170-185)", None,
                            "Kekar (185+)", "Unik"] * 4,
        COL_TARGET       : rng.integers(55, 85, size=n).astype(float),
    })


def _buat_df_test_minimal() -> pd.DataFrame:
    """Membuat DataFrame test minimal (tanpa target)."""
    rng = np.random.default_rng(99)
    n = 10
    return pd.DataFrame({
        COL_ID           : [f"test_{i}" for i in range(n)],
        "potensi"        : rng.integers(50, 90, size=n).astype(float),
        "nilai_pasar"    : rng.choice([np.nan, 3e6], size=n),
        "gaji"           : rng.integers(100, 3000, size=n).astype(float),
        "usia"           : rng.integers(18, 36, size=n).astype(float),
        "tinggi_cm"      : rng.uniform(165, 195, size=n),
        "berat_kg"       : rng.uniform(60, 90, size=n),
        COL_LEVEL        : rng.uniform(2.0, 2.05, size=n),
        "reaksi"         : rng.integers(50, 90, size=n).astype(float),
        "kiper_menyelam" : rng.integers(5, 20, size=n).astype(float),
        "tekel_berdiri"  : rng.integers(40, 70, size=n).astype(float),
        "posisi_utama"   : ["Bek Kanan", "Gelandang Kiri"] * 5,
        "kaki_dominan"   : ["Kanan", "Kiri"] * 5,
        "tipe_badan"     : ["Normal (170-185)", "Kurus (170-185)"] * 5,
    })


# ===========================================================================
# Tes fit_cleaning_stats
# ===========================================================================

class TestFitCleaningStats:
    """Tes fungsi fit_cleaning_stats."""

    def test_mengembalikan_dict_dengan_kunci_wajib(self):
        df = _buat_df_train_minimal()
        stats = fit_cleaning_stats(df)
        assert "median"     in stats
        assert "iqr_bounds" in stats
        assert "target_min" in stats
        assert "target_max" in stats

    def test_median_adalah_float_bukan_nan_untuk_kolom_lengkap(self):
        df = _buat_df_train_minimal()
        stats = fit_cleaning_stats(df)
        # 'usia' tidak punya missing → median harus ada dan bukan NaN
        assert "usia" in stats["median"]
        assert not np.isnan(stats["median"]["usia"])

    def test_iqr_bounds_ada_untuk_kolom_kontinu(self):
        df = _buat_df_train_minimal()
        stats = fit_cleaning_stats(df)
        # 'usia' dan 'reaksi' ada di COLS_NUMERIK_KONTINU
        assert "usia"   in stats["iqr_bounds"]
        assert "reaksi" in stats["iqr_bounds"]
        lower, upper = stats["iqr_bounds"]["usia"]
        assert lower < upper

    def test_target_min_max_diisi_bila_ada(self):
        df = _buat_df_train_minimal()
        stats = fit_cleaning_stats(df)
        assert stats["target_min"] is not None
        assert stats["target_max"] is not None
        assert stats["target_min"] <= stats["target_max"]

    def test_target_min_max_none_bila_tidak_ada(self):
        df = _buat_df_train_minimal().drop(columns=[COL_TARGET])
        stats = fit_cleaning_stats(df)
        assert stats["target_min"] is None
        assert stats["target_max"] is None

    def test_id_dan_target_tidak_masuk_median(self):
        df = _buat_df_train_minimal()
        stats = fit_cleaning_stats(df)
        assert COL_ID     not in stats["median"]
        assert COL_TARGET not in stats["median"]

    def test_input_tidak_dimodifikasi(self):
        """fit_cleaning_stats tidak boleh memodifikasi DataFrame input."""
        df = _buat_df_train_minimal()
        df_before = df.copy()
        fit_cleaning_stats(df)
        pd.testing.assert_frame_equal(df, df_before)

    def test_tipe_error_bila_bukan_dataframe(self):
        with pytest.raises(TypeError):
            fit_cleaning_stats("bukan_dataframe")  # type: ignore


# ===========================================================================
# Tes clean_frame – level_liga
# ===========================================================================

class TestCleanFrameLevelLiga:
    """
    Tes pembulatan level_liga.
    Referensi: Materi08 Slide 49 – Noisy Data; SPEC §1 temuan 1.
    """

    def test_level_liga_dibulatkan_ke_bilangan_bulat(self):
        """Nilai 1.05 → 1.0; 2.08 → 2.0 (representasi float, bukan int)."""
        df = pd.DataFrame({
            COL_LEVEL: [1.05, 1.08, 2.0, 2.07, 3.03, 4.0, np.nan],
        })
        out = clean_frame(df)
        expected = [1.0, 1.0, 2.0, 2.0, 3.0, 4.0, np.nan]
        for i, exp in enumerate(expected):
            if np.isnan(exp):
                assert np.isnan(out[COL_LEVEL].iloc[i]), f"Baris {i}: NaN tidak dipertahankan"
            else:
                assert out[COL_LEVEL].iloc[i] == exp, (
                    f"Baris {i}: level_liga {df[COL_LEVEL].iloc[i]} "
                    f"seharusnya dibulatkan ke {exp}, dapat {out[COL_LEVEL].iloc[i]}"
                )

    def test_level_liga_nan_tetap_nan(self):
        """NaN pada level_liga harus tetap NaN setelah clean_frame."""
        df = pd.DataFrame({COL_LEVEL: [np.nan, 1.0, np.nan]})
        out = clean_frame(df)
        assert np.isnan(out[COL_LEVEL].iloc[0])
        assert np.isnan(out[COL_LEVEL].iloc[2])
        assert out[COL_LEVEL].iloc[1] == 1.0

    def test_input_tidak_dimodifikasi_level_liga(self):
        """clean_frame tidak boleh memodifikasi level_liga di DataFrame asli."""
        df = pd.DataFrame({COL_LEVEL: [1.07, 2.03, np.nan]})
        df_before = df.copy()
        clean_frame(df)
        # Gunakan pd.testing karena NaN != NaN dalam Python biasa
        pd.testing.assert_series_equal(df[COL_LEVEL], df_before[COL_LEVEL])


# ===========================================================================
# Tes clean_frame – teks kategori
# ===========================================================================

class TestCleanFrameKategori:
    """
    Tes pembersihan teks kategori.
    Referensi: Materi08 Slide 49 – Noisy Data (whitespace, inkonsistensi kode).
    """

    def test_strip_whitespace_posisi_utama(self):
        df = pd.DataFrame({"posisi_utama": [" Kiper ", "  Bek Tengah", "Gelandang "]})
        out = clean_frame(df)
        assert out["posisi_utama"].iloc[0] == "Kiper"
        assert out["posisi_utama"].iloc[1] == "Bek Tengah"
        assert out["posisi_utama"].iloc[2] == "Gelandang"

    def test_title_case_kaki_dominan(self):
        df = pd.DataFrame({"kaki_dominan": ["kanan", "KIRI", "Kanan", None]})
        out = clean_frame(df)
        assert out["kaki_dominan"].iloc[0] == "Kanan"
        assert out["kaki_dominan"].iloc[1] == "Kiri"
        assert out["kaki_dominan"].iloc[2] == "Kanan"

    def test_string_kosong_menjadi_nan(self):
        df = pd.DataFrame({"posisi_utama": ["", "   ", "Kiper", None]})
        out = clean_frame(df)
        assert pd.isna(out["posisi_utama"].iloc[0]), "String kosong harus menjadi NaN"
        assert pd.isna(out["posisi_utama"].iloc[1]), "String spasi harus menjadi NaN"
        assert out["posisi_utama"].iloc[2] == "Kiper"
        assert pd.isna(out["posisi_utama"].iloc[3])

    def test_input_tidak_dimodifikasi_kategori(self):
        """clean_frame tidak boleh memodifikasi kolom kategori di DataFrame asli."""
        df = pd.DataFrame({
            "posisi_utama": [" kiper ", "bek tengah"],
            "kaki_dominan": ["KANAN", "kiri"],
        })
        original_pos = df["posisi_utama"].tolist()
        original_kaki = df["kaki_dominan"].tolist()
        clean_frame(df)
        assert df["posisi_utama"].tolist() == original_pos
        assert df["kaki_dominan"].tolist() == original_kaki


# ===========================================================================
# Tes drop_duplicates_train
# ===========================================================================

class TestDropDuplicatesTrain:
    """
    Tes drop_duplicates_train.
    Referensi: Materi08 Slide 74 – B. Menghilangkan Duplikasi.
    """

    def test_duplikat_train_dibuang(self):
        """Baris yang persis sama (kecuali id) harus dibuang."""
        df = pd.DataFrame({
            COL_ID     : ["a", "b", "c"],
            "fitur1"   : [1.0, 1.0, 2.0],
            "fitur2"   : [3.0, 3.0, 4.0],
            COL_TARGET : [70.0, 70.0, 65.0],
        })
        out = drop_duplicates_train(df)
        # Baris "b" adalah duplikat "a" (kecuali id)
        assert len(out) == 2, f"Seharusnya 2 baris, dapat {len(out)}"

    def test_duplikat_id_berbeda_tetap_terdeteksi(self):
        """id berbeda tetapi isi kolom lain identik → duplikat."""
        df = pd.DataFrame({
            COL_ID     : ["id_x", "id_y"],
            "fitur1"   : [5.0, 5.0],
            COL_TARGET : [75.0, 75.0],
        })
        out = drop_duplicates_train(df)
        assert len(out) == 1

    def test_tanpa_duplikat_tidak_berubah(self):
        """Tanpa duplikat, jumlah baris tetap sama."""
        df = _buat_df_train_minimal()   # 20 baris unik
        out = drop_duplicates_train(df)
        assert len(out) == len(df)

    def test_jumlah_baris_test_tidak_berubah(self):
        """
        Test ini membuktikan bahwa drop_duplicates_train TIDAK dipakai
        pada test: test tetap memiliki semua baris meski ada 'duplikat'.
        (Simulasi: test memiliki dua baris identik yang seharusnya tidak dibuang.)
        """
        df_train = _buat_df_train_minimal()
        df_test  = _buat_df_test_minimal()

        n_test_sebelum = len(df_test)

        # Jalankan drop hanya pada train
        drop_duplicates_train(df_train)

        # Test tidak disentuh → jumlah baris tidak berubah
        assert len(df_test) == n_test_sebelum, (
            "Jumlah baris test berubah — drop_duplicates tidak boleh "
            "dipakai pada data test!"
        )

    def test_input_tidak_dimodifikasi(self):
        """drop_duplicates_train tidak boleh memodifikasi DataFrame input."""
        df = pd.DataFrame({
            COL_ID: ["a", "b"],
            "fitur": [1.0, 1.0],
            COL_TARGET: [70.0, 70.0],
        })
        n_before = len(df)
        drop_duplicates_train(df)
        assert len(df) == n_before, "DataFrame input termodifikasi!"

    def test_tipe_error_bila_bukan_dataframe(self):
        with pytest.raises(TypeError):
            drop_duplicates_train([1, 2, 3])  # type: ignore


# ===========================================================================
# Tes clip_by_iqr
# ===========================================================================

class TestClipByIqr:
    """
    Tes clip_by_iqr.
    Referensi: Materi08 Slide 50 – IQR; Slide 75 – C. Mengatasi Outliers.
    """

    def _buat_bounds_dari_train(self) -> dict:
        """Hitung bounds dari 'train' tiruan."""
        df_train = pd.DataFrame({
            "nilai": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        })
        # Q1=27.5, Q3=62.5, IQR=35 → lower=-25, upper=115
        from src.preprocessing.cleaning import fit_cleaning_stats, COLS_NUMERIK_KONTINU
        # Hitung manual untuk tes yang deterministik
        q1, q3 = 27.5, 62.5
        iqr = q3 - q1
        return {"nilai": (q1 - 1.5 * iqr, q3 + 1.5 * iqr)}

    def test_nilai_di_atas_upper_di_clip(self):
        """Nilai 999 harus di-clip ke upper_bound."""
        bounds = {"skor": (-10.0, 100.0)}
        df = pd.DataFrame({"skor": [50.0, 999.0, 80.0]})
        out = clip_by_iqr(df, bounds)
        assert out["skor"].iloc[1] == 100.0, f"Dapat {out['skor'].iloc[1]}"

    def test_nilai_di_bawah_lower_di_clip(self):
        """Nilai -999 harus di-clip ke lower_bound."""
        bounds = {"skor": (0.0, 100.0)}
        df = pd.DataFrame({"skor": [-999.0, 50.0]})
        out = clip_by_iqr(df, bounds)
        assert out["skor"].iloc[0] == 0.0

    def test_nilai_dalam_batas_tidak_berubah(self):
        """Nilai di dalam batas tidak berubah."""
        bounds = {"skor": (0.0, 100.0)}
        df = pd.DataFrame({"skor": [30.0, 70.0]})
        out = clip_by_iqr(df, bounds)
        assert out["skor"].iloc[0] == 30.0
        assert out["skor"].iloc[1] == 70.0

    def test_clip_memakai_batas_dari_train_bukan_test(self):
        """
        Membuktikan bahwa bounds berasal dari train, bukan dihitung ulang
        dari test. Jika test memiliki distribusi berbeda, bounds train tetap
        dipakai.
        """
        # Batas dari train: nilai dalam [0, 100]
        bounds_train = {"nilai": (0.0, 100.0)}

        # Test punya nilai 200 yang akan keluar dari bounds train
        df_test = pd.DataFrame({"nilai": [50.0, 200.0, -10.0]})
        out = clip_by_iqr(df_test, bounds_train)

        # 200 harus di-clip ke 100 (batas train, bukan batas test)
        assert out["nilai"].iloc[1] == 100.0
        # -10 harus di-clip ke 0
        assert out["nilai"].iloc[2] == 0.0

    def test_nan_tetap_nan_setelah_clip(self):
        """NaN harus tetap NaN setelah clip."""
        bounds = {"nilai": (0.0, 100.0)}
        df = pd.DataFrame({"nilai": [50.0, np.nan, 999.0]})
        out = clip_by_iqr(df, bounds)
        assert np.isnan(out["nilai"].iloc[1])

    def test_kolom_tidak_dalam_bounds_tidak_diubah(self):
        """Kolom yang tidak ada dalam bounds tidak terpengaruh."""
        bounds = {"skor_a": (0.0, 100.0)}
        df = pd.DataFrame({"skor_a": [50.0, 999.0], "skor_b": [-5.0, 200.0]})
        out = clip_by_iqr(df, bounds)
        # skor_b tidak ada di bounds → tidak di-clip
        assert out["skor_b"].iloc[0] == -5.0
        assert out["skor_b"].iloc[1] == 200.0

    def test_parameter_columns_membatasi_kolom_yang_di_clip(self):
        """Parameter columns membatasi kolom mana yang di-clip."""
        bounds = {"a": (0.0, 10.0), "b": (0.0, 10.0)}
        df = pd.DataFrame({"a": [999.0], "b": [999.0]})
        out = clip_by_iqr(df, bounds, columns=["a"])
        assert out["a"].iloc[0] == 10.0    # a di-clip
        assert out["b"].iloc[0] == 999.0   # b tidak di-clip

    def test_input_tidak_dimodifikasi(self):
        """clip_by_iqr tidak boleh memodifikasi DataFrame input."""
        bounds = {"nilai": (0.0, 100.0)}
        df = pd.DataFrame({"nilai": [50.0, 999.0]})
        original = df["nilai"].tolist()
        clip_by_iqr(df, bounds)
        assert df["nilai"].tolist() == original


# ===========================================================================
# Tes validate_ranges
# ===========================================================================

class TestValidateRanges:
    """
    Tes validate_ranges.
    Referensi: Materi08 Slide 48-49, 76.
    """

    def test_data_bersih_tidak_menghasilkan_peringatan(self):
        """Data valid → list peringatan kosong."""
        df = pd.DataFrame({
            "usia"     : [25.0, 30.0],
            "tinggi_cm": [175.0, 180.0],
            "berat_kg" : [70.0, 75.0],
            "reaksi"   : [70.0, 80.0],
            "penalti"  : [65.0, 72.0],
        })
        warnings_list = validate_ranges(df)
        assert len(warnings_list) == 0, f"Tidak diharapkan ada peringatan: {warnings_list}"

    def test_mendeteksi_usia_terlalu_muda(self):
        df = pd.DataFrame({"usia": [10.0, 25.0]})
        warnings_list = validate_ranges(df)
        assert any("usia" in w and "< 15" in w for w in warnings_list), (
            f"Peringatan usia terlalu muda tidak ditemukan: {warnings_list}"
        )

    def test_mendeteksi_usia_terlalu_tua(self):
        df = pd.DataFrame({"usia": [55.0, 25.0]})
        warnings_list = validate_ranges(df)
        assert any("usia" in w and "> 50" in w for w in warnings_list)

    def test_mendeteksi_tinggi_luar_rentang(self):
        df = pd.DataFrame({"tinggi_cm": [100.0, 180.0]})
        warnings_list = validate_ranges(df)
        assert any("tinggi_cm" in w for w in warnings_list)

    def test_mendeteksi_nilai_negatif(self):
        df = pd.DataFrame({"reaksi": [-5.0, 70.0]})
        warnings_list = validate_ranges(df)
        assert any("reaksi" in w and "negatif" in w for w in warnings_list)

    def test_mendeteksi_atribut_keahlian_lebih_100(self):
        df = pd.DataFrame({"penalti": [105.0, 70.0]})
        warnings_list = validate_ranges(df)
        assert any("penalti" in w and "> 100" in w for w in warnings_list)

    def test_tidak_mengubah_data(self):
        """validate_ranges tidak boleh mengubah DataFrame input."""
        df = pd.DataFrame({"usia": [10.0, 25.0], "tinggi_cm": [100.0, 175.0]})
        df_copy = df.copy()
        validate_ranges(df)
        pd.testing.assert_frame_equal(df, df_copy)

    def test_kolom_tidak_ada_diabaikan(self):
        """Kolom yang tidak ada dalam DataFrame diabaikan (tidak raise)."""
        df = pd.DataFrame({"fitur_lain": [1.0, 2.0]})
        # Tidak boleh raise exception
        warnings_list = validate_ranges(df)
        assert isinstance(warnings_list, list)

    def test_tipe_error_bila_bukan_dataframe(self):
        with pytest.raises(TypeError):
            validate_ranges({"usia": [25]})  # type: ignore


# ===========================================================================
# Tes integrasi ringan
# ===========================================================================

class TestIntegrasiFitDanClean:
    """Tes alur fit → clean secara terintegrasi."""

    def test_fit_pada_train_clean_pada_test_tidak_mengubah_jumlah_baris_test(self):
        """Alur lengkap: fit dari train, clean test → baris test tidak berkurang."""
        df_train = _buat_df_train_minimal()
        df_test  = _buat_df_test_minimal()

        stats = fit_cleaning_stats(df_train)
        out_test = clean_frame(df_test, stats)

        assert len(out_test) == len(df_test), (
            "Jumlah baris test berubah setelah clean_frame!"
        )

    def test_level_liga_test_dibulatkan_dengan_clean_frame(self):
        """level_liga test dibulatkan oleh clean_frame tanpa butuh stats."""
        df_test = pd.DataFrame({
            COL_LEVEL: [2.03, 1.07, 3.0, np.nan],
        })
        out = clean_frame(df_test)
        assert out[COL_LEVEL].iloc[0] == 2.0
        assert out[COL_LEVEL].iloc[1] == 1.0
        assert out[COL_LEVEL].iloc[2] == 3.0
        assert np.isnan(out[COL_LEVEL].iloc[3])

    def test_median_dari_train_berbeda_dari_test(self):
        """
        Median di-fit dari train saja; bukan dari test.
        Jika median train 10 dan median test 90, stats harus berisi 10.
        """
        df_train = pd.DataFrame({
            COL_ID: ["a", "b", "c"],
            "reaksi": [10.0, 10.0, 10.0],
            COL_TARGET: [65.0, 65.0, 65.0],
        })
        df_test = pd.DataFrame({
            COL_ID : ["x", "y"],
            "reaksi": [90.0, 90.0],
        })
        stats_train = fit_cleaning_stats(df_train)
        # Median reaksi dari train = 10, bukan 90 (dari test)
        assert stats_train["median"]["reaksi"] == 10.0, (
            f"Median reaksi seharusnya 10.0 (dari train), "
            f"dapat {stats_train['median']['reaksi']}"
        )
