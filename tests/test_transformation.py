"""
Tes pytest untuk transformasi, seleksi fitur, dan PCA regresi.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.dim_reduction import PCAScratch
from src.preprocessing.feature_selection import (
    apply_selection,
    fit_corr_filter,
    fit_low_variance,
)
from src.preprocessing.transformation import (
    PositionKNN,
    add_position_interactions,
    apply_imputer,
    apply_log,
    apply_minmax,
    apply_onehot,
    apply_posisi,
    apply_standardizer,
    fit_imputer,
    fit_log_columns,
    fit_minmax,
    fit_onehot,
    fit_posisi,
    fit_standardizer,
    make_is_kiper,
    split_tipe_badan,
)


def test_log_flag_lalu_log1p_dan_input_tidak_berubah():
    df = pd.DataFrame(
        {
            "nilai_pasar": [0.0, np.nan, np.e - 1.0],
            "gaji": [0.0, 1.0, np.nan],
            "klausul_pelepasan": [np.nan, 0.0, 1.0],
        }
    )
    asli = df.copy()
    hasil = apply_log(df, fit_log_columns(df))
    pd.testing.assert_frame_equal(df, asli)
    assert hasil["nilai_pasar_na"].tolist() == [0.0, 1.0, 0.0]
    assert hasil["klausul_pelepasan_na"].tolist() == [1.0, 0.0, 0.0]
    assert hasil["nilai_pasar_nol"].tolist() == [1.0, 0.0, 0.0]
    assert hasil["gaji_nol"].tolist() == [1.0, 0.0, 0.0]
    assert "gaji_na" not in hasil.columns
    assert hasil.loc[0, "nilai_pasar"] == 0.0
    assert np.isnan(hasil.loc[1, "nilai_pasar"])
    assert np.isclose(hasil.loc[2, "nilai_pasar"], 1.0)


def test_statistik_fit_hanya_dari_train():
    train = pd.DataFrame(
        {
            "reaksi": [1.0, 3.0, 5.0, 7.0],
            "bentuk_badan": ["Kurus", "Normal", "Kurus", "Normal"],
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [1.0, 1.0, 1.0, 1.0],
        }
    )
    test = pd.DataFrame(
        {
            "reaksi": [100.0, np.nan],
            "bentuk_badan": ["Kurus", "Alien"],
            "a": [50.0, 60.0],
            "b": [9.0, 8.0],
        }
    )
    med = fit_imputer(train)
    std = fit_standardizer(train, cols=["reaksi"])
    kategori = fit_onehot(train)
    varians = fit_low_variance(train)

    test_ubah = test.copy()
    test_ubah["reaksi"] = [-1000.0, 1000.0]
    test_ubah["bentuk_badan"] = ["Zebra", "Zebra"]
    test_ubah["a"] = [0.0, 0.0]
    test_ubah["b"] = [3.0, 4.0]

    assert fit_imputer(train) == med
    assert fit_standardizer(train, cols=["reaksi"]) == std
    assert fit_onehot(train) == kategori
    assert fit_low_variance(train) == varians

    isi = apply_imputer(test, med)
    assert isi["reaksi"].tolist() == [100.0, 4.0]
    assert med["medians"]["reaksi"] == 4.0


def test_kategori_tak_dikenal_menjadi_vektor_nol():
    train = pd.DataFrame({"bentuk_badan": ["Kurus", "Normal", "Kurus"]})
    test = pd.DataFrame({"bentuk_badan": ["Alien", "Kurus"]})
    hasil = apply_onehot(test, fit_onehot(train))
    assert "bentuk_badan_alien" not in hasil.columns
    assert hasil.loc[0, "bentuk_badan_kurus"] == 0.0
    assert hasil.loc[0, "bentuk_badan_normal"] == 0.0
    assert hasil.loc[1, "bentuk_badan_kurus"] == 1.0
    assert hasil.loc[1, "bentuk_badan_normal"] == 0.0


def test_kaki_kiri_dan_minmax_pembanding():
    train = pd.DataFrame(
        {
            "kaki_dominan": ["Kanan", "Kiri", "Kanan"],
            "reaksi": [1.0, 2.0, 3.0],
        }
    )
    test = pd.DataFrame(
        {
            "kaki_dominan": ["KIRI", "Kedua", None],
            "reaksi": [1.0, 3.0, 5.0],
        }
    )
    hasil = apply_onehot(test, fit_onehot(train))
    assert hasil["kaki_kiri"].tolist() == [1.0, 0.0, 0.0]
    skala = apply_minmax(train, fit_minmax(train, cols=["reaksi"]))
    assert np.allclose(skala["reaksi"].to_numpy(), [0.0, 0.5, 1.0])


def test_is_kiper_dan_bentuk_badan():
    df = pd.DataFrame(
        {
            "kiper_menyelam": [41.0, 41.0, 10.0, np.nan],
            "tekel_berdiri": [29.0, 30.0, 10.0, 10.0],
            "tipe_badan": ["Kurus (170-185)", "Unik", "Tidak Diketahui", None],
        }
    )
    hasil = split_tipe_badan(make_is_kiper(df))
    assert hasil["is_kiper"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert hasil["bentuk_badan"].tolist() == [
        "Kurus",
        "Unik",
        "Tidak Diketahui",
        "Tidak Diketahui",
    ]
    assert not any(str(c).startswith("kelompok") for c in hasil.columns)


def test_posisi_onehot_keras_dan_knn_pada_baris_kosong():
    rng = np.random.default_rng(42)
    X_bek = rng.normal(loc=0.0, scale=0.05, size=(12, 2))
    X_kiper = rng.normal(loc=5.0, scale=0.05, size=(12, 2))
    X_latih = np.vstack([X_bek, X_kiper])
    y = np.array(["Bek Tengah"] * 12 + ["Kiper"] * 12)
    knn = PositionKNN().fit(X_latih, y, k=3)
    assert knn.posisi == ["Bek Tengah", "Kiper"]

    train = pd.DataFrame({"posisi_utama": y})
    # Baris 0 dekat Bek, baris 1 dekat Kiper, baris 2 kategori di luar train.
    X_skill = np.array(
        [
            [0.0, 0.0],
            [5.0, 5.0],
            [0.0, 0.0],
        ]
    )
    df = pd.DataFrame(
        {
            "posisi_utama": ["Bek Tengah", "Tidak Diketahui", "Penyerang Tengah"],
            "reaksi": [10.0, 20.0, 30.0],
        }
    )
    hasil = apply_posisi(df, fit_posisi(train), knn=knn, X_skill=X_skill)
    assert hasil.loc[0, "Bek Tengah"] == 1.0
    assert hasil.loc[0, "Kiper"] == 0.0
    assert hasil.loc[1, "Kiper"] == 1.0
    assert hasil.loc[1, "Bek Tengah"] == 0.0
    assert hasil.loc[2, "Bek Tengah"] == 0.0
    assert hasil.loc[2, "Kiper"] == 0.0

    proba = knn.predict_proba(X_skill[:1])
    assert proba.shape == (1, 2)
    assert np.isclose(proba.sum(), 1.0)

    interaksi = add_position_interactions(hasil, ["Bek Tengah", "Kiper"], ["reaksi"])
    assert np.isclose(interaksi.loc[0, "Bek Tengah*reaksi"], 10.0)
    assert np.isclose(interaksi.loc[1, "Kiper*reaksi"], 20.0)


def test_standardizer_mean_nol_std_satu_dan_biner_utuh():
    rng = np.random.default_rng(42)
    train = pd.DataFrame(
        {
            "reaksi": rng.normal(loc=70.0, scale=8.0, size=80),
            "is_kiper": np.array([0.0, 1.0] * 40),
            "konstan": np.ones(80),
        }
    )
    test = train.copy()
    test["reaksi"] = 0.0
    params = fit_standardizer(train, cols=["reaksi", "konstan"])
    assert fit_standardizer(train, cols=["reaksi", "konstan"])["mean"] == params["mean"]
    hasil = apply_standardizer(train, params)
    assert abs(hasil["reaksi"].mean()) < 1e-8
    assert abs(hasil["reaksi"].std(ddof=0) - 1.0) < 1e-8
    assert np.allclose(hasil["konstan"].to_numpy(), 0.0)
    assert np.array_equal(hasil["is_kiper"].to_numpy(), train["is_kiper"].to_numpy())
    # Apply pada test memakai mean/std train, dan tidak mengubah biner.
    uji = apply_standardizer(test, params)
    assert np.array_equal(uji["is_kiper"].to_numpy(), test["is_kiper"].to_numpy())


def test_seleksi_varians_dan_korelasi():
    rng = np.random.default_rng(42)
    n = 40
    a = rng.normal(size=n)
    b = a + rng.normal(scale=0.01, size=n)
    longgar = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "konstan": np.ones(n),
            "a": a,
            "b": b,
            "longgar": longgar,
            "catatan": ["x", "y"] * (n // 2),
        }
    )
    varians = fit_low_variance(df)
    assert varians["dropped"] == ["konstan"]
    tanpa_konstan = apply_selection(df, varians["selected_columns"])
    assert len(tanpa_konstan) == n
    assert "konstan" not in tanpa_konstan.columns

    tanpa_target = fit_corr_filter(tanpa_konstan[["a", "b", "longgar"]], threshold=0.9)
    assert tanpa_target["dropped"] == ["b"]

    # Target mengikuti b, jadi a yang hubungannya lebih lemah dibuang.
    dengan_target = fit_corr_filter(
        tanpa_konstan[["a", "b", "longgar"]],
        threshold=0.9,
        target=b,
    )
    assert dengan_target["dropped"] == ["a"]
    dipilih = apply_selection(
        tanpa_konstan[["a", "b", "longgar"]],
        dengan_target["selected_columns"],
    )
    assert list(dipilih.columns) == ["b", "longgar"]
    assert len(dipilih) == n


def test_pca_ortonormal_dan_varians_kumulatif():
    rng = np.random.default_rng(42)
    dasar = rng.normal(size=(300, 4))
    X = dasar @ np.diag([4.0, 2.0, 0.5, 0.1])
    X = X + np.array([10.0, -3.0, 2.0, 7.0])

    pca = PCAScratch(variance=0.90).fit(X)
    komponen = pca.components_
    assert komponen is not None
    assert pca.explained_variance_ratio_ is not None
    assert np.allclose(komponen @ komponen.T, np.eye(komponen.shape[0]), atol=1e-6)

    Xc = X - X.mean(axis=0)
    kovarians = np.cov(Xc, rowvar=False, ddof=1)
    eig = np.clip(np.sort(np.linalg.eigvalsh(kovarians))[::-1], 0.0, None)
    rasio = eig / eig.sum()
    k = pca.n_components_
    assert np.allclose(pca.explained_variance_ratio_, rasio[:k], atol=1e-6)
    assert pca.explained_variance_ratio_.sum() + 1e-8 >= 0.90
    assert rasio[: k - 1].sum() < 0.90

    proyeksi = pca.transform(X)
    assert proyeksi.shape == (X.shape[0], k)
    # Mengubah matriks lain tidak mengubah komponen yang sudah di-fit dari train.
    pca_lagi = PCAScratch(variance=0.90).fit(X)
    assert np.allclose(pca_lagi.components_, komponen)
    uji = pca.transform(X + 50.0)
    assert uji.shape[0] == X.shape[0]
    assert abs(uji.mean()) > 1.0
