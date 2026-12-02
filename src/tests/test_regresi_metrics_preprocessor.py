"""
Verifikasi regression_metrics (SPEC §5) dan kontrak RegressionPreprocessor (SPEC §4).

Jalankan dari root repo:  python -m pytest tests -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing.regression_preprocessor import RegressionPreprocessor
from src.utils.regression_metrics import mae, r2, rmse

DATA = Path(__file__).resolve().parents[2] / "data" / "regresi"


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------

def test_metrik_sama_dengan_sklearn():
    rng = np.random.default_rng(42)
    yt = rng.normal(65, 7, size=500)
    yp = yt + rng.normal(0, 1.3, size=500)
    assert mae(yt, yp) == pytest.approx(mean_absolute_error(yt, yp), rel=1e-12)
    assert rmse(yt, yp) == pytest.approx(np.sqrt(mean_squared_error(yt, yp)), rel=1e-12)
    assert r2(yt, yp) == pytest.approx(r2_score(yt, yp), rel=1e-12)
    for f in (mae, rmse, r2):
        assert isinstance(f(yt, yp), float)


def test_metrik_kasus_khusus():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0 and rmse(y, y) == 0.0 and r2(y, y) == 1.0
    assert r2(y, np.full(3, 2.0)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        rmse(y, y[:2])
    with pytest.raises(ValueError):
        mae(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        r2(y, np.array([1.0, np.nan, 3.0]))


# ---------------------------------------------------------------------------
# Preprocessor (memakai data Kaggle asli)
# ---------------------------------------------------------------------------

pytestmark_data = pytest.mark.skipif(
    not (DATA / "train.csv").exists(), reason="data/train.csv belum ada"
)


@pytest.fixture(scope="module")
def frames():
    tr = pd.read_csv(DATA / "train.csv", dtype={"id": str})
    te = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    idx = np.random.default_rng(42).permutation(len(tr))
    return tr.iloc[idx[2000:]].reset_index(drop=True), tr.iloc[idx[:2000]].reset_index(drop=True), te


@pytestmark_data
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(use_position_interaction=False, position_imputer="unknown"),
        dict(use_log=False, clip_outliers=True, drop_corr_threshold=0.95),
        dict(use_position_interaction=False, pca_variance=0.95),
    ],
)
def test_kontrak_transform(frames, kwargs):
    tr, va, te = frames
    p = RegressionPreprocessor(**kwargs).fit(tr)
    for df in (tr, va, te):
        X = p.transform(df)
        assert X.dtype == np.float64 and X.ndim == 2
        assert X.shape[0] == len(df)                       # tidak ada baris dibuang
        assert X.shape[1] == len(p.get_feature_names())
        assert np.isfinite(X).all()                        # tanpa NaN
    names = p.get_feature_names()
    assert "id" not in names and "target" not in names


@pytestmark_data
def test_statistik_hanya_dari_train(frames):
    tr, va, te = frames
    p = RegressionPreprocessor().fit(tr)
    Xv1 = p.transform(va)
    p.transform(te)                                        # transform tidak boleh mengubah state
    np.testing.assert_array_equal(Xv1, p.transform(va))
    # Kolom kontinu train terstandarisasi (mean≈0, std≈1) memakai statistik train.
    Xt = p.transform(tr)
    j = p.get_feature_names().index("reaksi")
    assert abs(Xt[:, j].mean()) < 1e-6 and abs(Xt[:, j].std() - 1.0) < 1e-2


@pytestmark_data
def test_kategori_baru_jadi_vektor_nol(frames):
    tr, va, _ = frames
    p = RegressionPreprocessor(use_position_interaction=False, position_imputer="unknown").fit(tr)
    df = va.head(5).copy()
    df["posisi_utama"] = "Libero"                          # tidak ada di train
    df["tipe_badan"] = "Atletis (170-185)"
    X = p.transform(df)
    names = p.get_feature_names()
    kolom_posisi = [i for i, c in enumerate(names) if c in set(tr["posisi_utama"].dropna())]
    kolom_bentuk = [i for i, c in enumerate(names) if c.startswith("bentuk_badan_")]
    assert kolom_posisi and kolom_bentuk
    assert np.all(X[:, kolom_posisi] == 0.0) and np.all(X[:, kolom_bentuk] == 0.0)


@pytestmark_data
def test_save_load_preprocessor(tmp_path, frames):
    tr, va, _ = frames
    p = RegressionPreprocessor().fit(tr)
    p.save(tmp_path / "prep.pkl")
    q = RegressionPreprocessor.load(tmp_path / "prep.pkl")
    np.testing.assert_array_equal(p.transform(va), q.transform(va))
    assert p.get_feature_names() == q.get_feature_names()


@pytestmark_data
def test_imputasi_kiper_per_kelompok(frames):
    tr, va, _ = frames
    from src.preprocessing.transformation import COLS_KIPER, fit_imputer, apply_imputer, kelompok_kiper
    # Aturan kelompok cocok dengan label Kiper di train.
    g = kelompok_kiper(tr)
    label = tr["posisi_utama"].eq("Kiper").to_numpy()
    assert np.all(g[label]) and not np.any(g[tr["posisi_utama"].notna().to_numpy() & ~label])
    # Kiper dengan kiper_refleks hilang diisi median kiper (±65), bukan median gabungan (±11).
    params = fit_imputer(tr, per_kelompok_kiper=True)
    df = va[va["posisi_utama"].eq("Kiper")].head(3).copy()
    df["kiper_refleks"] = np.nan
    isi = apply_imputer(df, params)["kiper_refleks"]
    med_k, med_nk = params["medians_kiper"]["kiper_refleks"]
    assert med_k > 50 > med_nk
    assert np.all(isi == med_k)
    # Tanpa opsi: median gabungan.
    isi2 = apply_imputer(df, fit_imputer(tr))["kiper_refleks"]
    assert np.all(isi2 < 20)
    assert set(COLS_KIPER) <= set(params["medians_kiper"])
