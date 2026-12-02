"""
Verifikasi LinearRegressionScratch terhadap SPEC_REGRESI §3 dan scikit-learn.

scikit-learn hanya dipakai di sini sebagai pembanding (tidak diimpor di src/models).
Jalankan dari root repo:  python -m pytest tests -q
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from src.models.linear_regression import LinearRegressionScratch as LR


# ---------------------------------------------------------------------------
# Data sintetis (terstandarisasi, kondisi baik) agar GD bisa konvergen cepat
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n, d = 400, 8
    X = rng.normal(size=(n, d))
    X = (X - X.mean(0)) / X.std(0)
    w_true = np.array([3.0, -2.0, 0.0, 0.0, 1.5, 0.0, 0.5, 0.0])
    y = 65.0 + X @ w_true + rng.normal(scale=0.5, size=n)
    return X, y


def _lr_aman(X):
    """learning rate = 0,9 / L, L = λ_max(XᵀX/n)."""
    L = np.linalg.eigvalsh(X.T @ X / X.shape[0])[-1]
    return 0.9 / L


# ---------------------------------------------------------------------------
# Validasi parameter dan input (SPEC §3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(solver="sgd"),
        dict(penalty="elastic"),
        dict(lam=-1.0),
        dict(learning_rate=0.0),
        dict(learning_rate=-0.1),
        dict(solver="normal", penalty="l1"),
    ],
)
def test_parameter_tidak_valid(kwargs):
    with pytest.raises(ValueError):
        LR(**kwargs)


def test_input_tidak_valid(data):
    X, y = data
    with pytest.raises(ValueError):
        LR().fit(X[:, 0], y)                     # X 1D
    Xn = X.copy(); Xn[0, 0] = np.nan
    with pytest.raises(ValueError):
        LR().fit(Xn, y)                          # NaN di X
    yn = y.copy(); yn[3] = np.nan
    with pytest.raises(ValueError):
        LR().fit(X, yn)                          # NaN di y
    with pytest.raises(ValueError):
        LR().fit(X, y[:-1])                      # panjang beda
    with pytest.raises(RuntimeError):
        LR().predict(X)                          # belum fit
    m = LR(solver="normal").fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :3])                      # jumlah kolom beda


# ---------------------------------------------------------------------------
# Kesetaraan dengan scikit-learn
# ---------------------------------------------------------------------------

def test_normal_none_sama_dengan_linearregression(data):
    X, y = data
    m = LR(solver="normal").fit(X, y)
    sk = LinearRegression().fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-10)
    assert m.intercept_ == pytest.approx(sk.intercept_, abs=1e-10)


@pytest.mark.parametrize("lam", [1e-3, 1e-1, 1.0])
def test_normal_l2_sama_dengan_ridge(data, lam):
    X, y = data
    n = X.shape[0]
    m = LR(solver="normal", penalty="l2", lam=lam).fit(X, y)
    sk = Ridge(alpha=n * lam).fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-10)
    assert m.intercept_ == pytest.approx(sk.intercept_, abs=1e-10)


def test_gd_none_konvergen_ke_linearregression(data):
    X, y = data
    m = LR(solver="gd", learning_rate=_lr_aman(X), n_epochs=5000, tol=1e-14).fit(X, y)
    sk = LinearRegression().fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-5)
    assert m.intercept_ == pytest.approx(sk.intercept_, abs=1e-5)


@pytest.mark.parametrize("lam", [1e-3, 1e-1])
def test_gd_l2_konvergen_ke_ridge(data, lam):
    X, y = data
    n = X.shape[0]
    m = LR(solver="gd", penalty="l2", lam=lam, learning_rate=_lr_aman(X),
           n_epochs=5000, tol=1e-14).fit(X, y)
    sk = Ridge(alpha=n * lam).fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-5)


@pytest.mark.parametrize("lam", [1e-2, 0.3])
def test_gd_l1_konvergen_ke_lasso(data, lam):
    X, y = data
    m = LR(solver="gd", penalty="l1", lam=lam, learning_rate=_lr_aman(X),
           n_epochs=5000, tol=1e-14).fit(X, y)
    sk = Lasso(alpha=lam, tol=1e-12, max_iter=100_000).fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-5)
    # Pola koefisien nol (sparsity) sama.
    np.testing.assert_array_equal(m.coef_ == 0.0, np.abs(sk.coef_) < 1e-12)


def test_l1_menghasilkan_koefisien_nol(data):
    X, y = data
    m = LR(solver="gd", penalty="l1", lam=0.3, learning_rate=_lr_aman(X),
           n_epochs=3000).fit(X, y)
    # Fitur dengan bobot asli 0 harus tepat nol (soft-thresholding).
    assert np.all(m.coef_[[2, 3, 5, 7]] == 0.0)


def test_minibatch_dekat_ridge_dan_deterministik(data):
    X, y = data
    n = X.shape[0]
    kw = dict(solver="minibatch", penalty="l2", lam=1e-2, batch_size=32,
              learning_rate=0.01, n_epochs=300, random_state=42)
    a = LR(**kw).fit(X, y)
    b = LR(**kw).fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)          # seed sama → hasil identik
    sk = Ridge(alpha=n * 1e-2).fit(X, y)
    np.testing.assert_allclose(a.coef_, sk.coef_, atol=0.05)  # SGD: dekat, tidak persis
    c = LR(**{**kw, "random_state": 7}).fit(X, y)
    assert not np.array_equal(a.coef_, c.coef_)               # seed beda → urutan beda


def test_minibatch_tanpa_batch_size_sama_dengan_gd(data):
    X, y = data
    lr = _lr_aman(X)
    a = LR(solver="gd", learning_rate=lr, n_epochs=200).fit(X, y)
    b = LR(solver="minibatch", batch_size=None, learning_rate=lr, n_epochs=200).fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)


# ---------------------------------------------------------------------------
# Sifat objektif dan pelatihan
# ---------------------------------------------------------------------------

def test_bias_tidak_dipenalti(data):
    X, y = data
    for m in (LR(solver="normal", penalty="l2", lam=1e6),
              LR(solver="gd", penalty="l1", lam=1e3, learning_rate=_lr_aman(X), n_epochs=50)):
        m.fit(X, y)
        assert np.abs(m.coef_).max() < 1e-4
        assert m.intercept_ == pytest.approx(y.mean(), abs=1e-4)


def test_inisialisasi_dan_loss_history(data):
    X, y = data
    m = LR(solver="gd", learning_rate=_lr_aman(X), n_epochs=1, tol=0.0).fit(X, y)
    # Satu epoch dari w=0, b=mean(y): b tidak berubah karena mean residu = 0.
    assert m.intercept_ == pytest.approx(y.mean())
    m = LR(solver="gd", penalty="l2", lam=0.1, learning_rate=_lr_aman(X),
           n_epochs=500, tol=0.0).fit(X, y)
    h = np.array(m.loss_history_)
    assert len(h) == m.n_iter_ == 500
    assert np.all(np.diff(h) <= 1e-12)        # GD dengan lr ≤ 1/L → J monoton turun
    # loss_history_ mencakup suku penalti.
    J = 0.5 * np.mean((y - X @ m.coef_ - m.intercept_) ** 2) + 0.05 * m.coef_ @ m.coef_
    assert h[-1] == pytest.approx(J)


def test_berhenti_dini(data):
    X, y = data
    m = LR(solver="gd", learning_rate=_lr_aman(X), n_epochs=10_000, tol=1e-6).fit(X, y)
    assert m.n_iter_ < 10_000
    h = m.loss_history_
    assert abs(h[-2] - h[-1]) < 1e-6


def test_peringatan_learning_rate(data):
    X, y = data
    L = np.linalg.eigvalsh(X.T @ X / X.shape[0])[-1]
    with pytest.warns(UserWarning):
        LR(solver="gd", learning_rate=1.5 / L, n_epochs=5).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LR(solver="gd", learning_rate=0.9 / L, n_epochs=5).fit(X, y)


def test_divergen_melempar_error(data):
    X, y = data
    L = np.linalg.eigvalsh(X.T @ X / X.shape[0])[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(FloatingPointError):
            LR(solver="gd", learning_rate=5.0 / L, n_epochs=5000).fit(X, y)


def test_output_predict(data):
    X, y = data
    p = LR(solver="normal").fit(X, y).predict(X)
    assert p.ndim == 1 and p.dtype == np.float64 and p.shape[0] == X.shape[0]


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(solver="normal", penalty="l2", lam=0.1),
        dict(solver="gd", penalty="l1", lam=0.01, learning_rate=0.1, n_epochs=50),
        dict(solver="minibatch", batch_size=64, learning_rate=0.01, n_epochs=5),
    ],
)
def test_save_load(tmp_path, data, kwargs):
    X, y = data
    m = LR(**kwargs).fit(X, y)
    path = tmp_path / "model.npz"
    m.save(path)
    m2 = LR.load(path)
    np.testing.assert_array_equal(m.predict(X), m2.predict(X))
    assert m2.get_params() == m.get_params()
    assert m2.loss_history_ == m.loss_history_ and m2.n_iter_ == m.n_iter_
