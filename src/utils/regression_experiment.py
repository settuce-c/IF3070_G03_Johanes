"""
Utilitas eksperimen regresi: k-fold CV, pembuat model scratch/sklearn, ringkasan, dan plot.

Dipakai oleh ``src/run_experiments_regression.py`` dan notebook regresi.
File ini BUKAN algoritma from scratch, jadi scikit-learn boleh dipakai di sini
(KFold dan model pembanding LinearRegression/Ridge/Lasso).

Referensi:
- Materi09: train/validation set dan grid search hiperparameter.
- [LUAR SLIDE] k-fold cross-validation (slide hanya menyebut split latih/uji/validasi).
  Sumber: James et al. (2021) "An Introduction to Statistical Learning", Bab 5.1.3.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold

from src.models.linear_regression import LinearRegressionScratch
from src.preprocessing.regression_preprocessor import RegressionPreprocessor
from src.utils.regression_metrics import mae, r2, rmse

SEED = 42
N_FOLDS = 5
# Learning rate dibatasi 0,99/L agar GD tidak divergen (bound 1/L, SPEC §3).
LR_SAFETY = 0.99


# ---------------------------------------------------------------------------
# Fold
# ---------------------------------------------------------------------------

def kfold_splits(n: int, k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Indeks (train, val) untuk k-fold, shuffle=True, random_state=seed (SPEC §6)."""
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n)))


@dataclass
class Fold:
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_va: np.ndarray
    y_va: np.ndarray
    idx_va: np.ndarray
    feature_names: list[str]
    L: float = field(default=0.0)   # λ_max(XᵀX/n) pada X_tr, untuk batas learning rate


def build_folds(train_df: pd.DataFrame, prep_kwargs: dict, splits) -> list[Fold]:
    """
    Fit ulang RegressionPreprocessor di SETIAP fold (hanya pada bagian train fold),
    lalu transform bagian validasi. Tidak ada statistik validasi yang bocor.
    """
    folds = []
    for tr_idx, va_idx in splits:
        df_tr = train_df.iloc[tr_idx]
        df_va = train_df.iloc[va_idx]
        prep = RegressionPreprocessor(**prep_kwargs).fit(df_tr)
        X_tr = prep.transform(df_tr)
        X_va = prep.transform(df_va)
        L = float(np.linalg.eigvalsh(X_tr.T @ X_tr / X_tr.shape[0])[-1])
        folds.append(Fold(
            X_tr, df_tr["target"].to_numpy(np.float64),
            X_va, df_va["target"].to_numpy(np.float64),
            np.asarray(va_idx), prep.get_feature_names(), L,
        ))
    return folds


# ---------------------------------------------------------------------------
# Pembuat model
# ---------------------------------------------------------------------------

def resolve_lr(cfg: dict, L: float) -> float:
    """learning_rate = min(cfg, 0,99/L). 'auto' berarti langsung 0,99/L."""
    batas = LR_SAFETY / L
    lr = cfg.get("learning_rate", "auto")
    return batas if lr == "auto" else min(float(lr), batas)


def make_scratch(cfg: dict, fold: Fold) -> LinearRegressionScratch:
    kw = dict(cfg)
    if kw.get("solver", "gd") != "normal":
        kw["learning_rate"] = resolve_lr(kw, fold.L)
    else:
        kw.pop("learning_rate", None)
    return LinearRegressionScratch(**kw)


def make_sklearn(cfg: dict, n: int):
    """Pemetaan SPEC §3: none→LinearRegression, l2→Ridge(n·lam), l1→Lasso(lam)."""
    pen = cfg.get("penalty", "none")
    lam = float(cfg.get("lam", 0.0))
    if pen == "none" or lam == 0.0:
        return LinearRegression()
    if pen == "l2":
        return Ridge(alpha=n * lam)
    # precompute=True: coordinate descent memakai matriks Gram XᵀX (d=476 << n),
    # jauh lebih cepat untuk fitur yang sangat berkorelasi.
    return Lasso(alpha=lam, max_iter=200_000, tol=1e-8, precompute=True)


# ---------------------------------------------------------------------------
# Evaluasi CV
# ---------------------------------------------------------------------------

def evaluate(folds: list[Fold], factory, n_total: int, label: dict | None = None):
    """
    Melatih ``factory(fold)`` di tiap fold dan mengukur MAE, RMSE, R² pada fold validasi.

    Returns
    -------
    rows : list[dict]   satu baris per fold
    oof  : np.ndarray   prediksi out-of-fold (panjang n_total)
    models : list       model hasil fit per fold
    """
    rows, models = [], []
    oof = np.full(n_total, np.nan)
    for i, f in enumerate(folds):
        model = factory(f)
        t0 = time.perf_counter()
        model.fit(f.X_tr, f.y_tr)
        dt = time.perf_counter() - t0
        p = model.predict(f.X_va)
        oof[f.idx_va] = p
        coef = np.asarray(getattr(model, "coef_", np.array([])))
        rows.append({
            **(label or {}),
            "fold": i,
            "mae": mae(f.y_va, p),
            "rmse": rmse(f.y_va, p),
            "r2": r2(f.y_va, p),
            "fit_detik": dt,
            "n_iter": getattr(model, "n_iter_", np.nan),
            "learning_rate": getattr(model, "learning_rate", np.nan),
            "n_koef_nol": int(np.sum(coef == 0.0)) if coef.size else np.nan,
            "n_fitur": f.X_tr.shape[1],
        })
        models.append(model)
    return rows, oof, models


def summarize(df_rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Rata-rata dan simpangan baku antar-fold untuk tiap konfigurasi."""
    agg = df_rows.groupby(keys, dropna=False, sort=False).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        fit_detik=("fit_detik", "mean"), n_iter=("n_iter", "mean"),
        n_koef_nol=("n_koef_nol", "mean"), n_fitur=("n_fitur", "mean"),
    ).reset_index()
    return agg


# ---------------------------------------------------------------------------
# Plot (matplotlib, PNG statis untuk laporan)
# ---------------------------------------------------------------------------

# Palet referensi (light) dari panduan dataviz: urutan kategorikal tetap.
PALET = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, BASE, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def gaya_plot():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.prop_cycle": mpl.cycler(color=PALET), "lines.linewidth": 2,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def plot_pred_vs_actual(y, p, ax, judul):
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    ax.scatter(y, p, s=8, alpha=0.35, color=PALET[0], edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle="--", label="y = ŷ")
    ax.set_xlabel("Rating aktual")
    ax.set_ylabel("Rating prediksi")
    ax.set_title(judul)
    ax.legend(loc="upper left")


def plot_residual(y, p, ax, judul):
    res = y - p
    ax.scatter(p, res, s=8, alpha=0.35, color=PALET[0], edgecolors="none")
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xlabel("Rating prediksi")
    ax.set_ylabel("Residu (aktual − prediksi)")
    ax.set_title(judul)
