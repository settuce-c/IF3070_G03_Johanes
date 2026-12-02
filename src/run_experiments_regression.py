"""
Runner eksperimen dan validasi regresi rating pemain (SPEC_REGRESI §6).

Setiap bagian (part) menulis CSV sendiri ke output/regresi/ sehingga bisa dijalankan
terpisah atau paralel, lalu ``report`` merangkum semuanya menjadi tabel dan plot.

Contoh (dari root repo):
    python src/run_experiments_regression.py --part all
    python src/run_experiments_regression.py --part verify_normal grid_l2 ablation
    python src/run_experiments_regression.py --part final
    python src/run_experiments_regression.py --part report
    python src/run_experiments_regression.py --part all --quick     # uji cepat

Bagian:
    verify_normal  normal equation (none, L2) vs LinearRegression / Ridge
    verify_gd_none GD full batch tanpa penalti vs LinearRegression
    verify_gd_l2   GD full batch L2 vs Ridge(alpha = n·lam)
    verify_gd_l1   GD proximal L1 vs Lasso(alpha = lam)
    grid_l2        lam untuk L2 (normal equation, exact)
    grid_l1        lam untuk L1 (GD proximal) + jumlah koefisien nol
    grid_lr        learning rate GD (0,01 vs 0,99/L)
    minibatch      ukuran batch {64, 256, 1024}
    ablation       ablasi preprocessing (a)–(f)
    final          fit pada seluruh train, save/load, submission Kaggle
    report         tabel ringkasan dan plot
"""

from __future__ import annotations

import os

# Batasi thread BLAS SEBELUM NumPy diimpor. Di CPU multi-core, OpenBLAS dengan semua
# thread justru jauh lebih lambat (lstsq 15 s → 0,4 s dengan 4 thread). Jumlah thread
# yang tetap juga menjaga hasil floating-point tetap sama tiap run (reproducible).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.linear_regression import LinearRegressionScratch  # noqa: E402
from src.preprocessing.regression_preprocessor import RegressionPreprocessor  # noqa: E402
from src.utils import regression_experiment as rx  # noqa: E402
from src.utils.regression_metrics import mae, r2, rmse  # noqa: E402

warnings.filterwarnings("ignore", message="DataFrame is highly fragmented")

DATA_DIR = ROOT / "data" / "regresi"
OUT = ROOT / "output" / "regresi"

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

# Preprocessing default (dipakai semua eksperimen kecuali ablasi).
PREP_DEFAULT: dict = dict(
    use_log=True,
    impute_kiper_per_group=True,
    use_position_interaction=True,
    position_imputer="knn",
    clip_outliers=False,
    drop_corr_threshold=None,
    drop_low_variance=True,
    pca_variance=None,
)

# Model final untuk Kaggle: dilatih dengan gradient descent (spesifikasi tugas: "Pelatihan
# menggunakan gradient descent"; normal equation hanya pembanding).
# Pemilihan (5-fold CV, lihat output/regresi/ringkasan.md), preprocessing default
# (imputasi kiper_* per kelompok):
#   - normal equation (exact, acuan)              RMSE 0,4522
#   - GD full batch, lr 0,99/L, 30k epoch         RMSE 0,4583  ← dipilih, epoch diperpanjang
#   - minibatch 256, 2k epoch                     RMSE 0,4738  (mendatar: noise lr konstan)
#   - clip_outliers + L2 (normal)                 RMSE 0,4572–0,4604, tidak lebih baik lagi
# Tanpa penalti: grid_l2 menunjukkan lam ≤ 1e-4 tidak berbeda nyata dari 0.
FINAL_PREP: dict = dict(PREP_DEFAULT)
FINAL_MODEL: dict = dict(solver="gd", penalty="none", lam=0.0,
                         learning_rate="auto", n_epochs=100_000, tol=1e-10)

EPOCHS_GD = 30_000          # verifikasi GD (cukup dekat ke solusi exact, lihat laporan)
EPOCHS_GRID = 10_000        # grid L1 dan learning rate (lebih murah)
EPOCHS_MB = 1_000           # minibatch

QUICK = False               # diubah oleh --quick


def _epochs(n: int) -> int:
    return max(200, n // 20) if QUICK else n


# ---------------------------------------------------------------------------
# Data dan fold (di-cache per konfigurasi preprocessing)
# ---------------------------------------------------------------------------

_FOLD_CACHE: dict[str, list[rx.Fold]] = {}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str})
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"id": str})
    return train, test


def get_folds(train: pd.DataFrame, prep_kwargs: dict) -> list[rx.Fold]:
    key = json.dumps(prep_kwargs, sort_keys=True)
    if key not in _FOLD_CACHE:
        t0 = time.perf_counter()
        _FOLD_CACHE[key] = rx.build_folds(train, prep_kwargs, rx.kfold_splits(len(train)))
        print(f"  [fold] preprocessing {prep_kwargs} → {_FOLD_CACHE[key][0].X_tr.shape[1]} fitur "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)
    return _FOLD_CACHE[key]


def _cfg_label(cfg: dict) -> str:
    bagian = [cfg.get("solver", "gd"), cfg.get("penalty", "none")]
    if cfg.get("penalty", "none") != "none":
        bagian.append(f"lam={cfg['lam']:g}")
    if cfg.get("batch_size"):
        bagian.append(f"bs={cfg['batch_size']}")
    lr = cfg.get("learning_rate")
    if cfg.get("solver", "gd") != "normal" and lr is not None:
        bagian.append(f"lr={lr if lr == 'auto' else f'{lr:g}'}")
    return " ".join(bagian)


def run_scratch(train, cfg, prep=None, extra=None, simpan_loss=None):
    folds = get_folds(train, prep or PREP_DEFAULT)
    label = {"implementasi": "scratch", "konfigurasi": _cfg_label(cfg), **(extra or {})}
    t0 = time.perf_counter()
    rows, oof, models = rx.evaluate(folds, lambda f: rx.make_scratch(cfg, f), len(train), label)
    print(f"  scratch  {label['konfigurasi']:<32} RMSE {np.mean([r['rmse'] for r in rows]):.4f} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    if simpan_loss is not None:
        simpan_loss[label["konfigurasi"]] = np.asarray(models[0].loss_history_)
    return rows, oof, models


def run_sklearn(train, cfg, prep=None, extra=None):
    folds = get_folds(train, prep or PREP_DEFAULT)
    nama = type(rx.make_sklearn(cfg, 1)).__name__
    label = {"implementasi": "scikit-learn", "konfigurasi": _cfg_label(cfg), "pembanding": nama,
             **(extra or {})}
    rows, oof, models = rx.evaluate(folds, lambda f: rx.make_sklearn(cfg, f.X_tr.shape[0]),
                                    len(train), label)
    print(f"  sklearn  {nama:<32} RMSE {np.mean([r['rmse'] for r in rows]):.4f}", flush=True)
    return rows, oof, models


def _simpan(df: pd.DataFrame, nama: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / nama, index=False)
    print(f"  → {OUT.relative_to(ROOT) / nama}", flush=True)


# ---------------------------------------------------------------------------
# Bagian eksperimen
# ---------------------------------------------------------------------------

def _verify(train, cfgs, nama, simpan_oof=False):
    semua, losses = [], {}
    for cfg in cfgs:
        rs, oof_s, ms = run_scratch(train, cfg, simpan_loss=losses)
        rk, oof_k, mk = run_sklearn(train, cfg)
        # Selisih koefisien dan prediksi scratch vs sklearn per fold.
        for r, a, b, f in zip(rs, ms, mk, get_folds(train, PREP_DEFAULT)):
            r["maks_selisih_koef"] = float(np.max(np.abs(a.coef_ - b.coef_)))
            r["maks_selisih_pred"] = float(np.max(np.abs(a.predict(f.X_va) - b.predict(f.X_va))))
        semua += rs + rk
        if simpan_oof:
            tag = _cfg_label(cfg).replace(" ", "_").replace("=", "")
            np.save(OUT / f"oof_scratch_{tag}.npy", oof_s)
            np.save(OUT / f"oof_sklearn_{tag}.npy", oof_k)
    _simpan(pd.DataFrame(semua), nama)
    if losses:
        np.savez(OUT / nama.replace(".csv", "_loss.npz"), **losses)


def part_verify_normal(train, _test):
    _verify(train, [dict(solver="normal", penalty="none"),
                    dict(solver="normal", penalty="l2", lam=1e-4),
                    dict(solver="normal", penalty="l2", lam=1e-3)],
            "cv_verify_normal.csv", simpan_oof=True)


def part_verify_gd_none(train, _test):
    _verify(train, [dict(solver="gd", penalty="none", learning_rate="auto",
                         n_epochs=_epochs(EPOCHS_GD), tol=1e-10)],
            "cv_verify_gd_none.csv", simpan_oof=True)


def part_verify_gd_l2(train, _test):
    _verify(train, [dict(solver="gd", penalty="l2", lam=1e-4, learning_rate="auto",
                         n_epochs=_epochs(EPOCHS_GD), tol=1e-10)],
            "cv_verify_gd_l2.csv")


def part_verify_gd_l1(train, _test):
    _verify(train, [dict(solver="gd", penalty="l1", lam=1e-3, learning_rate="auto",
                         n_epochs=_epochs(EPOCHS_GD), tol=1e-10)],
            "cv_verify_gd_l1.csv")


def part_grid_l2(train, _test):
    """Grid lam L2 dengan normal equation (exact): yang dicari lam terbaik, bukan konvergensi."""
    semua = []
    for prep_nama, prep in [("default", PREP_DEFAULT), ("clip_outliers", dict(PREP_DEFAULT, clip_outliers=True))]:
        for lam in [0.0, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
            cfg = dict(solver="normal", penalty="l2" if lam > 0 else "none", lam=lam)
            rows, _, _ = run_scratch(train, cfg, prep=prep, extra={"prep": prep_nama, "lam": lam})
            semua += rows
    _simpan(pd.DataFrame(semua), "cv_grid_l2.csv")


def part_grid_l1(train, _test):
    semua, losses = [], {}
    for lam in [1e-4, 1e-3, 1e-2, 1e-1]:
        cfg = dict(solver="gd", penalty="l1", lam=lam, learning_rate="auto",
                   n_epochs=_epochs(EPOCHS_GRID), tol=1e-10)
        rows, _, _ = run_scratch(train, cfg, extra={"lam": lam}, simpan_loss=losses)
        semua += rows
    _simpan(pd.DataFrame(semua), "cv_grid_l1.csv")
    np.savez(OUT / "cv_grid_l1_loss.npz", **losses)


def part_grid_lr(train, _test):
    semua, losses = [], {}
    # lr 0,03 dan 0,05 > 1/L (≈0,018) sehingga dipotong ke 0,99/L, identik dengan "auto".
    for lr in [0.01, "auto"]:
        cfg = dict(solver="gd", penalty="none", learning_rate=lr,
                   n_epochs=_epochs(EPOCHS_GRID), tol=1e-10)
        rows, _, _ = run_scratch(train, cfg, extra={"lr_grid": str(lr)}, simpan_loss=losses)
        semua += rows
    _simpan(pd.DataFrame(semua), "cv_grid_lr.csv")
    np.savez(OUT / "cv_grid_lr_loss.npz", **losses)


def part_minibatch(train, _test):
    semua, losses = [], {}
    for bs in [64, 256, 1024]:
        cfg = dict(solver="minibatch", penalty="none", batch_size=bs, learning_rate="auto",
                   n_epochs=_epochs(EPOCHS_MB), tol=1e-10, random_state=rx.SEED)
        rows, _, _ = run_scratch(train, cfg, extra={"batch_size": bs}, simpan_loss=losses)
        semua += rows
    _simpan(pd.DataFrame(semua), "cv_minibatch.csv")
    np.savez(OUT / "cv_minibatch_loss.npz", **losses)


ABLASI = [
    ("a", "tanpa log, tanpa interaksi, median kiper gabungan",
     dict(PREP_DEFAULT, use_log=False, use_position_interaction=False, impute_kiper_per_group=False)),
    ("b", "+ log1p", dict(PREP_DEFAULT, use_position_interaction=False, impute_kiper_per_group=False)),
    ("b'", "+ interaksi posisi×skill", dict(PREP_DEFAULT, impute_kiper_per_group=False)),
    ("c", "+ imputasi kiper_* per kelompok (default)", dict(PREP_DEFAULT)),
    ("c'", "(c) dengan posisi kosong = vektor nol", dict(PREP_DEFAULT, position_imputer="unknown")),
    ("d", "(c) + drop_corr_threshold=0,95", dict(PREP_DEFAULT, drop_corr_threshold=0.95)),
    ("e", "(c) + PCA 99% varians", dict(PREP_DEFAULT, pca_variance=0.99)),
    ("f", "(c) + clip_outliers", dict(PREP_DEFAULT, clip_outliers=True)),
]


def part_ablation(train, _test):
    """Ablasi preprocessing memakai normal equation (solusi exact, sama dengan titik konvergensi GD)."""
    semua = []
    for kode, ket, prep in ABLASI:
        for cfg in [dict(solver="normal", penalty="none"), dict(solver="normal", penalty="l2", lam=1e-4)]:
            rows, _, _ = run_scratch(train, cfg, prep=prep, extra={"ablasi": kode, "keterangan": ket})
            semua += rows
        _FOLD_CACHE.clear()     # hemat memori
    _simpan(pd.DataFrame(semua), "cv_ablation.csv")




def part_candidates(train, _test):
    """
    Kandidat solver untuk model final pada FINAL_PREP. Normal equation sebagai acuan
    optimum; GD full batch 30k epoch ada di verify_gd_none (preprocessing sama).
    """
    semua, losses = [], {}
    kandidat = [
        dict(solver="normal", penalty="none"),
        dict(solver="minibatch", penalty="none", batch_size=256, learning_rate="auto",
             n_epochs=_epochs(2_000), tol=1e-10, random_state=rx.SEED),
    ]
    for cfg in kandidat:
        rows, oof, _ = run_scratch(train, cfg, prep=FINAL_PREP, extra={"prep": "final"},
                                   simpan_loss=losses)
        semua += rows
        np.save(OUT / f"oof_kandidat_{cfg['solver']}.npy", oof)
    _simpan(pd.DataFrame(semua), "cv_candidates.csv")
    np.savez(OUT / "cv_candidates_loss.npz", **losses)


def part_final(train, test):
    """Fit preprocessor + model pada SELURUH train, save/load, lalu buat submission."""
    t0 = time.perf_counter()
    prep = RegressionPreprocessor(**FINAL_PREP).fit(train)
    X = prep.transform(train)
    X_test = prep.transform(test)
    y = train["target"].to_numpy(np.float64)
    lo, hi = float(y.min()), float(y.max())
    L = float(np.linalg.eigvalsh(X.T @ X / X.shape[0])[-1])
    fold_semu = rx.Fold(X, y, X, y, np.arange(len(y)), prep.get_feature_names(), L)

    cfg = dict(FINAL_MODEL, n_epochs=_epochs(FINAL_MODEL["n_epochs"]))
    model = rx.make_scratch(cfg, fold_semu).fit(X, y)
    print(f"  final GD: {_cfg_label(cfg)}, lr={model.learning_rate:.5f}, epoch={model.n_iter_}, "
          f"J akhir={model.loss_history_[-1]:.5f}, RMSE train={rmse(y, model.predict(X)):.4f} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)

    # Save → load → prediksi dari objek hasil load (membuktikan model bisa dipakai ulang).
    OUT.mkdir(parents=True, exist_ok=True)
    model.save(OUT / "model_final_gd.npz")
    prep.save(OUT / "preprocessor_final.pkl")
    model2 = LinearRegressionScratch.load(OUT / "model_final_gd.npz")
    prep2 = RegressionPreprocessor.load(OUT / "preprocessor_final.pkl")
    pred = model2.predict(prep2.transform(test))
    assert np.array_equal(pred, model.predict(X_test)), "hasil load berbeda"

    # Pembanding normal equation (solusi exact) — bukan submission utama.
    normal = LinearRegressionScratch(solver="normal", penalty=cfg["penalty"], lam=cfg["lam"]).fit(X, y)
    pred_normal = normal.predict(X_test)

    np.save(OUT / "final_loss_history.npy", np.asarray(model.loss_history_))
    pd.DataFrame({"fitur": prep.get_feature_names(), "koef": model.coef_}).to_csv(
        OUT / "final_koefisien.csv", index=False)

    for nama, p in [("submission_gd.csv", pred), ("submission_normal.csv", pred_normal)]:
        sub = pd.DataFrame({"id": test["id"].astype(str), "target": np.clip(p, lo, hi)})
        _cek_submission(sub, test)
        sub.to_csv(OUT / nama, index=False)
        print(f"  → {OUT.relative_to(ROOT) / nama}  (clip ke [{lo:g}, {hi:g}]: "
              f"{int(np.sum((p < lo) | (p > hi)))} baris)", flush=True)
    print(f"  selisih GD vs normal di test: RMSE {rmse(pred_normal, pred):.4f}, "
          f"maks {np.max(np.abs(pred_normal - pred)):.3f}", flush=True)


def _cek_submission(sub: pd.DataFrame, test: pd.DataFrame) -> None:
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": str})
    assert list(sub.columns) == ["id", "target"]
    assert len(sub) == len(test) == len(sample)
    assert sub["id"].tolist() == test["id"].astype(str).tolist()
    assert sub["id"].is_unique and set(sub["id"]) == set(sample["id"])
    assert np.isfinite(sub["target"]).all()


# ---------------------------------------------------------------------------
# Laporan: tabel ringkasan dan plot
# ---------------------------------------------------------------------------

def _baca(nama):
    p = OUT / nama
    return pd.read_csv(p) if p.exists() else None


def part_report(train, _test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rx.gaya_plot()
    y = train["target"].to_numpy(np.float64)
    md = ["# Ringkasan eksperimen regresi\n",
          f"5-fold KFold (shuffle, seed {rx.SEED}); preprocessor di-fit ulang di setiap fold. "
          "Nilai = rata-rata ± simpangan baku antar-fold.\n"]

    def tabel(df, keys, judul):
        s = rx.summarize(df, keys)
        md.append(f"\n## {judul}\n")
        md.append(s.round(4).to_markdown(index=False))
        md.append("\n")
        return s

    # 1. Verifikasi scratch vs scikit-learn
    ver = [d for d in (_baca(f) for f in ["cv_verify_normal.csv", "cv_verify_gd_none.csv",
                                          "cv_verify_gd_l2.csv", "cv_verify_gd_l1.csv"]) if d is not None]
    if ver:
        v = pd.concat(ver, ignore_index=True)
        v["pembanding"] = v.get("pembanding", pd.Series(dtype=str)).fillna("")
        s = tabel(v, ["konfigurasi", "implementasi"], "Verifikasi: scratch vs scikit-learn")
        sel = v[v.implementasi == "scratch"].groupby("konfigurasi", sort=False)[
            ["maks_selisih_koef", "maks_selisih_pred"]].max().reset_index()
        md.append("\nSelisih maksimum scratch vs scikit-learn (seluruh fold):\n")
        md.append(sel.to_markdown(index=False, floatfmt=".2e"))
        md.append("\n")

        fig, ax = plt.subplots(figsize=(9, 4))
        konf = list(dict.fromkeys(s["konfigurasi"]))
        xs = np.arange(len(konf))
        for j, impl in enumerate(["scratch", "scikit-learn"]):
            d = s[s.implementasi == impl].set_index("konfigurasi").reindex(konf)
            ax.bar(xs + (j - 0.5) * 0.38, d["rmse_mean"], width=0.36, yerr=d["rmse_std"],
                   color=rx.PALET[j], label=impl, error_kw=dict(ecolor=rx.INK2, lw=1, capsize=3))
        ax.set_xticks(xs, konf, rotation=15, ha="right")
        ax.set_ylabel("RMSE CV (lebih kecil lebih baik)")
        ax.set_title("Scratch vs scikit-learn, RMSE 5-fold")
        ax.set_ylim(0, float((s["rmse_mean"] + s["rmse_std"]).max()) * 1.3)
        ax.legend(loc="upper left", ncol=2)
        fig.savefig(OUT / "plot_verifikasi_rmse.png")
        plt.close(fig)

    # 2. Predicted vs actual dan residual (OOF)
    for tag, judul, berkas in [
            ("gd_none_lrauto", "GD full batch (scratch)", "oof_scratch_gd_none_lrauto.npy"),
            ("normal_none", "Normal equation (scratch)", "oof_scratch_normal_none.npy"),
            ("kandidat_minibatch", "Minibatch GD bs=256 (scratch)", "oof_kandidat_minibatch.npy")]:
        f = OUT / berkas
        if f.exists():
            p = np.load(f)
            fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
            rx.plot_pred_vs_actual(y, p, axs[0], f"Prediksi vs aktual, OOF, {judul}")
            rx.plot_residual(y, p, axs[1], f"Residu, OOF, {judul}")
            fig.savefig(OUT / f"plot_pred_residual_{tag}.png")
            plt.close(fig)
            md.append(f"\nOOF {judul}: RMSE {rmse(y, p):.4f}, MAE {mae(y, p):.4f}, R² {r2(y, p):.5f}; "
                      f"setelah clip [{y.min():g}, {y.max():g}] RMSE {rmse(y, np.clip(p, y.min(), y.max())):.4f}; "
                      f"jika dibulatkan ke bilangan bulat RMSE {rmse(y, np.round(p)):.4f}\n")

    ck = _baca("cv_candidates.csv")
    if ck is not None:
        tabel(ck, ["prep", "konfigurasi"], "Kandidat solver model final")

    # 3. Kurva loss (maks. 8 kurva per plot agar warna tidak berulang)
    grup = {
        "plot_loss_history.png": ("Kurva loss GD full batch (fold 0)",
                                  ["cv_verify_gd_none_loss.npz", "cv_verify_gd_l2_loss.npz",
                                   "cv_verify_gd_l1_loss.npz", "cv_grid_lr_loss.npz"]),
        "plot_loss_minibatch.png": ("Kurva loss minibatch vs full batch (fold 0)",
                                    ["cv_minibatch_loss.npz", "cv_candidates_loss.npz"]),
    }
    for berkas_png, (judul, sumber) in grup.items():
        kurva = {}
        for nama in sumber:
            if (OUT / nama).exists():
                with np.load(OUT / nama) as z:
                    kurva.update({k: z[k] for k in z.files if len(z[k]) > 1})
        if not kurva:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (k, h) in enumerate(list(kurva.items())[:8]):
            ax.plot(np.arange(1, len(h) + 1), h, color=rx.PALET[i], label=k)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("J(w, b) termasuk penalti")
        ax.set_title(judul)
        ax.legend(fontsize=8)
        fig.savefig(OUT / berkas_png)
        plt.close(fig)

    # 4. Grid L2
    g2 = _baca("cv_grid_l2.csv")
    if g2 is not None:
        s = tabel(g2, ["prep", "lam"], "Grid lam L2 (normal equation)")
        fig, ax = plt.subplots(figsize=(7, 4))
        for j, (pn, d) in enumerate(s.groupby("prep", sort=False)):
            ax.errorbar(d["lam"].replace(0, 1e-7), d["rmse_mean"], yerr=d["rmse_std"], marker="o",
                        color=rx.PALET[j], ecolor=rx.INK2, capsize=3, label=f"preprocessing: {pn}")
        ax.legend()
        ax.set_xscale("log")
        ax.set_xlabel("lam (titik paling kiri = 0, tanpa penalti)")
        ax.set_ylabel("RMSE CV")
        ax.set_title("Pengaruh lam L2 terhadap RMSE")
        fig.savefig(OUT / "plot_grid_l2.png")
        plt.close(fig)

    # 5. Grid L1: RMSE dan jumlah koefisien nol
    g1 = _baca("cv_grid_l1.csv")
    if g1 is not None:
        s = tabel(g1, ["lam"], "Grid lam L1 (GD proximal)")
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(s["lam"], s["rmse_mean"], marker="o", color=rx.PALET[0])
        axs[0].set_xscale("log")
        axs[0].set_xlabel("lam")
        axs[0].set_ylabel("RMSE CV")
        axs[0].set_title("L1: RMSE terhadap lam")
        axs[1].plot(s["lam"], s["n_koef_nol"], marker="o", color=rx.PALET[1])
        axs[1].set_xscale("log")
        axs[1].set_xlabel("lam")
        axs[1].set_ylabel(f"Jumlah koefisien = 0 (dari {int(s['n_fitur'].iloc[0])})")
        axs[1].set_title("L1: sparsity terhadap lam")
        fig.savefig(OUT / "plot_grid_l1.png")
        plt.close(fig)

    # 6. Learning rate dan minibatch
    for nama, key, judul in [("cv_grid_lr.csv", "lr_grid", "Grid learning rate (GD, dibatasi 0,99/L)"),
                             ("cv_minibatch.csv", "batch_size", "Minibatch GD")]:
        d = _baca(nama)
        if d is not None:
            d[key] = d[key].astype(str)
            tabel(d, [key, "konfigurasi"], judul)

    # 7. Ablasi
    ab = _baca("cv_ablation.csv")
    if ab is not None:
        s = tabel(ab, ["ablasi", "keterangan", "konfigurasi"], "Ablasi preprocessing")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        kode = list(dict.fromkeys(s["ablasi"]))
        xs = np.arange(len(kode))
        for j, konf in enumerate(dict.fromkeys(s["konfigurasi"])):
            d = s[s.konfigurasi == konf].set_index("ablasi").reindex(kode)
            ax.bar(xs + (j - 0.5) * 0.38, d["rmse_mean"], width=0.36, color=rx.PALET[j], label=konf,
                   yerr=d["rmse_std"], error_kw=dict(ecolor=rx.INK2, lw=1, capsize=3))
        ket = s.drop_duplicates("ablasi").set_index("ablasi").reindex(kode)["keterangan"]
        ax.set_xticks(xs, [f"({k}) {t}" for k, t in zip(kode, ket)], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("RMSE CV")
        ax.set_title("Ablasi preprocessing (normal equation)")
        ax.set_ylim(0, float((s["rmse_mean"] + s["rmse_std"].fillna(0)).max()) * 1.2)
        ax.legend(loc="upper right", ncol=2)
        fig.savefig(OUT / "plot_ablasi.png")
        plt.close(fig)

    # 8. Model final: kurva loss dan koefisien terbesar
    if (OUT / "final_koefisien.csv").exists():
        k = pd.read_csv(OUT / "final_koefisien.csv")
        k = k.reindex(k["koef"].abs().sort_values(ascending=False).index).head(20)[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(k["fitur"], k["koef"], color=[rx.PALET[0] if v > 0 else rx.PALET[1] for v in k["koef"]])
        ax.axvline(0, color=rx.BASE, linewidth=1)
        ax.set_xlabel("Koefisien (fitur terstandarisasi; biru positif, oranye negatif)")
        ax.set_title("20 koefisien terbesar |w|, model final GD")
        ax.tick_params(axis="y", labelsize=8)
        fig.savefig(OUT / "plot_koefisien_final.png")
        plt.close(fig)

    (OUT / "ringkasan.md").write_text("\n".join(md), encoding="utf-8")
    print(f"  → {(OUT / 'ringkasan.md').relative_to(ROOT)} dan plot_*.png", flush=True)


PARTS = {
    "verify_normal": part_verify_normal,
    "verify_gd_none": part_verify_gd_none,
    "verify_gd_l2": part_verify_gd_l2,
    "verify_gd_l1": part_verify_gd_l1,
    "grid_l2": part_grid_l2,
    "grid_l1": part_grid_l1,
    "grid_lr": part_grid_lr,
    "minibatch": part_minibatch,
    "ablation": part_ablation,
    "candidates": part_candidates,
    "final": part_final,
    "report": part_report,
}


def main(argv=None) -> None:
    global QUICK, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="+", default=["all"], choices=[*PARTS, "all"])
    ap.add_argument("--quick", action="store_true", help="epoch jauh lebih sedikit, untuk uji cepat")
    args = ap.parse_args(argv)
    # Konsol Windows (cp1252) tidak bisa mencetak karakter seperti → dan ².
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    QUICK = args.quick
    if QUICK:
        OUT = OUT / "quick"
    OUT.mkdir(parents=True, exist_ok=True)

    np.random.seed(rx.SEED)
    train, test = load_data()
    parts = list(PARTS) if "all" in args.part else args.part
    for name in parts:
        print(f"[{name}]", flush=True)
        t0 = time.perf_counter()
        PARTS[name](train, test)
        print(f"[{name}] selesai {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
