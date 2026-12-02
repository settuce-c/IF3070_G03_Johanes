"""Cek cepat: apakah semua model di src/models/ sesuai kesepakatan kelompok.

Cara pakai (dari folder root repo):
    python src/tests/check_models.py

Sesuaikan daftar MODELS di bawah dengan nama file dan nama class yang sebenarnya.
Butuh data/klasifikasi/train.csv (atau data/train.csv). Skrip ini hanya untuk pengecekan, bukan bagian dari notebook final.
"""
import importlib
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# Cari root repo (folder yang berisi src/ dan data/), di mana pun skrip ini diletakkan.
ROOT = Path(__file__).resolve().parent
while not ((ROOT / 'src').is_dir() and (ROOT / 'data').is_dir()):
    if ROOT.parent == ROOT:
        sys.exit('Root repo tidak ditemukan: jalankan dari dalam repo yang punya folder src/ dan data/')
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------------------------
# SESUAIKAN DI SINI
# (modul, nama class, parameter constructor untuk tes cepat, butuh data tanpa NaN?)
# ------------------------------------------------------------------------------------
MODELS = [
    ('src.models.logistic_regression', 'LogisticRegression',
     dict(n_epochs=20, batch_size=32, learning_rate=0.1, penalty='l2', lam=0.001), True),
    ('src.models.naive_bayes', 'NaiveBayesClassifier', dict(), True),
    ('src.models.dtl', 'C45Classifier', dict(max_depth=6), False),   # wajib bisa menangani NaN
]
N_ROWS = 2000          # pakai sebagian data saja supaya cepat
SEED = 42
# ------------------------------------------------------------------------------------


def load_data():
    path = ROOT / 'data' / 'klasifikasi' / 'train.csv'
    if not path.exists():
        path = ROOT / 'data' / 'train.csv'
    df = pd.read_csv(path, dtype={'id': str})
    df = df.sample(n=min(N_ROWS, len(df)), random_state=SEED)
    feats = [c for c in df.columns if c not in ('id', 'target')]
    X = df[feats].to_numpy(float)
    y = df['target'].to_numpy(int)
    cut = int(0.8 * len(X))
    return X[:cut], y[:cut], X[cut:], y[cut:]


def clean(X_tr, X_va):
    """Preprocessing kilat (median + standarisasi, NumPy saja) untuk model yang butuh data tanpa NaN."""
    med = np.nanmedian(X_tr, axis=0)
    fill = lambda a: np.where(np.isnan(a), med, a)
    A, B = fill(X_tr), fill(X_va)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1
    return (A - mu) / sd, (B - mu) / sd


def auc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def check(module, cls_name, params, needs_clean, data):
    X_tr, y_tr, X_va, y_va = data
    if needs_clean:
        X_tr, X_va = clean(X_tr, X_va)
    problems = []

    # 1. hanya NumPy + standard library
    src = Path(ROOT, *module.split('.')).with_suffix('.py').read_text(encoding='utf-8')
    for banned in ('sklearn', 'pandas', 'scipy', 'torch', 'tensorflow'):
        if f'import {banned}' in src or f'from {banned}' in src:
            problems.append(f'meng-import {banned} (kesepakatan: NumPy + standard library)')
    if 'read_csv' in src:
        problems.append('membaca CSV di dalam file model (kesepakatan: baca CSV di notebook)')

    Model = getattr(importlib.import_module(module), cls_name)
    model = Model(**params)

    # 2. fit mengembalikan self
    t = time.perf_counter()
    returned = model.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - t
    if returned is not model:
        problems.append('fit() tidak mengembalikan self')

    # 3. predict_proba: (n, 2), 0..1, jumlah per baris = 1
    proba = np.asarray(model.predict_proba(X_va))
    if proba.shape != (len(X_va), 2):
        problems.append(f'predict_proba() berbentuk {proba.shape}, seharusnya ({len(X_va)}, 2)')
    else:
        if not np.all((proba >= 0) & (proba <= 1)):
            problems.append('predict_proba() punya nilai di luar 0..1')
        if not np.allclose(proba.sum(1), 1):
            problems.append('baris predict_proba() tidak berjumlah 1')

    # 4. predict: 1D, hanya 0/1, konsisten dengan predict_proba
    pred = np.asarray(model.predict(X_va))
    if pred.shape != (len(X_va),):
        problems.append(f'predict() berbentuk {pred.shape}, seharusnya ({len(X_va)},)')
    if not np.isin(pred, [0, 1]).all():
        problems.append('predict() menghasilkan nilai selain 0/1')
    if proba.shape == (len(X_va), 2) and pred.shape == (len(X_va),):
        expected = (proba[:, 1] > 0.5).astype(int)
        mismatch = int((pred != expected).sum())
        if mismatch:
            problems.append(f'predict() tidak sama dengan (P(1) > 0.5) pada {mismatch} baris '
                            '(cek aturan seri -> kelas 0)')

    # 5. reproducible: model kedua dengan parameter sama memberi hasil sama
    model2 = Model(**params)
    model2.fit(X_tr, y_tr)
    proba2 = np.asarray(model2.predict_proba(X_va))
    if proba.shape == proba2.shape and not np.allclose(proba, proba2):
        problems.append('hasil berbeda saat dijalankan ulang (cek random_state / seed)')

    # 6. pickle
    import pickle
    restored = pickle.loads(pickle.dumps(model))
    if not np.allclose(np.asarray(restored.predict_proba(X_va)), proba):
        problems.append('hasil berubah setelah pickle dump/load')

    score = auc(y_va, proba[:, 1]) if proba.shape == (len(X_va), 2) else float('nan')
    if needs_clean is False:
        # 7. model yang wajib menangani NaN (DTL): coba dengan data mentah yang masih ada NaN
        X_raw_tr, _, X_raw_va, _ = data
        if np.isnan(X_raw_tr).any():
            try:
                m3 = Model(**params)
                m3.fit(X_raw_tr, y_tr)
                p3 = np.asarray(m3.predict_proba(X_raw_va))
                if np.isnan(p3).any():
                    problems.append('predict_proba() menghasilkan NaN saat data berisi NaN')
            except Exception as e:
                problems.append(f'gagal saat data berisi NaN: {e}')
    return problems, score, fit_time


def main():
    data = load_data()
    all_ok = True
    for module, cls_name, params, needs_clean in MODELS:
        label = f'{module}.{cls_name}'
        try:
            problems, score, fit_time = check(module, cls_name, params, needs_clean, data)
        except Exception:
            all_ok = False
            print(f'[ERROR] {label}')
            traceback.print_exc()
            continue
        if problems:
            all_ok = False
            print(f'[GAGAL] {label}')
            for p in problems:
                print('   -', p)
        else:
            print(f'[OK]    {label}  (ROC-AUC tes cepat {score:.4f}, fit {fit_time:.1f}s)')
    print('\nSemua model sesuai kesepakatan.' if all_ok else '\nAda model yang perlu diperbaiki.')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
