"""
Seleksi fitur untuk preprocessing regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial ??? Tugas Besar 2 (Regresi)

Statistik dihitung hanya dari data latih. Library: NumPy dan pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pastikan_dataframe(df: pd.DataFrame, nama: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{nama} harus bertipe pandas DataFrame.")


def _kolom_numerik(X_df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in X_df.columns
        if pd.api.types.is_numeric_dtype(X_df[col])
    ]


def _korelasi_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Korelasi Pearson pada pasangan observasi yang keduanya finite."""
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 2:
        return np.nan
    x = a[mask]
    y = b[mask]
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def fit_low_variance(X_df: pd.DataFrame) -> dict:
    """
    Menandai kolom yang konstan di train.

    Kolom konstan: paling banyak satu nilai unik di antara entri non-NaN
    (termasuk kolom yang seluruhnya kosong).

    # [LUAR SLIDE] Pembuangan kolom varians nol.
    # Slide feature selection membahas pasangan berkorelasi kuat dan
    # hubungan dengan target, bukan ambang varians.
    # Dipakai karena SPEC ??4 drop_low_variance membuang kolom konstan di train.

    Parameters
    ----------
    X_df : DataFrame latih. Tidak diubah.

    Returns
    -------
    dict dengan dropped (kolom konstan) dan selected_columns (sisanya,
    urutan asli).
    """
    _pastikan_dataframe(X_df, "X_df")
    dibuang: list[str] = []
    for col in X_df.columns:
        unik = pd.Series(X_df[col]).nunique(dropna=True)
        if unik <= 1:
            dibuang.append(col)
    buang = set(dibuang)
    terpilih = [col for col in X_df.columns if col not in buang]
    return {"dropped": dibuang, "selected_columns": terpilih}


def fit_corr_filter(
    X_df: pd.DataFrame,
    threshold: float,
    target: pd.Series | np.ndarray | None = None,
) -> dict:
    """
    Membuang satu fitur dari tiap pasangan numerik dengan |r| > threshold.

    Tanpa target, yang dibuang adalah kolom kedua pada urutan DataFrame
    (seleksi unsupervised: buang salah satu fitur yang berkorelasi kuat).
    Dengan target, yang dibuang adalah yang |korelasi terhadap target|-nya
    lebih lemah. Jika kekuatan hubungannya sama, kolom kedua yang dibuang.
    Pasangan yang salah satunya sudah dibuang tidak diproses lagi.
    Kolom non-numerik selalu dipertahankan.

    Referensi: Materi08 - Teknik Feature Selection berbasis Unsupervised
    Referensi: Materi08 - Teknik Feature Selection berbasis Filter

    Parameters
    ----------
    X_df : DataFrame fitur latih. Tidak diubah. Jangan sertakan kolom target
        di sini; teruskan lewat parameter target bila ingin dipakai.
    threshold : ambang |r|. Pasangan dibuang hanya jika |r| lebih besar
        daripada ambang ini.
    target : array atau Series sejajar dengan baris X_df, atau None.

    Returns
    -------
    dict dengan dropped dan selected_columns.
    """
    _pastikan_dataframe(X_df, "X_df")
    if not np.isfinite(threshold):
        raise ValueError("threshold harus bilangan finite.")

    kolom = _kolom_numerik(X_df)
    y = None
    if target is not None:
        y = np.asarray(target, dtype=np.float64).reshape(-1)
        if y.shape[0] != len(X_df):
            raise ValueError("target harus sama panjang dengan jumlah baris X_df.")

    matriks = {
        col: X_df[col].to_numpy(dtype=np.float64, na_value=np.nan) for col in kolom
    }
    corr_target: dict[str, float] = {}
    if y is not None:
        for col in kolom:
            nilai = _korelasi_pearson(matriks[col], y)
            corr_target[col] = 0.0 if not np.isfinite(nilai) else abs(nilai)

    dibuang: list[str] = []
    sudah = set()
    for i, kiri in enumerate(kolom):
        for kanan in kolom[i + 1 :]:
            if kiri in sudah or kanan in sudah:
                continue
            r = _korelasi_pearson(matriks[kiri], matriks[kanan])
            if not np.isfinite(r) or abs(r) <= threshold:
                continue
            if y is None or corr_target[kiri] == corr_target[kanan]:
                korban = kanan
            elif corr_target[kiri] < corr_target[kanan]:
                korban = kiri
            else:
                korban = kanan
            dibuang.append(korban)
            sudah.add(korban)

    terpilih = [col for col in X_df.columns if col not in sudah]
    return {"dropped": dibuang, "selected_columns": terpilih, "threshold": float(threshold)}


def apply_selection(X_df: pd.DataFrame, selected_columns: list[str]) -> pd.DataFrame:
    """
    Mengembalikan salinan DataFrame yang hanya berisi selected_columns.

    Jumlah baris tidak berubah. Urutan kolom mengikuti selected_columns.
    Referensi: Materi08 - Teknik Feature Selection berbasis Unsupervised

    Parameters
    ----------
    X_df : DataFrame masukan. Tidak diubah.
    selected_columns : kolom yang dipertahankan.
    """
    _pastikan_dataframe(X_df, "X_df")
    hilang = [col for col in selected_columns if col not in X_df.columns]
    if hilang:
        raise ValueError(f"Kolom tidak ditemukan: {hilang}")
    return X_df.loc[:, list(selected_columns)].copy()
