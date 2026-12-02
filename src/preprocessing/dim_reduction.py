"""
Reduksi dimensi PCA untuk preprocessing regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial ??? Tugas Besar 2 (Regresi)

Library: NumPy saja.
"""

from __future__ import annotations

import numpy as np


class PCAScratch:
    """
    Principal Component Analysis dengan SVD pada data yang dipusatkan.

    Parameter variance adalah proporsi varians kumulatif yang dipertahankan.
    Jumlah komponen adalah k terkecil yang memenuhi jumlah rasio itu.

    Referensi: Materi08 - Dimensionality Reduction
    """

    def __init__(self, variance: float = 0.95) -> None:
        if not np.isfinite(variance) or not 0.0 < float(variance) <= 1.0:
            raise ValueError("variance harus berada pada interval (0, 1].")
        self.variance = float(variance)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.n_components_: int | None = None

    def fit(self, X: np.ndarray) -> PCAScratch:
        """
        Memusatkan X, menghitung SVD, dan menyimpan komponen.

        Referensi: Materi08 - Dimensionality Reduction

        Parameters
        ----------
        X : array (n, d), n >= 2, tanpa NaN. Tidak diubah.

        Returns
        -------
        self
        """
        data = np.asarray(X, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError("X harus array 2D.")
        if data.shape[0] < 2:
            raise ValueError("PCA membutuhkan sedikitnya 2 baris.")
        if not np.isfinite(data).all():
            raise ValueError("X tidak boleh mengandung NaN atau inf.")

        self.mean_ = data.mean(axis=0)
        Xc = data - self.mean_

        # [LUAR SLIDE] Slide hanya menyebut nama PCA, tanpa rumus.
        # Data dipusatkan: Xc = X - mean(X).
        # SVD: Xc = U S Vt (np.linalg.svd, full_matrices=False).
        # Komponen utama adalah baris Vt.
        # Varians komponen j = s_j^2 / (n - 1), yaitu eigenvalue
        # matriks kovarians (Xc^T Xc) / (n - 1).
        # explained_variance_ratio_j = varians_j / jumlah varians.
        # k = jumlah komponen terkecil dengan kumulatif rasio >= variance.
        _u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        n = data.shape[0]
        varians = (s ** 2) / (n - 1)
        total = float(varians.sum())
        if total <= 0.0:
            komponen = np.zeros((1, data.shape[1]), dtype=np.float64)
            komponen[0, 0] = 1.0
            self.components_ = komponen
            self.explained_variance_ = np.zeros(1, dtype=np.float64)
            self.explained_variance_ratio_ = np.ones(1, dtype=np.float64)
            self.n_components_ = 1
            return self

        rasio = varians / total
        kumulatif = np.cumsum(rasio)
        k = int(np.searchsorted(kumulatif, self.variance, side="left")) + 1
        k = max(1, min(k, rasio.shape[0]))

        self.n_components_ = k
        self.components_ = vt[:k].copy()
        self.explained_variance_ = varians[:k].copy()
        self.explained_variance_ratio_ = rasio[:k].copy()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Memproyeksikan X ke komponen yang disimpan saat fit.

        Pemusatan memakai mean train, bukan mean X.
        Referensi: Materi08 - Dimensionality Reduction

        Parameters
        ----------
        X : array (n, d). Jumlah baris keluaran sama dengan X.

        Returns
        -------
        array (n, k)
        """
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCAScratch belum di-fit.")
        data = np.asarray(X, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError("X harus array 2D.")
        if data.shape[1] != self.mean_.shape[0]:
            raise ValueError("Jumlah kolom X berbeda dari data fit.")
        if not np.isfinite(data).all():
            raise ValueError("X tidak boleh mengandung NaN atau inf.")
        return (data - self.mean_) @ self.components_.T
