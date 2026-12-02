"""
Metrik evaluasi regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial ??? Tugas Besar 2 (Regresi)

Referensi: Materi08 ??? Introduction to Data Science
  Slide 20: menyebut nama RMSE dan MAE sebagai metrik regresi.
  Rumus lengkap MAE, RMSE, dan R?? TIDAK ada di salindia ??? tandai [LUAR SLIDE].

Library: NumPy dan standard library saja.
"""

from __future__ import annotations

import numpy as np


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _validasi(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Memastikan kedua array bertipe float64, 1D, sama panjang, dan tidak kosong.

    Returns
    -------
    (y_true_float64, y_pred_float64)

    Raises
    ------
    ValueError
        Jika array kosong, panjang berbeda, atau mengandung NaN/inf.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0:
        raise ValueError("y_true tidak boleh kosong.")
    if yp.size == 0:
        raise ValueError("y_pred tidak boleh kosong.")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Panjang y_true ({yt.shape[0]}) berbeda dari y_pred ({yp.shape[0]})."
        )
    if not np.isfinite(yt).all():
        raise ValueError("y_true mengandung NaN atau inf.")
    if not np.isfinite(yp).all():
        raise ValueError("y_pred mengandung nilai non-finite.")
    return yt, yp


# ===========================================================================
# Metrik
# ===========================================================================

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.

    # [LUAR SLIDE] Rumus MAE tidak tercantum di salindia (Materi08 Slide 20
    # hanya menyebut nama "MAE"). Rumus:
    #   MAE = (1/n) * sum_{i=1}^{n} |y_i - ??_i|
    # Interpretasi: rata-rata selisih absolut antara nilai aktual dan prediksi.
    # Satuan sama dengan target (poin rating), sehingga mudah diinterpretasi.
    # Referensi: Materi08 Slide 20 (nama saja).
    # Sumber rumus: umum di literatur ML, e.g. James et al. (2021)
    # "An Introduction to Statistical Learning", hlm. 29.

    Referensi: Materi08 Slide 20 (nama metrik regresi)

    Parameters
    ----------
    y_true : array nilai aktual.
    y_pred : array nilai prediksi.

    Returns
    -------
    float
        MAE >= 0. Nilai 0 berarti prediksi sempurna.
    """
    yt, yp = _validasi(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    # [LUAR SLIDE] Rumus RMSE tidak tercantum di salindia (Materi08 Slide 20
    # hanya menyebut nama "RMSE"). Rumus:
    #   RMSE = sqrt( (1/n) * sum_{i=1}^{n} (y_i - ??_i)^2 )
    #        = sqrt(MSE)
    # Dibandingkan MAE, RMSE memberi penalti lebih besar pada eror yang besar
    # (kuadrat vs absolut). Satuan sama dengan target.
    # Referensi: Materi08 Slide 20 (nama saja).
    # Sumber rumus: umum di literatur ML, e.g. James et al. (2021)
    # "An Introduction to Statistical Learning", hlm. 29.

    Referensi: Materi08 Slide 20 (nama metrik regresi)

    Parameters
    ----------
    y_true : array nilai aktual.
    y_pred : array nilai prediksi.

    Returns
    -------
    float
        RMSE >= 0. Nilai 0 berarti prediksi sempurna.
    """
    yt, yp = _validasi(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Koefisien determinasi R??.

    # [LUAR SLIDE] Rumus R?? tidak tercantum di salindia (Materi08 tidak
    # membahas R??). Rumus:
    #   SSE = sum_{i=1}^{n} (y_i - ??_i)^2    (sum of squared errors)
    #   SST = sum_{i=1}^{n} (y_i - ??)^2       (total sum of squares)
    #   R??  = 1 - SSE / SST
    # Interpretasi: proporsi variansi target yang dijelaskan model.
    #   R?? = 1  ??? prediksi sempurna.
    #   R?? = 0  ??? model setara rata-rata.
    #   R?? < 0  ??? model lebih buruk dari prediksi rata-rata (mungkin saat
    #              statistik difit di train lalu diterapkan di test).
    # Jika SST = 0 (semua y sama), R?? didefinisikan 0.0 di sini untuk
    # menghindari pembagian nol.
    # Referensi: Walpole et al. (2012) Probability and Statistics, Ch. 11
    # (dikutip di Materi11 References, Slide 32).
    # Sumber rumus: SPEC_REGRESI.md ??5.

    Referensi: SPEC_REGRESI.md ??5; Materi11 Slide 32 (Walpole et al. 2012)

    Parameters
    ----------
    y_true : array nilai aktual.
    y_pred : array nilai prediksi.

    Returns
    -------
    float
        R?? ??? (-???, 1]. Nilai 1 berarti prediksi sempurna.
    """
    yt, yp = _validasi(y_true, y_pred)
    sse = float(np.sum((yt - yp) ** 2))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    if sst == 0.0:
        # Semua nilai target sama; model tidak bisa lebih baik atau lebih buruk.
        return 0.0
    return 1.0 - sse / sst
