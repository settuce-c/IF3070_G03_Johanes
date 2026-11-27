"""
Linear Regression — from scratch (task REGRESI: rating pemain sepak bola).

ARAHAN (spek Cakupan poin 5):
- Training WAJIB pakai gradient descent (batch atau mini-batch).
  Normal equation boleh ditambahkan sebagai pembanding.
- Regularisasi wajib: L2 (Ridge) dan L1 (Lasso).
- Fitur numerik distandarisasi SEBELUM training.
- Bias/intercept TIDAK ikut diregularisasi.
- Bandingkan dengan sklearn: LinearRegression, Ridge, Lasso.
  Metrics minimal: MAE, RMSE, R² (lihat src/utils/metrics.py).
  Visualisasi: predicted vs actual, residual plot.
- Model harus bisa save & load.

BONUS?: Cakupan bilang optimizer di luar materi kelas jadi bonus untuk poin 2–5
  (termasuk LinReg), tapi bagian Bonus bilang poin 2–4. Konfirmasi dulu di QnA.
"""


class LinearRegression:
    # TODO: lr, n_iter, batch_size, penalty ('l1'|'l2'|None), alpha, method ('gd'|'normal')
    def __init__(self):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
