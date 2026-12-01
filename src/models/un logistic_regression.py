"""
Logistic Regression — from scratch.

ARAHAN (spek Cakupan poin 2):
- Poin 2 itu PILIH SALAH SATU: Logistic Regression ATAU KNN (lihat knn.py).
  Hapus file yang tidak dipakai kalau sudah diputuskan.
- Jika pilih ini, wajib ada regularisasi:
    * L1
    * L2
    * Elastic Net
- Training pakai gradient descent/ascent (ref [15], [16]).
- Optimizer selain yang diajarkan di kelas (mis. Adam, momentum) = BONUS,
  wajib ada penjelasan + referensi (tanpa referensi bonus dianulir).
- Pembanding sklearn: LogisticRegression(penalty=..., solver=...).

BONUS (2 poin): video kontur log-loss + lintasan (theta0, theta1) selama training.
  -> simpan riwayat parameter per iterasi di fit() supaya bisa dianimasikan.

BONUS cost-sensitive (3 poin): FN = 2x FP. Bisa lewat threshold != 0.5
  atau class weight di loss.
"""


class LogisticRegression:
    # TODO: lr, n_iter, penalty ('l1'|'l2'|'elasticnet'|None), alpha, l1_ratio, threshold
    def __init__(self):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
