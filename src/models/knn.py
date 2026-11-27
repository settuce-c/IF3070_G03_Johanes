"""
K-Nearest Neighbors — from scratch.

ARAHAN (spek Cakupan poin 2):
- Alternatif dari Logistic Regression (pilih salah satu). Hapus file yang
  tidak dipakai kalau sudah diputuskan.
- Hal yang perlu diputuskan: nilai k, metrik jarak (euclidean/manhattan/minkowski),
  weighting (uniform/distance).
- KNN sensitif skala -> pastikan fitur sudah distandarisasi di preprocessing.
- Dataset besar -> vektorisasi pakai NumPy, hindari loop Python per pasangan titik.
- Referensi: slide [4], paper [21].
- Pembanding sklearn: KNeighborsClassifier dengan parameter yang sama.

BONUS (2 poin): algoritma optimasi model di luar materi kelas
  (mis. KD-Tree/Ball-Tree untuk percepat pencarian tetangga), wajib dijelaskan
  + referensi (tanpa referensi bonus dianulir).
"""


class KNN:
    # TODO: k, metric, weights
    def __init__(self):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
