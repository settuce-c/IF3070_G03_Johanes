"""
Naive Bayes — from scratch.

ARAHAN (spek Cakupan poin 3):
- Dataset campuran numerik + kategorikal -> putuskan pendekatannya:
    * Gaussian untuk numerik, Categorical/Multinomial untuk kategorikal, atau
    * diskretisasi numerik dulu lalu semuanya kategorikal.
- Pakai log-probability (hindari underflow) + Laplace smoothing.
- Referensi: slide Bayes Net [5].
- Pembanding sklearn: GaussianNB / CategoricalNB (sesuaikan dengan pendekatan).

BONUS (2 poin): gambar graf hubungan antarfitur dan variabel kelas
  (struktur naive bayes: kelas -> tiap fitur).

BONUS (2 poin): algoritma optimasi model di luar materi kelas, wajib dijelaskan
  + referensi (tanpa referensi bonus dianulir).
"""


class NaiveBayes:
    # TODO: smoothing (alpha), info fitur mana yang kategorikal
    def __init__(self):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
