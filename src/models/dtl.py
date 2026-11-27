"""
Decision Tree Learning (DTL) — from scratch.

ARAHAN (spek Cakupan poin 1):
- Pilih SATU: ID3 / C4.5 / CART. Tulis pilihan kalian di sini + alasannya.
- Wajib bisa menangani:
    * fitur numerik   -> threshold split (lihat ref [11] continuous-valued attribute)
    * fitur kategorikal
    * null values     -> lihat ref [12] missing attribute values
- Library yang boleh: cuma untuk matematika (NumPy, dsb). Tidak boleh sklearn di sini.
- Kalau adaptasi dari internet, cantumkan sumber sebagai komentar + di laporan.
- Pembanding sklearn (DecisionTreeClassifier):
    ID3  -> criterion='entropy'
    C4.5 -> criterion='entropy' + ccp_alpha
    CART -> criterion='gini'

BONUS (2 poin): method untuk menghasilkan gambar tree, dengan parameter top-N
percabangan yang ditampilkan.

Saran interface (samakan di semua model biar gampang di notebook):
    fit(X, y) -> self
    predict(X) -> np.ndarray
    (opsional) predict_proba(X)
    save(path) / load(path)   # lihat src/utils/io.py
"""


class DecisionTree:
    # TODO: hyperparameter (max_depth, min_samples_split, criterion, dll)
    def __init__(self):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    # TODO (bonus): visualize(top_n=..., path=...)
