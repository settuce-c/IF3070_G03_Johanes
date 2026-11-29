# Decision Tree Learning C4.5
# pakai entropy n gain ratio buat kriteria pemilihan atributnya. Gain ratio itu dari information gain dibagi split information

import numpy as np

EPS = 1e-12


def entropy(counts):
    # Entropy ngukur seberapa campur suatu kelas di suatu kumpulan data, nilainya 0 kalau semua data satu keas (pure) dan 1 kalau 50:50 untuk 2 kelas
    # information gain itu seberapa bnyak entrropy turun setelah datanya dipecah oleh suatu atribut. Gain tinggi -> atribut bagus untuk pecah data
   
    # Menerima jumlah data per kelas lalu ngubah jumlahnya jadi proposi, lalu ngitung entropynya yang nanti dipakai buat gain
    
    counts = np.asarray(counts, dtype=float)

    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, counts / total, 0.0)
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=-1)


def split_term(part, total):
    # Ngitung satu suku splitinfo yang nanti dipakai untuk gain ratio

    r = np.asarray(part, dtype=float) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r > 0, -r * np.log2(r), 0.0)


def is_missing(v):
    # Ngecek null (None atau NaN)

    if v is None:
        return True
    try:
        return bool(np.isnan(v))
    except (TypeError, ValueError):
        return False


class Node:
    def __init__(self):
        
        # Atribut decision node
        self.feature = None         # Indeks fitur yang displit (None = leaf)
        self.is_categorical = False # True: split pernilai kategori, false: split threshold
        self.threshold = None       # Threshold fiur numerik (cabang 0: <=, cabang 1: >)
        self.values = None          # Kode kategori percabang
        self.children = None        # List subnode
        self.branch_probs = None    # Proporsi data percabang untuk bagi data null
        
        # Atribut leaf
        self.distribution = None    # Probabilitas perkelas di node ini


class C45Classifier:
    def __init__(self, categorical_features=None, max_depth=None,
                 min_samples_split=2, min_samples_leaf=2):
        self.categorical_features = categorical_features  # Indeks kolom kategorikal
        self.max_depth = max_depth                        # Kedalaman maks pohon 
        self.min_samples_split = min_samples_split        # Jumlah data minimal buat split node
        self.min_samples_leaf = min_samples_leaf          # Jumlah data minimal percabang

    def fit(self, X, y):
        # Titik masuk ke training, nyiapin data buat dikasih ke build tree
        
        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]
        self.is_cat = np.zeros(self.n_features_in_, dtype=bool)
        if self.categorical_features is not None:
            self.is_cat[list(self.categorical_features)] = True

        Xe = self._encode(X, fit=True)
        self.classes_, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)
        self.root = self._build_tree(Xe, y_idx)
        return self

    def predict_proba(self, X):
        # menelusuri pohon utk tiap data baru dan menghasilkan peluang tiap kelas

        Xe = self._encode(np.asarray(X), fit=False)
        n = len(Xe)
        proba = np.zeros((n, len(self.classes_)))

        stack = [(self.root, np.arange(n), np.ones(n))]
        while stack:
            node, idx, w = stack.pop()
            if node.feature is None:
                proba[idx] += w[:, None] * node.distribution
                continue
            branch = self._route(node, Xe[idx, node.feature])
            
            unseen = branch == -2
            proba[idx[unseen]] += w[unseen, None] * node.distribution
            for b, child in enumerate(node.children):
                sel, cw = self._branch_rows(branch, w, b, node.branch_probs[b])
                if len(sel):
                    stack.append((child, idx[sel], cw))
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        # Manggil predict proba lalu milih kelas dengan peluang terbesar sebagai jawaban akhir 0 atau 1

        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


    def _build_tree(self, Xe, y):
        # Membangun pohon dengan stack, awalnya cuma isi root dengan data, selama masih ada isi stacknya:
        # ambil 1 node beserta isi datanya -> hitung distribusi kelasnya -> cek apakah hrs berhenti (data sudah satu kelas, kedalaman maks, data terlalu diikit -> kalau iya node jadi leaf) ->
        # Kalau tidak stp minta get best split buat cari pertanyaan terbaik _. kalau ada simpan pertanyaan di node n buat anak sejumlah cabang n bagi datanya -> masukkin tiap anak ke stack

        K = len(self.classes_)
        root = Node()
       
        # Isi stack -> (node, indeks baris, bobot baris, kedalaman, fitur kategorikal terpakai)
        stack = [(root, np.arange(len(y)), np.ones(len(y)), 0, frozenset())]
        while stack:
            node, idx, w, depth, used = stack.pop()
            counts = np.bincount(y[idx], weights=w, minlength=K)
            node.distribution = counts / counts.sum()

            if (np.count_nonzero(counts > EPS) <= 1
                    or (self.max_depth is not None and depth >= self.max_depth)
                    or counts.sum() < self.min_samples_split):
                continue

            X_node = Xe[idx]
            best = self._get_best_split(X_node, y[idx], w)
            if best is None:  
                continue

            node.feature = best["feature"]
            node.is_categorical = best["is_categorical"]
            node.threshold = best.get("threshold")
            node.values = best.get("values")
            node.branch_probs = best["branch_probs"]
            node.children = [Node() for _ in node.branch_probs]

            child_used = used | {node.feature} if node.is_categorical else used
            branch = self._route(node, X_node[:, node.feature])
            for b, child in enumerate(node.children):
                sel, cw = self._branch_rows(branch, w, b, node.branch_probs[b])
                stack.append((child, idx[sel], cw, depth + 1, child_used))
        return root

    def _get_best_split(self, X, y, w):
        # ngitung Gain semua fitur, lalu di ambil fitu yang Gain >= rata-rata dan gain ratio paling besar
        
        total = w.sum()
        candidates = []
        for f in range(self.n_features_in_):
            if self.is_cat[f]:
                cand = self._split_categorical(X[:, f], y, w, total)
            else:
                cand = self._split_numeric(X[:, f], y, w, total)
            if cand is not None and cand["gain"] > EPS:
                cand["feature"] = f
                candidates.append(cand)
        if not candidates:
            return None
        avg_gain = np.mean([c["gain"] for c in candidates])
        eligible = [c for c in candidates if c["gain"] >= avg_gain - EPS]
        return max(eligible, key=lambda c: c["gain_ratio"])

    def _split_numeric(self, col, y, w, total):
        # cari pertanyaan terbaik berbentuk fitur <= threshold lalu melaporkan sebarapa bagus pertanyaannya -> ngasih gain n gain ratio
       
        known = ~np.isnan(col)
        w_known = w[known].sum()
        if w_known <= EPS:
            return None
        order = np.argsort(col[known], kind="mergesort")
        vals, y_s, w_s = col[known][order], y[known][order], w[known][order]
        pos = np.nonzero(vals[1:] > vals[:-1])[0]  
        if len(pos) == 0:
            return None

        onehot = np.zeros((len(vals), len(self.classes_)))
        onehot[np.arange(len(vals)), y_s] = w_s
        cum = np.cumsum(onehot, axis=0)
        left, right = cum[pos], cum[-1] - cum[pos]
        w_left, w_right = left.sum(axis=1), right.sum(axis=1)
        valid = (w_left >= self.min_samples_leaf) & (w_right >= self.min_samples_leaf)
        if not valid.any():
            return None

        gains = (w_known / total) * (entropy(cum[-1])
                                     - (w_left / w_known) * entropy(left)
                                     - (w_right / w_known) * entropy(right))
        j = int(np.argmax(np.where(valid, gains, -np.inf)))
        threshold = (vals[pos[j]] + vals[pos[j] + 1]) / 2
        if threshold >= vals[pos[j] + 1]: 
            threshold = vals[pos[j]]

        split_info = (split_term(w_left[j], total) + split_term(w_right[j], total)
                      + split_term(total - w_known, total))
        return {"is_categorical": False, "threshold": threshold, "gain": gains[j],
                "gain_ratio": gains[j] / split_info if split_info > EPS else 0.0,
                "branch_probs": np.array([w_left[j], w_right[j]]) / w_known}

    def _split_categorical(self, col, y, w, total):
        # menilai fitur kategori sebagai calon pertanyaan

        known = ~np.isnan(col)
        w_known = w[known].sum()
        if w_known <= EPS:
            return None
        values, inv = np.unique(col[known], return_inverse=True)
        if len(values) < 2:
            return None
        counts = np.zeros((len(values), len(self.classes_)))
        np.add.at(counts, (inv, y[known]), w[known])
        w_branch = counts.sum(axis=1)

        if np.count_nonzero(w_branch >= self.min_samples_leaf) < 2:
            return None

        gain = (w_known / total) * (entropy(counts.sum(axis=0))
                                    - np.sum((w_branch / w_known) * entropy(counts)))


        split_info = split_term(w_branch, total).sum() + split_term(total - w_known, total)
        return {"is_categorical": True, "values": values, "gain": gain,
                "gain_ratio": gain / split_info if split_info > EPS else 0.0,
                "branch_probs": w_branch / w_known}

    def _route(self, node, col):
        # menentukan baris ini masuk cabang nomor berapa, -1 jika null, -2 jika kategori tidak dikenal
      
        branch = np.full(len(col), -1)
        known = ~np.isnan(col)
        if node.is_categorical:
            kv = col[known]
            pos = np.clip(np.searchsorted(node.values, kv), 0, len(node.values) - 1)
            branch[known] = np.where(node.values[pos] == kv, pos, -2)
        else:
            branch[known] = np.where(col[known] <= node.threshold, 0, 1)
        return branch

    def _branch_rows(self, branch, w, b, prob):
        # mengambil baris yang dikirim ke cabang b

        sel = np.flatnonzero((branch == b) | (branch == -1))
        cw = np.where(branch[sel] == b, w[sel], w[sel] * prob)
        keep = cw > EPS
        return sel[keep], cw[keep]

    def _encode(self, X, fit):
        # Ngubah kategori jadi kode angka
        # kategori -> 0,1,2,..., none -> NaN, kategori baru (tidak ada saat training) -> -1
        
        if fit:
            self.category_codes = {}
        Xe = np.empty(X.shape, dtype=float)
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.is_cat[j]:
                if fit:
                    cats = sorted({v for v in col.tolist() if not is_missing(v)}, key=str)
                    self.category_codes[j] = {v: k for k, v in enumerate(cats)}
                codes = self.category_codes[j]
                Xe[:, j] = [np.nan if is_missing(v) else codes.get(v, -1)
                            for v in col.tolist()]
            else:
                if col.dtype == object:
                    col = np.where(np.equal(col, None), np.nan, col)
                Xe[:, j] = col.astype(float)
        return Xe




# Sumber:
# Slide Decision Tree Learning, IF3070 Dasar Inteligensi Artifisial, Institut Teknologi Bandung.
# J. R. Quinlan, "C4.5: Programs for Machine Learning", Morgan Kaufmann, 1993.
