import pickle

import numpy as np


class NaiveBayesClassifier:

    def __init__(self, cat_idx=None, alpha=1.0, var_smoothing=1e-9, handle_unseen=True):
        self.cat_idx = cat_idx
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.handle_unseen = handle_unseen

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape
        self.n_features_ = d
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        is_cat = np.zeros(d, dtype=bool)
        if self.cat_idx is not None:
            is_cat[list(self.cat_idx)] = True
        self.num_idx_ = np.where(~is_cat)[0]
        self.cat_idx_ = np.where(is_cat)[0]

        # Prior P(v_j)
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        self.class_log_prior_ = np.log(counts / counts.sum())

        # Parameter Gaussian per kelas (hanya dari nilai yang tidak missing)
        Xn = X[:, self.num_idx_]
        self.theta_ = np.zeros((k, len(self.num_idx_)))
        self.var_ = np.zeros((k, len(self.num_idx_)))
        for j, c in enumerate(self.classes_):
            self.theta_[j] = np.nanmean(Xn[y == c], axis=0)
            self.var_[j] = np.nanvar(Xn[y == c], axis=0)
        self.epsilon_ = self.var_smoothing * np.nanmax(np.nanvar(Xn, axis=0)) if Xn.size else 0.0
        self.var_ = self.var_ + self.epsilon_

        # Tabel kategorikal log P(a_i = v | v_j)
        self.cat_values_, self.cat_log_prob_ = [], []
        for f in self.cat_idx_:
            col = X[:, f]
            vals = np.unique(col[~np.isnan(col)])
            m = len(vals) + (1 if self.handle_unseen else 0)
            table = np.zeros((k, len(vals) + 1))   # kolom terakhir = nilai yang tidak dikenal
            for j, c in enumerate(self.classes_):
                cc = col[(y == c) & ~np.isnan(col)]
                cnt = np.array([(cc == v).sum() for v in vals] + [0], dtype=float)
                table[j] = np.log((cnt + self.alpha) / (len(cc) + self.alpha * m))
            self.cat_values_.append(vals)
            self.cat_log_prob_.append(table)
        return self

    def _feature_log_likelihood(self, X):
        #log P(a_i | v_j) per record, kelas, fitur -> shape (n, k, d). Missing -> 0 (dilewati).
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        out = np.zeros((n, len(self.classes_), d))
        if len(self.num_idx_):
            Xn = X[:, self.num_idx_][:, None, :]
            ll = -0.5 * (np.log(2 * np.pi * self.var_)[None]
                         + (Xn - self.theta_[None]) ** 2 / self.var_[None])
            out[:, :, self.num_idx_] = np.where(np.isnan(Xn), 0.0, ll)
        for t, f in enumerate(self.cat_idx_):
            col, vals = X[:, f], self.cat_values_[t]
            if len(vals):
                pos = np.clip(np.searchsorted(vals, col), 0, len(vals) - 1)
                idx = np.where(vals[pos] == col, pos, len(vals))      # nilai tidak dikenal -> slot terakhir
            else:
                idx = np.zeros(n, dtype=int)
            ll = self.cat_log_prob_[t][:, idx].T
            skip = np.isnan(col) if self.handle_unseen else (np.isnan(col) | (idx == len(vals)))
            out[:, :, f] = np.where(skip[:, None], 0.0, ll)
        return out

    def joint_log_likelihood(self, X):
        #log P(v_j) + sum_i log P(a_i | v_j), shape (n, k).
        return self.class_log_prior_[None] + self._feature_log_likelihood(X).sum(axis=2)

    def predict_proba_all(self, X):
        jll = self.joint_log_likelihood(X)
        m = jll.max(axis=1, keepdims=True)
        log_post = jll - (m + np.log(np.exp(jll - m).sum(axis=1, keepdims=True)))
        return np.exp(log_post)

    def predict_proba(self, X):
        #(phishing) untuk setiap record, shape (n,) (sesuai kontrak kode kelompok).
        pos = int(np.where(self.classes_ == 1)[0][0])
        return self.predict_proba_all(X)[:, pos]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)
