import numpy as np

class LogisticRegression:

    PENALTIES = (None, 'l1', 'l2', 'elasticnet')

    # constructor
    def __init__(self, learning_rate=0.01, n_epochs=100, penalty=None, lam=0.0,
                 l1_ratio=0.5, batch_size=1, decay=0.0, random_state=42):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.batch_size = batch_size
        self.decay = decay
        self.random_state = random_state

    # untuk memvalidasi pengaturan
    def _validate_params(self):
        if self.penalty not in self.PENALTIES:
            raise ValueError(f'penalty harus salah satu dari {self.PENALTIES}')
        if self.learning_rate <= 0:
            raise ValueError('learning_rate harus positif')
        if self.n_epochs < 1 or self.batch_size < 1:
            raise ValueError('n_epochs dan batch_size minimal 1')
        if self.lam < 0:
            raise ValueError('lam tidak boleh negatif')
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError('l1_ratio harus di antara 0 dan 1')
        if self.decay < 0:
            raise ValueError('decay tidak boleh negatif')

    #untuk mengecek kelengkapan data
    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError('X harus berbentuk 2 dimensi (n_baris, n_fitur)')
        if not np.isfinite(X).all():
            raise ValueError('Tangani missing values sebelum Logistic Regression')
        return X

    #rumus sigmoid
    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    

#FUNGSI PENALTI

    #menerjemahkan pilihan penalty l1, l2, atau elasticnet
    def _l1_weight(self):
        return {None: 0.0, 'l2': 0.0, 'l1': 1.0, 'elasticnet': self.l1_ratio}[self.penalty]

    # menghitung besar penalty
    def _penalty_value(self, w):
        if self.penalty is None:
            return 0.0
        a = self._l1_weight()
        return a * np.abs(w).sum() + (1 - a) / 2 * np.square(w).sum()

    # menghitung seberapa besar setiap bobot harus dikecilkan pada saat training
    def _penalty_grad(self, w):
        if self.penalty is None:
            return np.zeros_like(w)
        a = self._l1_weight()
        return a * np.sign(w) + (1 - a) * w

    # mengukur seberapa baik model di setiap epoch
    def _log_likelihood(self, X, y):
        p = self._sigmoid(X @ self.coef_ + self.intercept_)
        eps = 1e-15
        p = np.clip(p, eps, 1 - eps)
        lcl = np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return lcl - self.lam * self._penalty_value(self.coef_)


#TRAINING

    # untuk melatih model, yaitu mencari nilai bobot dan bias dari data training
    def fit(self, X, y):
        self._validate_params()
        X = self._check_X(X)
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError('y harus array 1D')
        if len(X) != len(y):
            raise ValueError('Jumlah baris X dan y harus sama')
        if not np.isin(y, [0, 1]).all():
            raise ValueError('y harus berisi 0 atau 1')
        y = y.astype(float)

        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        self.n_features_in_ = d
        self.classes_ = np.array([0, 1])
        self.history_ = []

        rng = np.random.default_rng(self.random_state)
        lam = self.lam if self.penalty is not None else 0.0

        for epoch in range(self.n_epochs):
            eta = self.learning_rate / (1.0 + self.decay * epoch)
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = X[idx], y[idx]

                p = self._sigmoid(xb @ self.coef_ + self.intercept_)
                error = yb - p

                grad_w = xb.T @ error / len(idx) - lam * self._penalty_grad(self.coef_)
                grad_b = error.mean()

                self.coef_ += eta * grad_w
                self.intercept_ += eta * grad_b

            self.history_.append(self._log_likelihood(X, y))
        return self


# PREDIKSI

    # mengecek apakah model sudah difit (sudah memeiliki bobot)
    def _check_fitted(self):
        if not hasattr(self, 'coef_'):
            raise RuntimeError('Model belum di-fit')

    # menghitung skor setiap URL yaitu bias + jumlah(fitur * bobot)
    def decision_function(self, X):
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f'X harus memiliki {self.n_features_in_} fitur')
        return X @ self.coef_ + self.intercept_

    # menghitung sigmoid berdasarkan skor dari decision_function,
    # kemudian mengelompokkan apakah URL tersebut phising atau bukan dengan melihat nilai peluang kolom 0 untuk legitimate, dan kolom 1 untuk phishing
    def predict_proba(self, X):
        p = self._sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    # untuk mendapat keputusan akhir legitimate atau phising  berdasarkan hasil nilai peluang dari predict_proba
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] > threshold).astype(int)