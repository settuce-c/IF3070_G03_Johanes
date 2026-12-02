"""
Linear Regression from scratch untuk Tugas Besar 2 IF3070 (Regresi).
IF3070 Dasar Inteligensi Artifisial – Institut Teknologi Bandung

Hanya menggunakan NumPy dan standard library. scikit-learn tidak diimpor.

Referensi utama
---------------
Materi11 – Linear Regression & Logistic Regression
  Slide 10 : Estimating Parameters – Least Square Estimator (LSE)
             Objektif SSE = Σ (y_i - ŷ_i)²; minimisasi lewat closed-form.
  Slide 15 : Linear Regression – LSE Summary
             h_θ(x) = θ^T · x  (hipotesis linear).
             J(θ)   = fungsi cost dengan SSE.
             ∇J(θ) = 0 → solusi analitik (normal equation).
             Bila ∇J(θ) = 0 tidak bisa diselesaikan → gradient descent iteratif.
  Slide 17 : Regression Analysis
             LSE meminimalkan SSE untuk mendapat parameter terbaik.

Materi07 – Introduction to Learning and Supervised Learning
  Slide 29 : Bias vs Variance
             Model terlalu kompleks → overfitting (varians tinggi).
             Regularisasi L1/L2 memperkenalkan bias kecil untuk menurunkan varians,
             mendorong generalisasi yang lebih baik.

Hal-hal di luar slide (tandai [LUAR SLIDE] di komentar inline):
  1. Fungsi cost dengan suku penalti L2 (Ridge) dan L1 (Lasso).
  2. Solusi analitik Ridge (normal equation diperluas dengan suku penalti).
  3. Proximal gradient / soft-thresholding untuk L1 (ISTA dasar).
  4. Bound learning rate 1/L berdasarkan Lipschitz constant ∇J_smooth.
"""

from __future__ import annotations

import warnings

import numpy as np

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------

_SOLVERS  = ("gd", "minibatch", "normal")
_PENALTIES = ("none", "l2", "l1")
_PARAM_NAMES = (
    "solver", "penalty", "lam", "learning_rate",
    "n_epochs", "batch_size", "tol", "random_state",
)


# ===========================================================================
# Kelas utama
# ===========================================================================

class LinearRegressionScratch:
    """
    Regresi linear dengan gradient descent (full/minibatch) atau normal equation.

    Fungsi objektif (bias TIDAK dipenalti):

        J(w, b) = (1/2n) Σ (y_i - b - x_i^T w)²
                  + (lam_l2 / 2) ‖w‖₂²      jika penalty='l2'
                  + lam_l1 · ‖w‖₁            jika penalty='l1'

    dengan ``lam`` dipakai sebagai ``lam_l2`` bila ``penalty='l2'``,
    dan sebagai ``lam_l1`` bila ``penalty='l1'``.

    Referensi: Materi11 Slide 15 (hipotesis h_θ(x) = θ^T x, fungsi cost J(θ),
    solusi analitik ∇J = 0, gradient descent sebagai metode iteratif).

    Pemetaan ke scikit-learn (X yang sama, sudah distandarisasi):
        penalty='none'                    ↔ LinearRegression()
        penalty='l2', lam                 ↔ Ridge(alpha = n · lam)
        penalty='l1', lam                 ↔ Lasso(alpha = lam)

    Atribut setelah fit
    -------------------
    coef_        : np.ndarray float64, bentuk (d,). Bobot fitur.
    intercept_   : float. Bias (tidak dipenalti).
    loss_history_: list[float]. J penuh per epoch (termasuk suku penalti),
                   panjang = n_iter_.
    n_iter_      : int. Epoch yang benar-benar dijalankan.
    """

    def __init__(
        self,
        solver: str = "gd",
        penalty: str = "none",
        lam: float = 0.0,
        learning_rate: float = 0.01,
        n_epochs: int = 1000,
        batch_size: int | None = None,
        tol: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        """
        Parameters
        ----------
        solver : {'gd', 'minibatch', 'normal'}
            'gd'       – full-batch gradient descent.
            'minibatch'– mini-batch GD; batch_size=None → full batch.
            'normal'   – solusi analitik (closed-form); hanya 'none' atau 'l2'.
        penalty : {'none', 'l2', 'l1'}
            Jenis regularisasi.
        lam : float >= 0
            Koefisien regularisasi.
        learning_rate : float > 0
            Ukuran langkah GD. Peringatan bila > 1/L (Lipschitz constant).
        n_epochs : int >= 1
            Batas atas epoch untuk solver GD/minibatch.
        batch_size : int >= 1 atau None
            Ukuran mini-batch. None → full batch (berlaku untuk 'gd' dan 'minibatch').
        tol : float
            Toleransi berhenti dini (absolut): |J_t - J_{t-1}| < tol.
        random_state : int
            Seed untuk shuffle mini-batch (np.random.default_rng).
        """
        self.solver       = solver
        self.penalty      = penalty
        self.lam          = lam
        self.learning_rate = learning_rate
        self.n_epochs     = n_epochs
        self.batch_size   = batch_size
        self.tol          = tol
        self.random_state = random_state
        self._validasi_params()

    # -----------------------------------------------------------------------
    # Validasi
    # -----------------------------------------------------------------------

    def _validasi_params(self) -> None:
        if self.solver not in _SOLVERS:
            raise ValueError(
                f"solver harus salah satu dari {_SOLVERS}, bukan {self.solver!r}."
            )
        if self.penalty not in _PENALTIES:
            raise ValueError(
                f"penalty harus salah satu dari {_PENALTIES}, bukan {self.penalty!r}."
            )
        if self.lam < 0:
            raise ValueError(f"lam harus >= 0, bukan {self.lam}.")
        if self.solver == "normal" and self.penalty == "l1":
            raise ValueError(
                "solver='normal' tidak mendukung penalty='l1'. "
                "Tidak ada solusi closed-form untuk LASSO."
            )
        if self.solver != "normal":
            if self.learning_rate <= 0:
                raise ValueError(
                    f"learning_rate harus > 0, bukan {self.learning_rate}."
                )

    @staticmethod
    def _validasi_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(
                f"X harus array 2D (baris=contoh, kolom=fitur), bukan {X.ndim}D."
            )
        if not np.isfinite(X).all():
            raise ValueError("X mengandung NaN atau inf.")
        return X

    # -----------------------------------------------------------------------
    # Fungsi objektif
    # -----------------------------------------------------------------------

    def _suku_penalti(self, w: np.ndarray) -> float:
        """
        Nilai suku penalti pada J.

        # [LUAR SLIDE] Regularisasi L2 dan L1 tidak dibahas di Materi11.
        # L2 (Ridge): (lam/2) ‖w‖₂²  → mendorong bobot kecil, solusi unik.
        # L1 (Lasso): lam · ‖w‖₁    → mendorong sparse (banyak bobot = 0).
        # Keduanya mengontrol overfitting (Materi07 Slide 29: bias-variance).
        # Referensi: Hastie, Tibshirani & Friedman (2009) "The Elements of
        # Statistical Learning", Bab 3.
        """
        if self.penalty == "l2":
            return 0.5 * self.lam * float(w @ w)
        if self.penalty == "l1":
            return self.lam * float(np.abs(w).sum())
        return 0.0

    def _hitung_loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        """
        J(w, b) = (1/2n) Σ (y_i - b - x_i^T w)² + penalti(w).

        Referensi: Materi11 Slide 15 (fungsi cost SSE; penalti [LUAR SLIDE]).
        """
        residu = y - (X @ w + b)
        return 0.5 * float(np.mean(residu * residu)) + self._suku_penalti(w)

    # -----------------------------------------------------------------------
    # Fit
    # -----------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        """
        Melatih model dan mengembalikan self.

        Referensi: Materi11 Slide 15 (find θ* = argmin J(θ)).

        Parameters
        ----------
        X : np.ndarray float64 2D, tanpa NaN.
        y : np.ndarray float64 1D, berisi rating asli (tidak distandarisasi).

        Returns
        -------
        self

        Raises
        ------
        ValueError
            Jika X/y tidak valid, atau dimensi tidak cocok.
        """
        self._validasi_params()
        X = self._validasi_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if y.ndim != 1:
            raise ValueError("y harus array 1D.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"Jumlah baris X ({X.shape[0]}) berbeda dari panjang y ({y.shape[0]})."
            )
        if not np.isfinite(y).all():
            raise ValueError("y mengandung NaN atau inf.")

        if self.solver == "normal":
            self._fit_normal(X, y)
        else:
            self._fit_gd(X, y)
        return self

    def _fit_normal(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Solusi analitik (normal equation / closed-form) untuk 'none' dan 'l2'.

        Referensi: Materi11 Slide 15 (solusi analitik ∇J(θ) = 0).

        Data dipusatkan terlebih dulu sehingga intercept tidak dipenalti:
            Xc = X - mean(X, axis=0)
            yc = y - mean(y)

        penalty='none':
            Selesaikan lstsq(Xc, yc) → w* (norm-minimum, stabil terhadap kolinearitas).
            b* = mean(y) - mean(X) @ w*
            Referensi: Materi11 Slide 15 (solusi analitik), Slide 10 (LSE).

        penalty='l2':
            # [LUAR SLIDE] Solusi analitik Ridge.
            # Penurunan: ∇J(w) = -(1/n) Xc^T (yc - Xc w) + lam w = 0
            #   Xc^T yc / n = (Xc^T Xc / n + lam I) w
            # → w* = (Xc^T Xc / n + lam I)^{-1} (Xc^T yc / n)
            # Diselesaikan dengan np.linalg.solve (lebih stabil dari inverse langsung).
            # b* = mean(y) - mean(X) @ w*
            # Referensi: Hastie et al. (2009) ESL, hlm. 63-64.
        """
        n, d = X.shape
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean

        if self.penalty == "l2" and self.lam > 0.0:
            # [LUAR SLIDE] Ridge closed-form: (Xc^T Xc / n + lam I) w = Xc^T yc / n
            A = Xc.T @ Xc / n + self.lam * np.eye(d)
            b_rhs = Xc.T @ yc / n
            w = np.linalg.solve(A, b_rhs)
        else:
            # penalty='none' atau lam=0: least-squares biasa pada data terpusat.
            # np.linalg.lstsq tahan terhadap rank deficiency (one-hot, PCA tidak lengkap).
            w = np.linalg.lstsq(Xc, yc, rcond=None)[0]

        self.coef_         = w.astype(np.float64)
        self.intercept_    = float(y_mean - x_mean @ w)
        # Simpan satu nilai loss sesuai konvensi loss_history_ (epoch 0).
        self.loss_history_ = [self._hitung_loss(X, y, self.coef_, self.intercept_)]
        self.n_iter_       = 1

    def _fit_gd(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Full-batch atau mini-batch gradient descent dengan berhenti dini.

        Referensi: Materi11 Slide 15 (gradient descent sebagai metode iteratif).

        Gradien J terhadap w (bagian smooth, sebelum penalti):
            ∇_w J_smooth = (1/n_batch) X_b^T (X_b w + b - y_b)
        Gradien J terhadap b (bias tidak dipenalti):
            ∂J/∂b = mean(X_b w + b - y_b)

        Langkah update:
            w ← w - lr · (∇_w J_smooth + ∇_w penalti(w))
            b ← b - lr · ∂J/∂b

        Untuk L2:
            ∇_w penalti = lam · w   (gradient ½ lam ‖w‖²)
        Untuk L1:
            # [LUAR SLIDE] Proximal gradient (ISTA dasar):
            # Karena |w| tidak terdiferensiasi di w=0, L1 diselesaikan dengan
            # proximal gradient: langkah gradient pada bagian smooth dulu,
            # lalu terapkan operator proksimal norma L1 (soft-thresholding):
            #   prox_{lr·lam·‖·‖₁}(v)_j = sign(v_j) · max(|v_j| - lr·lam, 0)
            # Ini membuat bobot bisa tepat nol → sparse solution.
            # Sumber: Parikh & Boyd (2014), "Proximal Algorithms", Found. Trends
            # Optim. 1(3), Bab 6.5 (soft-thresholding sebagai prox operator L1).
            # Sumber lengkap: lengkapi sendiri (tidak ada di salindia IF3070).
        """
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        lr  = float(self.learning_rate)

        # Inisialisasi: w = 0, b = mean(y). (SPEC §3)
        w = np.zeros(d, dtype=np.float64)
        b = float(y.mean())

        # [LUAR SLIDE] Periksa bound learning rate 1/L.
        # L = λ_max(X^T X / n) adalah konstanta Lipschitz dari ∇J_smooth.
        # Jika lr > 1/L, GD bisa divergen (tidak dijamin konvergen).
        # Referensi: Beck & Teboulle (2009) SIAM J. Imaging Sci. 2(1), Thm 3.1.
        # Sumber: lengkapi sendiri (tidak ada di salindia IF3070).
        vals = np.linalg.eigvalsh(X.T @ X / n)
        L = float(vals[-1])  # eigvalsh mengembalikan nilai eigenvalue terurut naik
        if L > 0.0 and lr > 1.0 / L:
            warnings.warn(
                f"learning_rate={lr:.6g} > 1/L={1.0/L:.6g} "
                f"(L=λ_max(X^TX/n)={L:.6g}). "
                "GD mungkin divergen. Pertimbangkan learning_rate yang lebih kecil.",
                UserWarning,
                stacklevel=3,
            )

        # Tentukan ukuran batch efektif.
        # batch_size=None atau batch_size >= n → full batch.
        bs_efektif = n
        if self.batch_size is not None and int(self.batch_size) < n:
            bs_efektif = int(self.batch_size)

        loss_history: list[float] = []

        for _epoch in range(int(self.n_epochs)):
            # Susun batch untuk epoch ini.
            if bs_efektif == n:
                # Full batch: satu langkah per epoch.
                daftar_idx: list[np.ndarray | slice] = [np.arange(n)]
            else:
                # Mini-batch: acak urutan data tiap epoch.
                urutan = rng.permutation(n)
                daftar_idx = [
                    urutan[s : s + bs_efektif]
                    for s in range(0, n, bs_efektif)
                ]

            for idx in daftar_idx:
                if bs_efektif == n:
                    # Full batch: pakai X dan y langsung. X[np.arange(n)] akan
                    # menyalin seluruh matriks tiap epoch (lambat untuk d besar).
                    Xb, yb = X, y
                else:
                    Xb = X[idx]
                    yb = y[idx]
                nb = len(yb)

                # Residu: ŷ - y = Xb w + b - yb
                residu = Xb @ w + b - yb

                # Gradien bagian smooth (SSE / 2n_batch).
                # Referensi: Materi11 Slide 15.
                grad_w = Xb.T @ residu / nb
                grad_b = float(np.mean(residu))

                # Tambah gradien penalti L2 ke w (bias tidak dipenalti).
                if self.penalty == "l2":
                    # [LUAR SLIDE] ∇_w (lam/2 ‖w‖²) = lam w
                    grad_w = grad_w + self.lam * w

                # Langkah gradient.
                w = w - lr * grad_w
                b = b - lr * grad_b

                # Proximal step untuk L1 (soft-thresholding).
                if self.penalty == "l1":
                    # [LUAR SLIDE] Soft-thresholding:
                    # w_j ← sign(w_j) · max(|w_j| - lr·lam, 0)
                    # Hanya pada w, bukan b (bias tidak dipenalti).
                    ambang = lr * self.lam
                    w = np.sign(w) * np.maximum(np.abs(w) - ambang, 0.0)

            # Hitung loss pada SELURUH data setelah satu epoch.
            loss = self._hitung_loss(X, y, w, b)

            if not np.isfinite(loss):
                raise FloatingPointError(
                    f"Loss tidak hingga pada epoch {_epoch + 1}. "
                    "Turunkan learning_rate atau pastikan X sudah distandarisasi."
                )

            loss_history.append(loss)

            # Berhenti dini: |J_t - J_{t-1}| < tol (absolut, sesuai SPEC §3).
            if len(loss_history) >= 2:
                if abs(loss_history[-2] - loss_history[-1]) < self.tol:
                    break

        self.coef_         = w
        self.intercept_    = float(b)
        self.loss_history_ = loss_history
        self.n_iter_       = len(loss_history)

    # -----------------------------------------------------------------------
    # Prediksi
    # -----------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Mengembalikan prediksi sebagai array 1D float64.

        Referensi: Materi11 Slide 15 (h_θ(x) = θ^T x).

        Parameters
        ----------
        X : np.ndarray float64 2D, tanpa NaN.

        Returns
        -------
        np.ndarray float64 1D, panjang = X.shape[0].

        Raises
        ------
        RuntimeError
            Jika dipanggil sebelum fit.
        ValueError
            Jika X tidak valid atau jumlah kolom berbeda dari saat fit.
        """
        if not hasattr(self, "coef_") or self.coef_ is None:
            raise RuntimeError(
                "Model belum di-fit. Panggil fit(X, y) terlebih dahulu."
            )
        X = self._validasi_X(X)
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"X punya {X.shape[1]} kolom, model dilatih dengan "
                f"{self.coef_.shape[0]} kolom."
            )
        return np.asarray(X @ self.coef_ + self.intercept_, dtype=np.float64)

    # -----------------------------------------------------------------------
    # Simpan dan muat
    # -----------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Menyimpan bobot dan semua hiperparameter ke berkas .npz.

        Tidak memakai pickle — hanya np.savez agar dapat dibuka tanpa kode ini.

        Parameters
        ----------
        path : str
            Lokasi berkas. Ekstensi .npz ditambahkan bila belum ada.
        """
        if not hasattr(self, "coef_") or self.coef_ is None:
            raise RuntimeError("Model belum di-fit; tidak ada yang bisa disimpan.")
        path_str = str(path)
        if not path_str.endswith(".npz"):
            path_str += ".npz"
        np.savez(
            path_str,
            # Bobot dan atribut hasil fit
            coef_         = self.coef_.astype(np.float64),
            intercept_    = np.float64(self.intercept_),
            loss_history_ = np.asarray(self.loss_history_, dtype=np.float64),
            n_iter_       = np.int64(self.n_iter_),
            # Hiperparameter
            solver        = np.array(self.solver),
            penalty       = np.array(self.penalty),
            lam           = np.float64(self.lam),
            learning_rate = np.float64(self.learning_rate),
            n_epochs      = np.int64(self.n_epochs),
            # batch_size dan random_state disimpan sebagai -1 bila None
            batch_size    = np.int64(-1 if self.batch_size is None else self.batch_size),
            tol           = np.float64(self.tol),
            random_state  = np.int64(self.random_state),
        )

    @classmethod
    def load(cls, path: str) -> "LinearRegressionScratch":
        """
        Memuat model dari berkas .npz hasil save(). Objek langsung siap predict().

        Parameters
        ----------
        path : str
            Lokasi berkas. Ekstensi .npz ditambahkan bila belum ada.

        Returns
        -------
        LinearRegressionScratch yang sudah di-fit.
        """
        path_str = str(path)
        if not path_str.endswith(".npz"):
            path_str += ".npz"
        with np.load(path_str, allow_pickle=False) as f:
            bs = int(f["batch_size"])
            model = cls(
                solver        = str(f["solver"]),
                penalty       = str(f["penalty"]),
                lam           = float(f["lam"]),
                learning_rate = float(f["learning_rate"]),
                n_epochs      = int(f["n_epochs"]),
                batch_size    = None if bs == -1 else bs,
                tol           = float(f["tol"]),
                random_state  = int(f["random_state"]),
            )
            model.coef_         = f["coef_"].astype(np.float64)
            model.intercept_    = float(f["intercept_"])
            model.loss_history_ = [float(v) for v in f["loss_history_"]]
            model.n_iter_       = int(f["n_iter_"])
        return model

    # -----------------------------------------------------------------------
    # Pembantu
    # -----------------------------------------------------------------------

    def get_params(self) -> dict:
        """Mengembalikan hiperparameter sebagai dict."""
        return {k: getattr(self, k) for k in _PARAM_NAMES}

    def __repr__(self) -> str:
        p = self.get_params()
        bagian = ", ".join(f"{k}={v!r}" for k, v in p.items())
        return f"LinearRegressionScratch({bagian})"
