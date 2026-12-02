"""
Pipeline preprocessing regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial – Tugas Besar 2 (Regresi)

Kelas ini HANYA merangkai fungsi di cleaning.py, transformation.py,
feature_selection.py, dan dim_reduction.py.
Tidak ada logika baru di sini — semua statistik dihitung dari train.

Referensi: Materi08 – Introduction to Data Science
  Slide 63 / 72 / 87 : Proses dalam Persiapan Data (alur 1-4)
    1. Pemilihan Data  (record selection, feature selection)
    2. Perbaikan Data  (missing values, duplikasi, outlier, error)
    3. Konstruksi Data (transformasi, encoding, dimensionality reduction)
    4. Integrasi Data  (join/append — tidak ada join tabel lain di sini)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.cleaning import (
    COL_ID,
    COL_TARGET,
    clean_frame,
    clip_by_iqr,
    drop_duplicates_train,
    fit_cleaning_stats,
)
from src.preprocessing.dim_reduction import PCAScratch
from src.preprocessing.feature_selection import (
    apply_selection,
    fit_corr_filter,
    fit_low_variance,
)
from src.preprocessing.transformation import (
    COL_KAKI,
    COL_POSISI,
    COL_TIPE_BADAN,
    COLS_NUMERIK_KONTINU,
    SKILL_COLS,
    PositionKNN,
    add_position_interactions,
    apply_imputer,
    apply_log,
    apply_onehot,
    apply_posisi,
    apply_standardizer,
    fit_imputer,
    fit_log_columns,
    fit_onehot,
    fit_posisi,
    fit_standardizer,
    make_is_kiper,
    split_tipe_badan,
)

# ---------------------------------------------------------------------------
# Konstanta internal
# ---------------------------------------------------------------------------

# Kolom ordinal 1–5. Tidak di-z-score dan tidak di-winsorize (rentang sudah sempit).
_COLS_ORDINAL = ["kaki_lemah", "gerakan_skill", "reputasi_internasional"]

# Kolom wajib ada di DataFrame masukan fit.
# Dibentuk dari COLS_NUMERIK_KONTINU (berisi semua skill, fisik, ekonomi) +
# ordinal + kolom kategorikal + target.
# id BUKAN fitur dan boleh tidak ada.
_KOLOM_WAJIB_FIT: list[str] = list(
    dict.fromkeys(
        [*COLS_NUMERIK_KONTINU, *_COLS_ORDINAL, COL_POSISI, COL_TIPE_BADAN, COL_KAKI, COL_TARGET]
    )
)

# Kolom wajib ada di DataFrame masukan transform (sama kecuali target).
_KOLOM_WAJIB_TRANSFORM: list[str] = list(
    dict.fromkeys(
        [*COLS_NUMERIK_KONTINU, *_COLS_ORDINAL, COL_POSISI, COL_TIPE_BADAN, COL_KAKI]
    )
)

# Kolom yang dibuang sebelum mengonversi ke array numerik.
_KOLOM_BUANG = {COL_ID, COL_TARGET, COL_POSISI, COL_TIPE_BADAN, COL_KAKI, "bentuk_badan"}


# ===========================================================================
# Kelas utama
# ===========================================================================

class RegressionPreprocessor:
    """
    Merangkai persiapan data regresi rating pemain sepak bola menjadi
    matriks NumPy float64.

    Urutan langkah ``transform`` mengikuti SPEC §4 persis, yang dipetakan ke
    Materi08 Slide 63 "Proses dalam Persiapan Data" (alur 1–4):

      Alur 1 — Pemilihan Data   : feature selection (langkah 9)
      Alur 2 — Perbaikan Data   : cleaning, flag, imputasi, clip (langkah 1–3, 7)
      Alur 3 — Konstruksi Data  : is_kiper, one-hot, interaksi, z-score, PCA (langkah 4–6, 8, 9)
      Alur 4 — Integrasi Data   : tidak ada join; semua kolom digabung jadi satu matriks (langkah 9)

    Urutan eksekusi di ``transform``:
      1  Cleaning — rapikan teks, bulatkan level_liga, pecah tipe_badan
      2  Flag     — nilai_pasar_na, klausul_pelepasan_na, nilai_pasar_nol, gaji_nol
      3  Log + imputasi median
      4  is_kiper; posisi_utama kosong → Tidak Diketahui (sudah di apply_imputer)
      5  One-hot: posisi_utama, bentuk_badan, kaki_kiri
      6  Interaksi posisi × skill (jika use_position_interaction)
      7  Clip outlier IQR (jika clip_outliers)
      8  Z-score kolom kontinu dan kolom interaksi
      9  Feature selection → PCA (jika aktif)

    ``target`` hanya dibaca di ``fit`` bila ``drop_corr_threshold`` diisi;
    nilainya tidak masuk ke matriks hasil.

    Keputusan per kolom
    -------------------
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | Kolom                     | Perlakuan                                | Alasan                                      | Rujukan                                          |
    +===========================+==========================================+=============================================+==================================================+
    | id                        | Dibuang; bukan fitur                     | Kunci baris unik, tidak prediktif           | SPEC §4                                          |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | target                    | Dibuang dari fitur; hanya dibaca di fit  | Mencegah kebocoran target ke matriks        | SPEC §4; Materi08 Slide 71                       |
    |                           | bila drop_corr_threshold diisi           | (target wajib ada di fit, tidak di transform)|                                                 |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | level_liga                | Bulat → median → z-score                 | Noise < 0,08 dari bilangan bulat (SPEC §1)  | Materi08 Slide 49 (noise), 73 (median).          |
    |                           |                                          | z-score [LUAR SLIDE]                        | z-score [LUAR SLIDE] (slide hanya Min-Max Sl.84) |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | posisi_utama,             | Strip + title-case; '' → NaN             | Whitespace dan huruf besar/kecil tidak      | Materi08 Slide 49 (Attribute Noise)              |
    | tipe_badan, kaki_dominan  |                                          | konsisten                                   |                                                  |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | tipe_badan → bentuk_badan | Buang kelompok tinggi dari tanda kurung; | Tinggi sudah ada di tinggi_cm; Unik punya   | Materi08 Slide 81 (Data Generalization),         |
    |                           | one-hot dari kategori train              | sinyal target kuat (rata-rata 80,2 vs 65,7) | Slide 85 (Encoding one-hot)                      |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | kaki_dominan              | Satu kolom kaki_kiri (1 jika kiri)       | Dua sisi; kategori baru/NaN → 0             | Materi08 Slide 85 (Encoding)                     |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | posisi_utama              | One-hot kategori train (sorted).         | Model butuh numerik; kategori baru di test  | Materi08 Slide 85 (Encoding), 73 (missing).      |
    |                           | Kosong: pecahan k-NN skill (imputer=knn) | tidak menambah kolom; baris kosong diisi    | PositionKNN: Materi09.                           |
    |                           | atau vektor nol (imputer=unknown)        | dari tetangga atau vektor nol               | Pecahan tetangga [LUAR SLIDE]                    |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | nilai_pasar, gaji,        | Flag (na/nol) dari nilai asli → log1p    | Distribusi sangat miring (skewness >7);     | Flag: Materi08 Slide 80 (Attribute Construction) |
    | klausul_pelepasan         | (jika use_log) → median → z-score;       | nol dan NaN punya arti berbeda sehingga     | Median: Slide 73. log1p [LUAR SLIDE].            |
    |                           | clip IQR (jika clip_outliers)            | tidak dihilangkan oleh imputasi             | IQR: Slide 50, 75. Winsorize [LUAR SLIDE]        |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | nilai_pasar_na,           | Biner 0/1, dibuat sebelum imputasi dan   | Atribut baru; NaN bukan nol                 | Materi08 Slide 80 (Attribute Construction)       |
    | klausul_pelepasan_na,     | sebelum log; tidak di-z-score            |                                             | Tidak di-z-score: biner (SPEC §4)                |
    | nilai_pasar_nol, gaji_nol |                                          |                                             |                                                  |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | potensi, usia, tinggi_cm, | Median → z-score; clip IQR bila aktif    | Missing; skala berbeda; baris test tidak    | Materi08 Slide 73 (median), 50, 75 (IQR).        |
    | berat_kg, 34 skill        | Batas IQR dari train setelah log+imputasi| boleh dihapus                               | Winsorize + z-score [LUAR SLIDE]                 |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | kiper_menyelam, ..._refleks| Median per kelompok kiper / non-kiper    | Missing acak ±2%, tetapi skala kelompok     | Materi08 Slide 73 (median).                      |
    | (5 kolom kiper_*)         | (impute_kiper_per_group) → z-score       | sangat beda (median 65 vs 10); median       | Per kelompok [LUAR SLIDE]:                       |
    |                           | Kelompok: maks kiper_* > 40 & tekel < 30 | gabungan membuat kiper tampak non-kiper     | Han, Kamber & Pei (2012) §3.2.1                  |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | kaki_lemah, gerakan_skill,| Hanya imputasi median; tidak di-z-score  | Ordinal 1–5, skala sudah sempit;            | Materi08 Slide 73 (median)                       |
    | reputasi_internasional    | dan tidak di-winsorize                   | winsorize IQR tidak bermakna di sini        |                                                  |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | is_kiper                  | 1 jika kiper_menyelam>40 dan             | Aturan tetap dari eksplorasi train (SPEC §1 | Materi08 Slide 80 (Attribute Construction).      |
    |                           | tekel_berdiri<30; tidak di-z-score       | temuan 4); biner                            | Ambang tetap, tidak di-fit ulang                 |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | <posisi>*<skill>          | Dibuat jika use_position_interaction;    | Rating kiper/non-kiper ditentukan atribut   | Materi08 Slide 80 (Attribute Construction).      |
    | (12 posisi × 34 skill)    | lalu z-score                             | berbeda (SPEC §1 temuan 5)                  | z-score [LUAR SLIDE]                             |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | kolom konstan di train    | Dibuang jika drop_low_variance           | Tidak membawa informasi                     | [LUAR SLIDE] (slide 70 membahas korelasi,        |
    |                           |                                          |                                             | bukan varians nol); SPEC §4                      |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | pasangan abs(r) > ambang  | Buang yang |r ke target| lebih lemah;    | Dua fitur bergerak bersama merugikan model  | Materi08 Slide 70 (unsupervised),                |
    |                           | jika ambang diisi (drop_corr_threshold)  |                                             | Slide 71 (filter terhadap target)                |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | matriks setelah seleksi   | SVD → PC1..PCk (jika pca_variance diisi) | Mengurangi dimensi sambil mempertahankan    | Materi08 Slide 86 (PCA).                         |
    |                           | k ditentukan dari varians kumulatif      | semantik; algoritma SVD [LUAR SLIDE]        | Algoritma SVD [LUAR SLIDE]                       |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    | duplikat di train         | Dibuang hanya saat fit (id diabaikan);   | Mendistorsi statistik dan PCA (Slide 74);   | Materi08 Slide 74 (Duplikasi).                   |
    |                           | transform tidak menghapus baris          | baris test/transform tidak boleh hilang     | SPEC §4                                          |
    +---------------------------+------------------------------------------+---------------------------------------------+--------------------------------------------------+
    """

    def __init__(
        self,
        use_log: bool = True,
        impute_kiper_per_group: bool = True,
        use_position_interaction: bool = True,
        position_imputer: str = "knn",
        knn_k: int = 15,
        clip_outliers: bool = False,
        drop_corr_threshold: float | None = None,
        drop_low_variance: bool = True,
        pca_variance: float | None = None,
        random_state: int = 42,
    ) -> None:
        """
        Referensi: Materi08 Slide 63 – Proses dalam Persiapan Data.

        Parameters
        ----------
        use_log : bool
            log1p pada nilai_pasar, gaji, klausul_pelepasan.
        impute_kiper_per_group : bool
            Imputasi kiper_* dengan median kelompok kiper / non-kiper (bukan median
            gabungan). Kelompok ditentukan dari baris itu sendiri (kelompok_kiper).
            # [LUAR SLIDE] imputasi median per kelompok; slide hanya median global.
        use_position_interaction : bool
            Tambah kolom interaksi posisi × skill (12 × 34 = 408 kolom baru).
        position_imputer : {'knn', 'unknown'}
            Cara mengisi baris posisi_utama kosong.
            'knn'     → pecahan k tetangga dari atribut skill (PositionKNN).
            'unknown' → vektor nol.
        knn_k : int
            Jumlah tetangga untuk PositionKNN. Hanya dipakai jika
            position_imputer='knn'.
        clip_outliers : bool
            Winsorize kolom kontinu ke batas IQR 1,5 dari train.
            # [LUAR SLIDE] Winsorize tidak disebutkan di slide; slide hanya
            # menyebut "hapus" atau "imputasi" untuk outlier (Slide 75).
        drop_corr_threshold : float atau None
            Jika diisi, buang satu dari tiap pasangan dengan abs(r) > ambang.
            Yang dibuang adalah yang korelasinya ke target lebih lemah.
        drop_low_variance : bool
            Buang kolom yang konstan di train.
        pca_variance : float atau None
            Proporsi varians kumulatif yang dipertahankan PCA.
            # [LUAR SLIDE] PCA via SVD (Slide 86 hanya menyebut nama PCA).
        random_state : int
            Seed. Saat ini pipeline deterministik; disimpan untuk konsistensi
            ablasi dan agar runner bisa mencatatnya.
        """
        # --- Validasi parameter ---
        self.use_log = _wajib_bool(use_log, "use_log")
        self.impute_kiper_per_group = _wajib_bool(impute_kiper_per_group, "impute_kiper_per_group")
        self.use_position_interaction = _wajib_bool(
            use_position_interaction, "use_position_interaction"
        )
        self.clip_outliers = _wajib_bool(clip_outliers, "clip_outliers")
        self.drop_low_variance = _wajib_bool(drop_low_variance, "drop_low_variance")

        if position_imputer not in ("knn", "unknown"):
            raise ValueError(
                "position_imputer harus 'knn' atau 'unknown', "
                f"bukan {position_imputer!r}."
            )
        self.position_imputer = position_imputer

        if isinstance(knn_k, bool) or not isinstance(knn_k, (int, np.integer)) or int(knn_k) < 1:
            raise ValueError("knn_k harus bilangan bulat >= 1.")
        self.knn_k = int(knn_k)

        if drop_corr_threshold is not None:
            if isinstance(drop_corr_threshold, bool) or not isinstance(
                drop_corr_threshold, (int, float, np.floating)
            ):
                raise ValueError("drop_corr_threshold harus None atau float.")
            if not np.isfinite(float(drop_corr_threshold)):
                raise ValueError("drop_corr_threshold harus bilangan finite.")
            drop_corr_threshold = float(drop_corr_threshold)
        self.drop_corr_threshold = drop_corr_threshold

        if pca_variance is not None:
            if isinstance(pca_variance, bool) or not isinstance(
                pca_variance, (int, float, np.floating)
            ):
                raise ValueError("pca_variance harus None atau float pada (0, 1].")
            if not np.isfinite(float(pca_variance)) or not 0.0 < float(pca_variance) <= 1.0:
                raise ValueError("pca_variance harus berada pada interval (0, 1].")
            pca_variance = float(pca_variance)
        self.pca_variance = pca_variance

        if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
            raise ValueError("random_state harus bilangan bulat.")
        self.random_state = int(random_state)

        # --- State internal; diisi saat fit ---
        self._fitted: bool = False
        # Langkah 2–3: log dan imputasi
        self._log_params: dict | None = None
        self._imputer_params: dict | None = None
        # Langkah 5: encoding
        self._onehot_params: dict | None = None
        self._posisi_params: dict | None = None
        # PositionKNN untuk posisi kosong
        self._knn: PositionKNN | None = None
        # z-score skill untuk PositionKNN (terpisah dari _std_params)
        self._skill_std_params: dict | None = None
        # Langkah 6: daftar kolom interaksi
        self._pos_cols: list[str] = []
        self._skill_cols_interaksi: list[str] = []
        # Langkah 7: batas IQR setelah log+imputasi
        self._iqr_bounds: dict | None = None
        # Langkah 8: z-score
        self._std_params: dict | None = None
        # Langkah 9: seleksi dan PCA
        self._selected_columns: list[str] | None = None
        self._pca: PCAScratch | None = None
        self._feature_names: list[str] | None = None

    # -----------------------------------------------------------------------
    # API publik
    # -----------------------------------------------------------------------

    def fit(self, df_train: pd.DataFrame) -> "RegressionPreprocessor":
        """
        Menghitung semua statistik dari data train dan mengembalikan self.

        Duplikat (kecuali id) dibuang dari train sebelum menghitung statistik
        (Materi08 Slide 74). Transform tidak menghapus baris.

        Parameters
        ----------
        df_train : DataFrame yang memuat semua kolom wajib termasuk target.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            Jika kolom wajib tidak ada atau seleksi fitur membuang semua kolom.
        """
        # Reset state agar fit ulang bersih.
        self._fitted = False

        # Validasi kolom (termasuk target).
        _cek_kolom(df_train, kolom_wajib=_KOLOM_WAJIB_FIT)

        # Materi08 Slide 74: duplikat hanya dibuang di train.
        # Transform tidak menghapus baris — SPEC §4.
        train = drop_duplicates_train(df_train)

        # Ambil target sebelum pipeline (tidak boleh masuk fitur).
        y_series = train[COL_TARGET].to_numpy(dtype=np.float64, na_value=np.nan)

        # Jalankan langkah 1–8 dan kumpulkan statistik.
        Xdf = self._siapkan_frame(train, fitting=True)

        # Langkah 9a: feature selection (drop_low_variance, drop_corr_threshold).
        # Referensi: Materi08 Slide 70–71 (feature selection).
        if self.drop_low_variance:
            info_lv = fit_low_variance(Xdf)
            Xdf = apply_selection(Xdf, info_lv["selected_columns"])

        if self.drop_corr_threshold is not None:
            # Slide 71: buang yang korelasinya ke target lebih lemah.
            info_corr = fit_corr_filter(
                Xdf, self.drop_corr_threshold, target=y_series
            )
            Xdf = apply_selection(Xdf, info_corr["selected_columns"])

        if Xdf.shape[1] == 0:
            raise ValueError(
                "Seleksi fitur membuang semua kolom. "
                "Longgarkan drop_corr_threshold atau matikan drop_low_variance."
            )

        self._selected_columns = [str(c) for c in Xdf.columns]

        # Langkah 9b: PCA (opsional).
        # [LUAR SLIDE] Algoritma SVD untuk PCA (Slide 86 hanya menyebut nama PCA).
        if self.pca_variance is None:
            self._pca = None
            self._feature_names = list(self._selected_columns)
        else:
            self._pca = PCAScratch(variance=self.pca_variance)
            self._pca.fit(Xdf.to_numpy(dtype=np.float64, copy=True))
            k = int(self._pca.n_components_)  # type: ignore[arg-type]
            self._feature_names = [f"PC{i}" for i in range(1, k + 1)]

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Mengembalikan matriks float64 2D tanpa NaN.

        Jumlah baris keluaran selalu sama dengan ``df``; tidak ada baris
        yang dihapus (SPEC §4; Kaggle butuh tepat 5.522 prediksi).

        Parameters
        ----------
        df : DataFrame. Kolom target boleh tidak ada.

        Returns
        -------
        np.ndarray float64, bentuk (n_baris, n_fitur).

        Raises
        ------
        RuntimeError
            Jika dipanggil sebelum fit.
        ValueError
            Jika kolom wajib tidak ada.
        """
        if not self._fitted or self._selected_columns is None or self._feature_names is None:
            raise RuntimeError(
                "transform dipanggil sebelum fit. "
                "Panggil fit(df_train) terlebih dahulu."
            )

        # Validasi kolom (tanpa target).
        _cek_kolom(df, kolom_wajib=_KOLOM_WAJIB_TRANSFORM)

        # Langkah 1–8 memakai statistik dari fit.
        Xdf = self._siapkan_frame(df, fitting=False)

        # Langkah 9a: terapkan seleksi kolom dari fit.
        Xdf = apply_selection(Xdf, self._selected_columns)

        # Konversi ke array.
        X = Xdf.to_numpy(dtype=np.float64, copy=True)

        # Langkah 9b: terapkan PCA dari fit.
        if self._pca is not None:
            X = np.asarray(self._pca.transform(X), dtype=np.float64)

        # Verifikasi kontrak output.
        if X.ndim != 2:
            raise RuntimeError("Keluaran transform harus array 2D.")
        if X.shape[0] != len(df):
            raise RuntimeError(
                f"Jumlah baris keluaran ({X.shape[0]}) berbeda dari input "
                f"({len(df)}). Baris tidak boleh dihapus."
            )
        if X.shape[1] != len(self._feature_names):
            raise RuntimeError(
                f"Jumlah kolom keluaran ({X.shape[1]}) berbeda dari "
                f"get_feature_names() ({len(self._feature_names)})."
            )
        if not np.isfinite(X).all():
            raise ValueError(
                "Keluaran transform masih mengandung NaN atau inf. "
                "Periksa apakah semua kolom numerik ter-cover oleh imputasi median."
            )

        return np.ascontiguousarray(X, dtype=np.float64)

    def get_feature_names(self) -> list[str]:
        """
        Nama kolom hasil.

        Bila PCA aktif: ['PC1', 'PC2', ..., 'PCk'].
        Bila tidak: nama kolom setelah seleksi fitur.

        Raises
        ------
        RuntimeError
            Jika dipanggil sebelum fit.
        """
        if not self._fitted or self._feature_names is None:
            raise RuntimeError(
                "get_feature_names dipanggil sebelum fit. "
                "Panggil fit(df_train) terlebih dahulu."
            )
        return list(self._feature_names)

    def save(self, path: str | Path) -> None:
        """
        Menyimpan preprocessor yang sudah di-fit ke berkas pickle.

        Referensi: standard library Python – modul pickle.

        Parameters
        ----------
        path : lokasi berkas. Direktori induk dibuat otomatis.
        """
        tujuan = Path(path)
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        with tujuan.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "RegressionPreprocessor":
        """
        Memuat preprocessor dari berkas pickle.

        Parameters
        ----------
        path : lokasi berkas.

        Returns
        -------
        RegressionPreprocessor yang sudah di-fit.

        Raises
        ------
        TypeError
            Jika berkas bukan RegressionPreprocessor.
        """
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Berkas {path} bukan RegressionPreprocessor, "
                f"melainkan {type(obj).__name__}."
            )
        return obj

    # -----------------------------------------------------------------------
    # Pipeline internal
    # -----------------------------------------------------------------------

    def _siapkan_frame(self, df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        """
        Menjalankan langkah 1–8 SPEC §4.

        Seleksi (langkah 9) dilakukan di fit/transform, bukan di sini,
        supaya fit bisa mengakses semua kolom saat menghitung statistik
        korelasi.

        Parameter ``fitting=True`` → hitung dan simpan statistik.
        Parameter ``fitting=False`` → hanya terapkan statistik dari fit.
        """

        # --- Langkah 1 (SPEC §4): Cleaning ---
        # Materi08 Slide 49 (noise), 76 (perbaikan error), 81 (generalisasi)
        frame = clean_frame(df)          # rapikan teks, bulatkan level_liga
        frame = split_tipe_badan(frame)  # bentuk_badan dari tipe_badan

        # --- Langkah 2 (SPEC §4): Flag ---
        # Dibuat dari nilai asli SEBELUM log dan imputasi.
        # Materi08 Slide 80 (Attribute Construction)
        if fitting:
            log_params = fit_log_columns(frame)
            if not self.use_log:
                # Matikan log tapi tetap buat flag na/nol.
                log_params["cols_log"] = []
            self._log_params = log_params
        # apply_log membuat flag terlebih dulu, kemudian log1p.
        frame = apply_log(frame, self._log_params)

        # --- Langkah 3 (SPEC §4): Imputasi median ---
        # Materi08 Slide 73 (Missing Values: opsi 2 – median)
        if fitting:
            self._imputer_params = fit_imputer(
                frame, per_kelompok_kiper=self.impute_kiper_per_group
            )
        frame = apply_imputer(frame, self._imputer_params)
        # Catatan: apply_imputer juga mengisi posisi_utama dan tipe_badan
        # yang kosong dengan 'Tidak Diketahui'.

        # --- Langkah 4 (SPEC §4): is_kiper ---
        # Aturan tetap: kiper_menyelam > 40 dan tekel_berdiri < 30.
        # make_is_kiper raises ValueError jika kolom tidak ada.
        # Materi08 Slide 80 (Attribute Construction)
        frame = make_is_kiper(frame)

        # --- Langkah 5 (SPEC §4): One-hot encoding ---
        # Materi08 Slide 85 (Encoding: one-hot)
        if fitting:
            self._onehot_params = fit_onehot(frame)
        frame = apply_onehot(frame, self._onehot_params)

        # Encoding posisi (dengan atau tanpa KNN).
        frame = self._terapkan_posisi(frame, fitting=fitting)

        # --- Langkah 6 (SPEC §4): Interaksi posisi × skill ---
        # Materi08 Slide 80 (Attribute Construction)
        if self.use_position_interaction:
            if fitting:
                self._pos_cols = list(self._posisi_params["posisi_cats"])  # type: ignore[index]
                self._skill_cols_interaksi = [c for c in SKILL_COLS if c in frame.columns]
            frame = add_position_interactions(
                frame,
                self._pos_cols,
                self._skill_cols_interaksi,
            )

        # --- Langkah 7 (SPEC §4): Clip outlier ---
        # Batas IQR dihitung di skala SETELAH log dan imputasi (dari train).
        # [LUAR SLIDE] Winsorize: Slide 75 hanya menyebut "hapus" atau "imputasi".
        # Materi08 Slide 50 (IQR), 75 (outlier)
        if self.clip_outliers:
            if fitting:
                self._iqr_bounds = fit_cleaning_stats(frame)["iqr_bounds"]
            frame = clip_by_iqr(frame, self._iqr_bounds)

        # --- Langkah 8 (SPEC §4): Z-score ---
        # Hanya kolom kontinu dan kolom interaksi (bukan biner/one-hot).
        # [LUAR SLIDE] Z-score: Slide 84 hanya membahas Min-Max.
        if fitting:
            kolom_kontinu = [c for c in COLS_NUMERIK_KONTINU if c in frame.columns]
            kolom_interaksi = [c for c in frame.columns if "*" in str(c)]
            self._std_params = fit_standardizer(frame, cols=kolom_kontinu + kolom_interaksi)
        frame = apply_standardizer(frame, self._std_params)

        # Buang kolom non-numerik dan kolom bukan fitur (id, target, teks asli).
        return _frame_fitur(frame)

    def _terapkan_posisi(self, frame: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        """
        Fit/terapkan one-hot posisi, opsional dengan PositionKNN untuk baris kosong.

        Referensi: Materi08 Slide 85 (Encoding), Materi09 (KNN).
        """
        if fitting:
            self._posisi_params = fit_posisi(frame)

            if self.position_imputer == "knn":
                # Hitung z-score skill terlebih dulu untuk KNN.
                # Statistik ini terpisah dari _std_params utama.
                kolom_skill = [c for c in SKILL_COLS if c in frame.columns]
                self._skill_std_params = fit_standardizer(frame, cols=kolom_skill)

                # Mask baris dengan posisi diketahui (tidak kosong dan bukan
                # 'Tidak Diketahui').
                mask_diketahui = _mask_posisi_diketahui(frame)
                if not bool(mask_diketahui.any()):
                    raise ValueError(
                        "position_imputer='knn' membutuhkan sedikitnya satu baris "
                        "train dengan posisi_utama yang diketahui."
                    )

                # X skill terstandarisasi untuk baris berposisi diketahui.
                X_skill_all = _matriks_skill(frame, self._skill_std_params)
                X_skill_known = X_skill_all[mask_diketahui.to_numpy()]

                y_pos = (
                    frame.loc[mask_diketahui, COL_POSISI]
                    .astype("string")
                    .str.strip()
                    .astype(str)
                    .to_numpy()
                )
                self._knn = PositionKNN().fit(X_skill_known, y_pos, self.knn_k)
            else:
                # position_imputer == 'unknown': vektor nol untuk baris kosong.
                self._knn = None
                self._skill_std_params = None

        # Siapkan X_skill untuk transform (dipakai KNN saat baris kosong).
        if self._knn is not None:
            X_skill = _matriks_skill(frame, self._skill_std_params)
        else:
            X_skill = None

        return apply_posisi(frame, self._posisi_params, self._knn, X_skill)


# ===========================================================================
# Fungsi pembantu (modul-privat)
# ===========================================================================

def _wajib_bool(nilai: object, nama: str) -> bool:
    if not isinstance(nilai, (bool, np.bool_)):
        raise ValueError(
            f"{nama} harus bool, bukan {type(nilai).__name__}."
        )
    return bool(nilai)


def _cek_kolom(df: pd.DataFrame, *, kolom_wajib: list[str]) -> None:
    """
    Memastikan semua kolom wajib ada di DataFrame.

    Raises
    ------
    TypeError
        Jika df bukan DataFrame.
    ValueError
        Jika ada kolom wajib yang tidak ditemukan.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Masukan harus bertipe pandas DataFrame.")
    hilang = [k for k in kolom_wajib if k not in df.columns]
    if hilang:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {hilang}. "
            "Kolom ini diperlukan untuk cleaning, imputasi, dan encoding (SPEC §4). "
            "Kolom 'id' bukan fitur dan boleh tidak ada. "
            "Kolom 'target' wajib saat fit, tidak wajib saat transform."
        )


def _mask_posisi_diketahui(df: pd.DataFrame) -> pd.Series:
    """
    Boolean mask: True jika posisi_utama terisi dan bukan 'Tidak Diketahui'.
    """
    teks = df[COL_POSISI].astype("string").str.strip()
    return (
        teks.notna()
        & teks.ne("")
        & ~teks.str.casefold().eq("tidak diketahui")
    )


def _matriks_skill(
    frame: pd.DataFrame,
    skill_std_params: dict,
) -> np.ndarray:
    """
    Mengembalikan matriks skill terstandarisasi untuk PositionKNN.

    Tidak mengubah frame utama.
    """
    standar = apply_standardizer(frame, skill_std_params)
    kolom = list(skill_std_params["cols"])
    return standar.loc[:, kolom].to_numpy(dtype=np.float64, copy=True)


def _frame_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membuang kolom bukan fitur (id, target, teks asli) dan
    menyisakan hanya kolom numerik.

    Urutan kolom dipertahankan.
    """
    buang = [c for c in _KOLOM_BUANG if c in df.columns]
    return (
        df.drop(columns=buang)
        .select_dtypes(include=[np.number])
        .astype(np.float64)
    )
