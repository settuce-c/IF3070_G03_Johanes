"""
Modul transformasi untuk preprocessing regresi rating pemain sepak bola.
IF3070 Dasar Inteligensi Artifisial – Tugas Besar 2 (Regresi)

Library: NumPy dan pandas. Statistik dihitung hanya dari data latih.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COL_ID = "id"
COL_TARGET = "target"
COL_KIPER_MENYELAM = "kiper_menyelam"
COL_TEKEL_BERDIRI = "tekel_berdiri"
COL_POSISI = "posisi_utama"
COL_TIPE_BADAN = "tipe_badan"
COL_KAKI = "kaki_dominan"

# Ambang aturan kiper dari eksplorasi train (SPEC §1 temuan 4).
# Cocok dengan 1.395 baris berlabel Kiper (0 salah pada non-kiper)
# dan 63 baris posisi kosong yang memenuhi pola kiper.
AMBANG_KIPER_MENYELAM = 40
AMBANG_TEKEL_BERDIRI = 30

# Atribut kiper. Missing-nya acak (±2% di semua posisi), tetapi skalanya sangat berbeda:
# median kiper_refleks pada kiper 65, pada non-kiper 11. Median gabungan (11) membuat
# kiper yang atributnya hilang tampak seperti non-kiper, sehingga diimputasi per kelompok.
COLS_KIPER = [
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]

COLS_LOG = ["nilai_pasar", "gaji", "klausul_pelepasan"]
COLS_FLAG_NA = ["nilai_pasar", "klausul_pelepasan"]
COLS_FLAG_NOL = ["nilai_pasar", "gaji"]

# 12 posisi, urutan sorted (leksikografis) agar kolom stabil.
POSISI_TERURUT = [
    "Bek Kanan",
    "Bek Kiri",
    "Bek Tengah",
    "Gelandang Bertahan",
    "Gelandang Kanan",
    "Gelandang Kiri",
    "Gelandang Serang",
    "Gelandang Tengah",
    "Kiper",
    "Penyerang Sayap Kanan",
    "Penyerang Sayap Kiri",
    "Penyerang Tengah",
]

# 34 atribut skill (tanpa potensi, usia, fisik, dan ekonomi).
SKILL_COLS = [
    "umpan_silang",
    "penyelesaian",
    "akurasi_sundulan",
    "umpan_pendek",
    "tendangan_voli",
    "skill_dribel",
    "lengkung_bola",
    "akurasi_tendangan_bebas",
    "umpan_panjang",
    "kontrol_bola",
    "akselerasi",
    "kecepatan_sprint",
    "kelincahan",
    "reaksi",
    "keseimbangan",
    "kekuatan_tembakan",
    "lompatan",
    "stamina",
    "kekuatan",
    "tembakan_jarak_jauh",
    "agresivitas",
    "intersepsi",
    "posisi_mental",
    "visi",
    "penalti",
    "ketenangan",
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]

# Kolom yang distandarisasi secara default. Bukan biner, one-hot, atau ordinal 1–5.
COLS_NUMERIK_KONTINU = [
    "potensi",
    "nilai_pasar",
    "gaji",
    "usia",
    "tinggi_cm",
    "berat_kg",
    "level_liga",
    "klausul_pelepasan",
    *SKILL_COLS,
]


def _pastikan_dataframe(df: pd.DataFrame, nama: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{nama} harus bertipe pandas DataFrame.")


def fit_log_columns(df_train: pd.DataFrame) -> dict:
    """
    Mencatat kolom log dan flag yang ada di train.

    Flag adalah atribut baru dari kolom asli.
    Referensi: Materi08 - Attribute Construction

    Parameters
    ----------
    df_train : DataFrame latih. Tidak diubah.

    Returns
    -------
    dict dengan kunci cols_log, cols_flag_na, cols_flag_nol.
    """
    _pastikan_dataframe(df_train, "df_train")
    return {
        "cols_log": [c for c in COLS_LOG if c in df_train.columns],
        "cols_flag_na": [c for c in COLS_FLAG_NA if c in df_train.columns],
        "cols_flag_nol": [c for c in COLS_FLAG_NOL if c in df_train.columns],
    }


def apply_log(df: pd.DataFrame, log_params: dict) -> pd.DataFrame:
    """
    Membuat flag dari nilai asli, lalu menerapkan log1p.

    Flag:
    - nilai_pasar_na, klausul_pelepasan_na: 1 jika NaN
    - nilai_pasar_nol, gaji_nol: 1 jika nilai == 0 (NaN bukan nol)

    Referensi: Materi08 - Attribute Construction

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    log_params : hasil fit_log_columns.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()

    for col in log_params.get("cols_flag_na", []):
        if col in out.columns:
            out[f"{col}_na"] = out[col].isna().astype(np.float64)

    for col in log_params.get("cols_flag_nol", []):
        if col in out.columns:
            # NaN tidak sama dengan 0.
            out[f"{col}_nol"] = (out[col] == 0).astype(np.float64)

    # [LUAR SLIDE] log1p(x) = ln(1 + x). Slide tidak membahas transformasi log.
    # Dipakai karena nilai_pasar, gaji, dan klausul_pelepasan sangat miring
    # (SPEC §1 temuan 2). NaN tetap NaN; nilai negatif di-clip ke 0
    # karena log1p hanya dipakai pada besaran uang yang tidak negatif.
    for col in log_params.get("cols_log", []):
        if col in out.columns:
            out[col] = np.log1p(out[col].clip(lower=0))

    return out


def kelompok_kiper(df: pd.DataFrame) -> np.ndarray:
    """
    Menentukan kelompok kiper sebelum imputasi, tahan terhadap kiper_* yang hilang.

    Kiper jika nilai MAKSIMUM atribut kiper_* yang tersedia > 40 dan tekel_berdiri < 30
    (tekel_meluncur dipakai bila tekel_berdiri hilang). Ini perluasan aturan is_kiper:
    aturan aslinya hanya memakai kiper_menyelam sehingga gagal bila kolom itu kosong.
    Pada train aturan ini cocok dengan seluruh 1.395 baris berlabel Kiper (0 salah) dan
    menandai 63 baris yang posisinya kosong; pada test cocok dengan 571/571.

    Referensi: Materi08 - Attribute Construction
    """
    _pastikan_dataframe(df, "df")
    kolom = [c for c in COLS_KIPER if c in df.columns]
    if not kolom or COL_TEKEL_BERDIRI not in df.columns:
        return np.zeros(len(df), dtype=bool)
    maks = df[kolom].apply(pd.to_numeric, errors="coerce").max(axis=1, skipna=True)
    tekel = pd.to_numeric(df[COL_TEKEL_BERDIRI], errors="coerce")
    if "tekel_meluncur" in df.columns:
        tekel = tekel.fillna(pd.to_numeric(df["tekel_meluncur"], errors="coerce"))
    hasil = (maks > AMBANG_KIPER_MENYELAM) & (tekel < AMBANG_TEKEL_BERDIRI)
    return hasil.fillna(False).to_numpy(dtype=bool)


def fit_imputer(df_train: pd.DataFrame, per_kelompok_kiper: bool = False) -> dict:
    """
    Menghitung median tiap kolom numerik dari train.

    Kolom id dan target dilewati karena bukan fitur.
    Bila ``per_kelompok_kiper=True``, kolom kiper_* juga mendapat median terpisah
    untuk kelompok kiper dan non-kiper (lihat ``kelompok_kiper``).
    Referensi: Materi08 - Mengatasi Missing Values

    Parameters
    ----------
    df_train : DataFrame latih. Tidak diubah.
    per_kelompok_kiper : imputasi kiper_* per kelompok kiper/non-kiper.

    Returns
    -------
    dict dengan kunci medians: {nama_kolom: median}, dan bila aktif
    medians_kiper: {nama_kolom: (median_kiper, median_non_kiper)}.
    """
    _pastikan_dataframe(df_train, "df_train")
    medians: dict[str, float] = {}
    num_cols = df_train.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if col in (COL_ID, COL_TARGET):
            continue
        nilai = df_train[col].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = nilai[np.isfinite(nilai)]
        # Opsi 2 slide: isi dengan median. Median lebih tahan outlier daripada mean.
        medians[col] = float(np.median(valid)) if valid.size else 0.0
    params: dict = {"medians": medians}

    if per_kelompok_kiper:
        # [LUAR SLIDE] Imputasi median per kelompok (conditional/group median imputation).
        # Slide hanya menyebut imputasi median global. Median dihitung per kelompok agar
        # nilai isian sesuai skala kelompoknya (kiper ±65, non-kiper ±10).
        # Sumber: Han, Kamber & Pei (2012) "Data Mining: Concepts and Techniques", 3rd ed.,
        # §3.2.1 (mengisi missing value dengan mean/median atribut untuk kelas/kelompok yang sama).
        grup = kelompok_kiper(df_train)
        per_grup: dict[str, tuple[float, float]] = {}
        for col in COLS_KIPER:
            if col not in df_train.columns:
                continue
            nilai = df_train[col].to_numpy(dtype=np.float64, na_value=np.nan)
            pasangan = []
            for mask in (grup, ~grup):
                valid = nilai[mask & np.isfinite(nilai)]
                pasangan.append(float(np.median(valid)) if valid.size else medians.get(col, 0.0))
            per_grup[col] = (pasangan[0], pasangan[1])
        params["medians_kiper"] = per_grup
    return params


def apply_imputer(df: pd.DataFrame, imputer_params: dict) -> pd.DataFrame:
    """
    Mengisi NaN numerik dengan median train.

    Bila imputer_params memuat medians_kiper, kolom kiper_* diisi median kelompoknya
    (kelompok ditentukan dari baris itu sendiri lewat ``kelompok_kiper``).
    posisi_utama dan tipe_badan yang kosong diisi 'Tidak Diketahui'.
    Referensi: Materi08 - Mengatasi Missing Values

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    imputer_params : hasil fit_imputer.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    per_grup = imputer_params.get("medians_kiper")
    if per_grup:
        grup = kelompok_kiper(out)
        for col, (med_k, med_nk) in per_grup.items():
            if col in out.columns:
                isian = np.where(grup, med_k, med_nk)
                kosong = out[col].isna().to_numpy()
                out.loc[kosong, col] = isian[kosong]
    for col, med in imputer_params.get("medians", {}).items():
        if col in out.columns:
            out[col] = out[col].fillna(med)

    for col in (COL_POSISI, COL_TIPE_BADAN):
        if col not in out.columns:
            continue
        teks = out[col].astype("string").str.strip()
        kosong = teks.isna() | teks.eq("")
        out[col] = teks.astype(object)
        out.loc[kosong, col] = "Tidak Diketahui"
    return out


def make_is_kiper(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menambah kolom is_kiper (0/1) dengan aturan tetap dari eksplorasi train.

    is_kiper = 1 jika (kiper_menyelam > 40) dan (tekel_berdiri < 30).
    Ambang 40 dan 30 tidak di-fit. Pada train, aturan ini cocok dengan
    seluruh 1.395 baris berlabel Kiper dan tidak menyala pada non-kiper,
    serta menandai 63 baris yang posisi_utamanya kosong (SPEC §1 temuan 4).
    Perbandingan dengan NaN bernilai False, jadi baris yang atributnya
    hilang tidak dianggap kiper.

    Referensi: Materi08 - Attribute Construction

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    """
    _pastikan_dataframe(df, "df")
    if COL_KIPER_MENYELAM not in df.columns or COL_TEKEL_BERDIRI not in df.columns:
        raise ValueError(
            "make_is_kiper membutuhkan kolom kiper_menyelam dan tekel_berdiri."
        )
    out = df.copy()
    menyalam = out[COL_KIPER_MENYELAM]
    tekel = out[COL_TEKEL_BERDIRI]
    out["is_kiper"] = (
        (menyalam > AMBANG_KIPER_MENYELAM) & (tekel < AMBANG_TEKEL_BERDIRI)
    ).astype(np.float64)
    return out


def split_tipe_badan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengambil bentuk_badan dari tipe_badan dan membuang kelompok tinggi.

    Format asli '<bentuk> (<kelompok tinggi>)', misalnya 'Kurus (170-185)'.
    Nilai yang dipakai: Kurus, Normal, Kekar, Unik, Tidak Diketahui.
    Kelompok tinggi di dalam tanda kurung tidak disimpan karena tinggi_cm
    sudah mewakili tinggi badan (SPEC §1 temuan 3). Kategori Unik tidak
    punya kelompok tinggi dan tetap dipertahankan.

    Referensi: Materi08 - Data Generalization

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    if COL_TIPE_BADAN not in out.columns:
        out["bentuk_badan"] = "Tidak Diketahui"
        return out

    teks = out[COL_TIPE_BADAN].astype("string").str.strip()
    # Buang akhiran ' (kelompok tinggi)'. 'Unik' dan 'Tidak Diketahui' tidak berubah.
    bentuk = teks.str.replace(r"\s*\(.*\)\s*$", "", regex=True).str.strip()
    kosong = bentuk.isna() | bentuk.eq("")
    bentuk = bentuk.astype(object)
    bentuk = bentuk.where(~kosong, "Tidak Diketahui")
    out["bentuk_badan"] = bentuk
    return out


def fit_onehot(df_train: pd.DataFrame) -> dict:
    """
    Menentukan kategori bentuk_badan dari train.

    Posisi tidak ikut di sini. Posisi yang diketahui di-one-hot pada
    fit_posisi/apply_posisi; baris kosong diisi PositionKNN.
    kaki_dominan tidak disimpan sebagai daftar kategori karena selalu
    menjadi satu kolom kaki_kiri.

    Referensi: Materi08 - Encoding

    Parameters
    ----------
    df_train : DataFrame latih yang sudah punya bentuk_badan. Tidak diubah.
    """
    _pastikan_dataframe(df_train, "df_train")
    if "bentuk_badan" not in df_train.columns:
        kategori = []
    else:
        nilai = df_train["bentuk_badan"].dropna().astype(str).str.strip()
        kategori = sorted({v for v in nilai if v})
    return {"bentuk_badan_cats": kategori}


def apply_onehot(df: pd.DataFrame, onehot_params: dict) -> pd.DataFrame:
    """
    One-hot bentuk_badan dan satu kolom kaki_kiri.

    Kategori yang tidak ada di train menjadi vektor nol (tidak menambah kolom).
    kaki_kiri = 1 hanya jika kaki_dominan, setelah strip dan casefold, adalah 'kiri'.
    Nilai lain, termasuk NaN dan kategori baru, bernilai 0.

    Referensi: Materi08 - Encoding

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    onehot_params : hasil fit_onehot.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    kategori = onehot_params.get("bentuk_badan_cats", [])
    if "bentuk_badan" in out.columns:
        bentuk = out["bentuk_badan"].astype("string").str.strip()
        for kat in kategori:
            nama = "bentuk_badan_" + kat.lower().replace(" ", "_")
            # NA (kategori kosong) bukan anggota kategori mana pun, jadi 0.
            out[nama] = (bentuk == kat).fillna(False).astype(np.float64)

    if COL_KAKI in out.columns:
        kaki = out[COL_KAKI].astype("string").str.strip().str.casefold()
        out["kaki_kiri"] = (kaki == "kiri").fillna(False).astype(np.float64)
    return out


def fit_posisi(df_train: pd.DataFrame) -> dict:
    """
    Menentukan daftar posisi dari train, urutan sorted.

    'Tidak Diketahui' dan sel kosong tidak dijadikan kategori one-hot.
    Baris itu nanti diisi pecahan tetangga PositionKNN.

    Referensi: Materi08 - Encoding

    Parameters
    ----------
    df_train : DataFrame latih. Tidak diubah.
    """
    _pastikan_dataframe(df_train, "df_train")
    if COL_POSISI not in df_train.columns:
        return {"posisi_cats": []}
    nilai = df_train[COL_POSISI].dropna().astype(str).str.strip()
    kategori = sorted({v for v in nilai if v and v.casefold() != "tidak diketahui"})
    return {"posisi_cats": kategori}


def apply_posisi(
    df: pd.DataFrame,
    posisi_params: dict,
    knn: PositionKNN | None = None,
    X_skill: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Mengisi kolom posisi: one-hot keras atau pecahan PositionKNN.

    Baris yang posisinya ada di kategori train mendapat vektor 0/1.
    Baris kosong atau 'Tidak Diketahui' memakai knn.predict_proba bila
    knn dan X_skill diberikan. X_skill harus sudah distandarisasi dan
    sejajar dengan baris df. Kategori yang tidak ada di train menjadi
    vektor nol. Nama kolom sama dengan nama posisi (urutan sorted).

    Referensi: Materi08 - Encoding

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    posisi_params : hasil fit_posisi.
    knn : PositionKNN yang sudah di-fit, atau None.
    X_skill : array (n, d) atribut skill terstandarisasi, atau None.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    kategori = list(posisi_params.get("posisi_cats", []))
    n = len(out)
    mat = np.zeros((n, len(kategori)), dtype=np.float64)

    if COL_POSISI in out.columns:
        teks = out[COL_POSISI].astype("string").str.strip()
    else:
        teks = pd.Series(pd.NA, index=out.index, dtype="string")

    tidak_tahu = teks.isna() | teks.eq("") | teks.str.casefold().eq("tidak diketahui")
    for j, kat in enumerate(kategori):
        mat[:, j] = (teks == kat).fillna(False).to_numpy(dtype=np.float64)

    if knn is not None and tidak_tahu.any():
        if X_skill is None:
            raise ValueError("X_skill wajib diisi bila knn dipakai.")
        X_skill = np.asarray(X_skill, dtype=np.float64)
        if X_skill.shape[0] != n:
            raise ValueError("X_skill harus punya jumlah baris yang sama dengan df.")
        proba = knn.predict_proba(X_skill[tidak_tahu.to_numpy()])
        indeks = {nama: i for i, nama in enumerate(knn.posisi)}
        disusun = np.zeros((proba.shape[0], len(kategori)), dtype=np.float64)
        for j, kat in enumerate(kategori):
            sumber = indeks.get(kat)
            if sumber is not None:
                disusun[:, j] = proba[:, sumber]
        mat[tidak_tahu.to_numpy()] = disusun

    for j, kat in enumerate(kategori):
        out[kat] = mat[:, j]
    return out


class PositionKNN:
    """
    k-Nearest Neighbor untuk menduga posisi dari atribut skill.

    Lazy learner: data latih berposisi diketahui disimpan, bukan diringkas
    menjadi hipotesis. Jarak yang dipakai Euclidean pada atribut yang
    sudah distandarisasi oleh pemanggil (kelas ini tidak menstandarisasi ulang).

    Referensi: Materi09 - k-Nearest Neighbor

    Prediksi slide adalah kelas mayoritas k tetangga. Kelas ini mengembalikan
    pecahan tetangga; bagian itu ditandai di predict_proba.
    """

    def __init__(self) -> None:
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._y_codes: np.ndarray | None = None
        self._posisi: list[str] = []
        self._k: int = 1
        self._fitted: bool = False

    def fit(
        self,
        X_skill_known: np.ndarray,
        y_pos_known: np.ndarray,
        k: int,
    ) -> PositionKNN:
        """
        Menyimpan data berposisi diketahui.

        Urutan kolom predict_proba adalah sorted(posisi unik pada y).
        Referensi: Materi09 - k-Nearest Neighbor

        Parameters
        ----------
        X_skill_known : array (n, d), sudah distandarisasi, tanpa NaN.
        y_pos_known : array (n,) nama posisi.
        k : jumlah tetangga, k >= 1.
        """
        X = np.asarray(X_skill_known, dtype=np.float64)
        y = np.asarray(y_pos_known).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X_skill_known harus array 2D.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X_skill_known dan y_pos_known harus sama panjang.")
        if X.shape[0] == 0:
            raise ValueError("Data latih posisi tidak boleh kosong.")
        if not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError("k harus bilangan bulat >= 1.")
        if not np.isfinite(X).all():
            raise ValueError("X_skill_known tidak boleh mengandung NaN atau inf.")

        self._X_train = X
        self._y_train = y.astype(str)
        self._posisi = sorted(set(self._y_train.tolist()))
        kode = {nama: i for i, nama in enumerate(self._posisi)}
        self._y_codes = np.fromiter(
            (kode[nama] for nama in self._y_train),
            dtype=np.int64,
            count=self._y_train.shape[0],
        )
        self._k = int(k)
        self._fitted = True
        return self

    def predict_proba(self, X_skill: np.ndarray) -> np.ndarray:
        """
        Mengembalikan pecahan k tetangga terdekat untuk tiap posisi.

        Bentuk keluaran (n, n_posisi), kolom mengikuti sorted(posisi).
        Tiap baris berjumlah 1.

        Referensi: Materi09 - k-Nearest Neighbor

        Jarak Euclidean (slide, atribut numerik):
        d(q, x) = sqrt(sum_i (q_i - x_i)^2).
        Peringkat tetangga memakai kuadrat jarak, urutannya sama.

        Parameters
        ----------
        X_skill : array (n, d), sudah distandarisasi seperti data fit.
        """
        if not self._fitted or self._X_train is None or self._y_codes is None:
            raise RuntimeError("PositionKNN belum di-fit.")

        X = np.asarray(X_skill, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self._X_train.shape[1]:
            raise ValueError("X_skill harus berdimensi (n, d) dengan d sama seperti fit.")
        if not np.isfinite(X).all():
            raise ValueError("X_skill tidak boleh mengandung NaN atau inf.")

        # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q·x  (satu perkalian matriks, tanpa loop baris)
        q2 = np.sum(X * X, axis=1, keepdims=True)
        x2 = np.sum(self._X_train * self._X_train, axis=1)
        jarak2 = q2 + x2[np.newaxis, :] - 2.0 * (X @ self._X_train.T)
        np.maximum(jarak2, 0.0, out=jarak2)

        n_train = self._X_train.shape[0]
        k_efektif = min(self._k, n_train)
        if k_efektif == n_train:
            indeks = np.broadcast_to(np.arange(n_train), (X.shape[0], n_train))
        else:
            indeks = np.argpartition(jarak2, k_efektif - 1, axis=1)[:, :k_efektif]

        kode_tetangga = self._y_codes[indeks]
        n_posisi = len(self._posisi)
        # [LUAR SLIDE] Slide memakai kelas mayoritas k tetangga.
        # Di sini yang disimpan pecahan: P_j = (jumlah tetangga berposisi j) / k.
        # SPEC memakai pecahan ini sebagai nilai posisi pada baris yang posisinya kosong.
        suara = np.zeros((X.shape[0], k_efektif, n_posisi), dtype=np.float64)
        baris = np.arange(X.shape[0])[:, np.newaxis]
        kolom_k = np.arange(k_efektif)[np.newaxis, :]
        suara[baris, kolom_k, kode_tetangga] = 1.0
        return suara.sum(axis=1) / k_efektif

    @property
    def posisi(self) -> list[str]:
        """Urutan kolom predict_proba, yaitu sorted(posisi)."""
        return list(self._posisi)


def add_position_interactions(
    df: pd.DataFrame,
    pos_cols: list[str],
    skill_cols: list[str],
) -> pd.DataFrame:
    """
    Menambah kolom '<pos>*<skill>' = nilai_pos * nilai_skill.

    nilai_pos boleh 0/1 (one-hot keras) atau pecahan tetangga.
    Dipakai untuk 12 posisi dan 34 atribut skill.

    Referensi: Materi08 - Attribute Construction

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    pos_cols : nama kolom posisi.
    skill_cols : nama kolom skill.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    pos_ada = [c for c in pos_cols if c in out.columns]
    skill_ada = [c for c in skill_cols if c in out.columns]
    for pos in pos_ada:
        nilai_pos = out[pos].to_numpy(dtype=np.float64)
        for skill in skill_ada:
            out[f"{pos}*{skill}"] = nilai_pos * out[skill].to_numpy(dtype=np.float64)
    return out


def fit_standardizer(
    df_train: pd.DataFrame,
    cols: list[str] | None = None,
) -> dict:
    """
    Menghitung mean dan simpangan baku train untuk z-score.

    Hanya kolom yang diminta. Bila cols None, yang dipakai
    COLS_NUMERIK_KONTINU yang ada di train, bukan kolom biner atau one-hot.
    std = 0 diganti 1 agar pembagian terdefinisi.

    Referensi: Materi08 - Data Normalization

    Parameters
    ----------
    df_train : DataFrame latih. Tidak diubah.
    cols : kolom kontinu yang distandarisasi.
    """
    _pastikan_dataframe(df_train, "df_train")
    if cols is None:
        dipakai = [c for c in COLS_NUMERIK_KONTINU if c in df_train.columns]
    else:
        dipakai = [c for c in cols if c in df_train.columns]

    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for col in dipakai:
        nilai = df_train[col].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = nilai[np.isfinite(nilai)]
        mean[col] = float(np.mean(valid)) if valid.size else 0.0
        # [LUAR SLIDE] z-score: (x - mean) / std. Slide hanya membahas Min-Max.
        # std populasi (pembagi n), sama dengan definisi yang dipakai saat apply.
        # std = 0 diganti 1 supaya kolom konstan menjadi 0, bukan NaN.
        simpangan = float(np.std(valid, ddof=0)) if valid.size else 0.0
        std[col] = simpangan if simpangan > 0.0 else 1.0
    return {"mean": mean, "std": std, "cols": dipakai}


def apply_standardizer(df: pd.DataFrame, std_params: dict) -> pd.DataFrame:
    """
    Menerapkan z-score dengan mean dan std train.

    Kolom di luar std_params['cols'] tidak diubah.
    Referensi: Materi08 - Data Normalization

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    std_params : hasil fit_standardizer.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    mean = std_params.get("mean", {})
    std = std_params.get("std", {})
    for col in std_params.get("cols", []):
        if col not in out.columns:
            continue
        # [LUAR SLIDE] x' = (x - mean_train) / std_train. Bukan rumus Min-Max slide.
        out[col] = (out[col] - mean.get(col, 0.0)) / std.get(col, 1.0)
    return out


def fit_minmax(
    df_train: pd.DataFrame,
    cols: list[str] | None = None,
) -> dict:
    """
    Menghitung min dan max train untuk normalisasi Min-Max.

    Fungsi pembanding. Pipeline default memakai z-score, bukan fungsi ini.
    Referensi: Materi08 - Data Normalization

    Parameters
    ----------
    df_train : DataFrame latih. Tidak diubah.
    cols : kolom yang dinormalisasi. None memakai COLS_NUMERIK_KONTINU.
    """
    _pastikan_dataframe(df_train, "df_train")
    if cols is None:
        dipakai = [c for c in COLS_NUMERIK_KONTINU if c in df_train.columns]
    else:
        dipakai = [c for c in cols if c in df_train.columns]

    batas_min: dict[str, float] = {}
    batas_max: dict[str, float] = {}
    for col in dipakai:
        nilai = df_train[col].to_numpy(dtype=np.float64, na_value=np.nan)
        valid = nilai[np.isfinite(nilai)]
        batas_min[col] = float(np.min(valid)) if valid.size else 0.0
        batas_max[col] = float(np.max(valid)) if valid.size else 1.0
    return {"min": batas_min, "max": batas_max, "cols": dipakai}


def apply_minmax(df: pd.DataFrame, minmax_params: dict) -> pd.DataFrame:
    """
    Menerapkan Min-Max: x' = (x - Xmin) / (Xmax - Xmin), rentang [0, 1].

    Jika Xmax = Xmin, hasil kolom itu 0.
    Referensi: Materi08 - Data Normalization

    Parameters
    ----------
    df : DataFrame masukan. Tidak diubah.
    minmax_params : hasil fit_minmax.
    """
    _pastikan_dataframe(df, "df")
    out = df.copy()
    batas_min = minmax_params.get("min", {})
    batas_max = minmax_params.get("max", {})
    for col in minmax_params.get("cols", []):
        if col not in out.columns:
            continue
        lo = batas_min.get(col, 0.0)
        hi = batas_max.get(col, 1.0)
        lebar = hi - lo
        if lebar == 0.0:
            out[col] = 0.0
        else:
            out[col] = (out[col] - lo) / lebar
    return out
