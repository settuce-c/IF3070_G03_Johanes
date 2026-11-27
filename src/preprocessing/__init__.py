"""
Pipeline preprocessing. Urutan tahapan sesuai spek:

1. cleaning.py        -> missing values, duplikat, data tidak valid
2. transformation.py  -> encoding kategorikal, scaling, handling imbalance
3. feature_selection.py
4. dim_reduction.py   -> PCA (kalau perlu)

ATURAN PENTING: preprocessing train dan test dilakukan TERPISAH, jangan
digabung. Pola yang aman: fit statistik (mean, std, encoder, imputer) di
TRAIN saja, lalu transform train & test pakai statistik itu.
Alasan tiap langkah wajib ditulis di laporan.
"""
