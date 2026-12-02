"""Menambahkan root repo ke sys.path agar `import src...` berjalan dari pytest."""

import os
import sys
from pathlib import Path

# Batasi thread BLAS: di mesin multi-core, default OpenBLAS justru jauh lebih lambat.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import warnings

warnings.filterwarnings("ignore", message="DataFrame is highly fragmented")
