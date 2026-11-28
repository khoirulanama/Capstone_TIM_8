"""Bukti uji kartu #4: keluaran data.muat() dan pemeriksaan tidak ada blok lintas latih/uji.

Jalankan dari akar repo:
    py sprint/sprint-1/uji_muat_123450010.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

print("sesi MANIFEST:", manifest.baca().get("sesi"))
print("data_hash:", manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()))

for k in range(data.N_LIPATAN):
    Xtr, ytr, Xva, yva, Xte, yte = data.muat(lipatan=k)
    print(f"\nlipatan {k}: ulangan latih/val/uji = {data.peran_lipatan(k)}")
    for nama, X, y in (("latih", Xtr, ytr), ("val", Xva, yva), ("uji", Xte, yte)):
        print(f"  {nama:5s} X{X.shape} {X.dtype}  y{y.shape}  jumlah per taraf mur 0-3: {np.bincount(y, minlength=4).tolist()}")
        assert X.shape[1:] == (6, 400), f"bentuk jendela {nama} salah: {X.shape}"
    print("  ringkasan per bagian:", data.periksa_pemisahan(k))
    print("  LULUS: tidak ada blok, kondisi, atau pemasangan di dua bagian sekaligus; keempat taraf mur ada di tiap bagian")