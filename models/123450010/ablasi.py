"""Pencarian hyperparameter dan ablation jalur AE -> models/123450010/ablasi.md (bahan catatan.md).

    python models/123450010/ablasi.py [--lipatan 0] [--seeds 1 2 3]

Memakai fungsi ``latih_dan_prediksi`` dari run.py LANGSUNG (tidak memanggil evaluate), jadi tidak menimpa
results/<nim>/metrics.json. Hanya VALIDASI yang dipakai; data uji tidak disentuh.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402
from src.common.evaluate import metrik_klasifikasi  # noqa: E402
from src.protokol import data  # noqa: E402

KONFIG = [  # (kelompok, nama, perubahan dari konfigurasi akhir)
    ("akhir", "konfigurasi akhir (latent 16, derau 0,1, pralatih + fine-tune)", {}),
    ("tuning", "latent 8", {"latent": 8}),
    ("tuning", "latent 32", {"latent": 32}),
    ("tuning", "lr 3e-3", {"lr": 3e-3}),
    ("tuning", "weight decay 0", {"wd": 0.0}),
    ("ablation", "A1 tanpa pralatih (inisialisasi acak, tetap fine-tune)", {"pralatih": False}),
    ("ablation", "A2 tanpa derau masukan (AE biasa)", {"derau": 0.0}),
    ("ablation", "A3 encoder beku + kepala linear (tanpa fine-tune)", {"finetune": False}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lipatan", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    os.environ["CAPSTONE_LIPATAN"] = str(a.lipatan)
    _, _, _, yva, _, _ = data.muat()
    baris = [f"# Pencarian dan ablation AE (lipatan uji {a.lipatan}; hanya validasi)", "",
             f"Seed: {a.seeds}. Dibangkitkan oleh `ablasi.py`.", "",
             "| Kelompok | Konfigurasi | val_macro_f1 (rerata ± sb) | val_acc | durasi/run (s) |", "|---|---|---|---|---|"]
    for kel, nama, ubah in KONFIG:
        f1, acc, dur = [], [], []
        for s in a.seeds:
            t0 = time.time()
            pv, _, _, _ = run.latih_dan_prediksi(s, False, ubah)
            dur.append(time.time() - t0)
            m = metrik_klasifikasi(np.asarray(yva), pv)
            f1.append(m["macro_f1"]); acc.append(m["acc"])
        baris.append(f"| {kel} | {nama} | {np.mean(f1):.4f} ± {np.std(f1, ddof=1 if len(f1) > 1 else 0):.4f} | {np.mean(acc):.4f} | {np.mean(dur):.0f} |")
        print(baris[-1], flush=True)
    (Path(__file__).resolve().parent / "ablasi.md").write_text("\n".join(baris) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
