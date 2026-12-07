"""Ablation 3 Sprint 2 jalur AE (kartu #22): satu kecepatan kipas vs semua kecepatan -> ablasi-sprint2.md

    py models/123450010/ablasi_sprint2.py [--seed 1]

V0 = semua kecepatan (konfigurasi akhir, data Sprint 1 apa adanya).
V1 = hanya satu kecepatan kipas (255 = amplitudo terbesar; 100 = kecepatan yang paling baik terpisah pada
diagnostik RF di sprint/sprint-2/diagnostik-data-123450010.md). Latih DAN validasi disaring ke kecepatan itu.
Evaluasi: validasi lipatan 0 (lintas pemasangan), satu seed. Tidak menulis results/, tidak memakai data uji.
Acak = macro-F1 0,25.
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

LIPATAN = 0
MUAT_ASLI = data.muat          # disimpan sekali; pembungkus tidak boleh membungkus pembungkus


def saring_kecepatan(kipas: int | None):
    """Bungkus data.muat() agar hanya jendela dengan kecepatan ``kipas`` yang dikembalikan (None = semua)."""
    asli = MUAT_ASLI
    r_tr, r_va, _ = data.peran_lipatan(LIPATAN)
    k_tr = data._ambil(data._jendela(data.LANGKAH_LATIH), r_tr)[2]["kipas"]
    k_va = data._ambil(data._jendela(data.LANGKAH_EVAL), r_va)[2]["kipas"]

    def muat(*a, **kw):
        Xtr, ytr, Xva, yva, Xte, yte = asli(*a, **kw)
        if kipas is None:
            return Xtr, ytr, Xva, yva, Xte, yte
        mt, mv = k_tr == kipas, k_va == kipas
        return Xtr[mt], ytr[mt], Xva[mv], yva[mv], Xte[:0], yte[:0]      # data uji dikosongkan: tidak dipakai
    return muat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.environ["CAPSTONE_LIPATAN"] = str(LIPATAN)
    baris = ["# Ablation 3 jalur AE: satu kecepatan vs semua (lipatan 0, validasi lintas pemasangan)", "",
             f"Seed {a.seed}; dibangkitkan oleh `ablasi_sprint2.py`. Data uji tidak dipakai. Acak: macro-F1 = 0,25.", "",
             "| Varian | Latih (jendela) | Val (jendela) | val_macro_f1 | val_acc | durasi (s) |", "|---|---|---|---|---|---|"]
    for nama, kp in (("V0 semua kecepatan (konfigurasi akhir)", None), ("V1 hanya kipas 255", 255), ("V1 hanya kipas 100", 100)):
        data.muat = run.data.muat = saring_kecepatan(kp)
        _, ytr, _, yva, _, _ = data.muat()
        t0 = time.time()
        pv, _, _, _ = run.latih_dan_prediksi(a.seed, False, None)
        m = metrik_klasifikasi(np.asarray(yva), pv)
        baris.append(f"| {nama} | {len(ytr)} | {len(yva)} | {m['macro_f1']:.4f} | {m['acc']:.4f} | {time.time()-t0:.0f} |")
        print(baris[-1], flush=True)
    data.muat = run.data.muat = MUAT_ASLI
    (Path(__file__).resolve().parent / "ablasi-sprint2.md").write_text("\n".join(baris) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
