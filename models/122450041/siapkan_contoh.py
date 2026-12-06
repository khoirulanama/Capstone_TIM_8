"""Ambil 5 contoh validasi (bukan uji) untuk purwarupa B-min.

Membutuhkan ``models/122450041/artefak/model.pt`` hasil
``run.py --seed 1 --simpan-artefak``.

Output: ``models/122450041/artefak/contoh_val.npz`` berisi jendela validasi
mentah (sudah dinormalisasi per kanal oleh protokol), label, metadata, dan
prediksi PyTorch sebagai pembanding ONNX.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.protokol import data  # noqa: E402
from run import GRUKipas, normalisasi, siapkan_urut  # noqa: E402

ARTEFAK = AKAR / "models" / "122450041" / "artefak"


def main() -> None:
    simpan = torch.load(ARTEFAK / "model.pt", map_location="cpu", weights_only=True)
    model = GRUKipas(
        int(simpan["n_keluaran"]),
        hidden=int(simpan["hidden"]),
        layers=int(simpan["layers"]),
        dropout=float(simpan["dropout"]),
    )
    model.load_state_dict(simpan["state_dict"])
    model.eval()

    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr_s = siapkan_urut(Xtr, "train")
    Xva_s = siapkan_urut(Xva, "val")
    Xtr_s, Xva_s, _, mu, sd = normalisasi(Xtr_s, Xva_s, None)
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Xva_s)), dim=1).numpy()
    pred = prob.argmax(axis=1)

    # Satu contoh per kelas, ditambah satu contoh salah dengan keyakinan tinggi
    # (bila ada) agar tabel purwarupa memperlihatkan keraguan model.
    pilih: list[int] = []
    for c in range(4):
        idx = np.flatnonzero(yva == c)
        if len(idx):
            pilih.append(int(idx[0]))
    salah = np.flatnonzero(pred != yva)
    if len(salah):
        keyakinan = prob[salah].max(axis=1)
        kandidat = int(salah[np.argmax(keyakinan)])
        if kandidat not in pilih:
            pilih.append(kandidat)
    pilih = pilih[:5]

    meta = data.muat_meta(0)["val"]
    contoh = {k: np.asarray(v)[pilih] for k, v in meta.items()}
    np.savez_compressed(
        ARTEFAK / "contoh_val.npz",
        X=np.asarray(Xva[pilih], dtype=np.float32),      # (5, 6, 400), per-kanal
        y=np.asarray(yva[pilih], dtype=np.int64),
        pred_pt=np.asarray(pred[pilih], dtype=np.int64),
        prob_pt=np.asarray(prob[pilih], dtype=np.float32),
        mu=np.float32(mu),
        sd=np.float32(sd),
        idx_val=np.asarray(pilih, dtype=np.int64),
        **contoh,
    )

    ringkas = {
        "n_contoh": len(pilih),
        "idx_val": pilih,
        "label": np.asarray(yva[pilih]).tolist(),
        "pred_pt": np.asarray(pred[pilih]).tolist(),
        "prob_pt": np.round(prob[pilih], 6).tolist(),
        "meta": {k: np.asarray(v)[pilih].tolist() for k, v in meta.items()},
        "normalisasi_global": {"mean": float(mu), "std": float(sd)},
    }
    (ARTEFAK / "contoh_val.json").write_text(
        json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(ringkas, indent=2, ensure_ascii=False))
    print(f"[output] {ARTEFAK / 'contoh_val.npz'}")


if __name__ == "__main__":
    main()
