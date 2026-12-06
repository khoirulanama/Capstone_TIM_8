"""Ekspor artefak GRU (``model.pt``) ke ONNX untuk purwarupa B-min.

Jalankan setelah ``run.py --simpan-artefak``::

    python models/122450041/ekspor_onnx.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import GRUKipas  # noqa: E402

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

    contoh = torch.zeros(1, 400, 6, dtype=torch.float32)
    tujuan = ARTEFAK / "gru_kipas.onnx"
    torch.onnx.export(
        model,
        contoh,
        tujuan,
        input_names=["jendela"],
        output_names=["logits"],
        dynamic_axes={"jendela": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    onnx.checker.check_model(str(tujuan))
    ukuran_kb = tujuan.stat().st_size / 1024
    meta = {
        "berkas": str(tujuan.relative_to(AKAR)).replace("\\", "/"),
        "ukuran_kb": round(ukuran_kb, 1),
        "opset": 17,
        "masukan": ["batch", 400, 6],
        "keluaran": ["batch", int(simpan["n_keluaran"])],
        "kelas": simpan.get("kelas", []),
        "normalisasi_global": {"mean": simpan["mu"], "std": simpan["sd"]},
    }
    (ARTEFAK / "onnx_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[output] {tujuan.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")


if __name__ == "__main__":
    main()
