"""Periksa metrics.json Sprint 1 dan prediksi validasi dari data primer."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = ("122450039", "122450041", "123450009", "123450010", "baseline", "non_dl")
KELUAR = Path(__file__).resolve().parent / "periksa-artefak-sprint1.md"
expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
_, _, _, y_val, _, _ = data.muat()
baris: list[tuple[str, str, str, bool, str]] = []


def cek(nama: str, h: dict, pred: np.ndarray, m: dict, rincian: str) -> None:
    folder = "baseline" if nama == "baseline" else "non_dl" if nama == "non_dl" else nama
    wajib = {"metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test", "durasi_detik"}
    checks = [
        ("Skema lengkap", wajib.issubset(h), f"kunci={','.join(h)}"),
        ("Metrik finite", bool(m) and all(isinstance(v, (int, float)) and np.isfinite(v) for v in m.values()), json.dumps(m)),
        ("Hash sesuai data primer", h.get("data_hash") == expected_hash and re.fullmatch(r"[0-9a-f]{32}", str(h.get("data_hash", ""))) is not None, str(h.get("data_hash"))),
        ("Prediksi validasi cocok ukuran", len(pred) == len(y_val) == h.get("n_val"), f"pred={len(pred)}, y_val={len(y_val)}, n_val={h.get('n_val')}"),
        ("val_acc cocok hitung ulang", abs(m.get("val_acc", float("inf")) - evaluate.metrik_klasifikasi(y_val, pred)["acc"]) < 1e-5, f"tercatat={m.get('val_acc')}; hitung={evaluate.metrik_klasifikasi(y_val, pred)['acc']:.6f}"),
        ("val_macro_f1 cocok hitung ulang", abs(m.get("val_macro_f1", float("inf")) - evaluate.metrik_klasifikasi(y_val, pred)["macro_f1"]) < 1e-5, f"tercatat={m.get('val_macro_f1')}; hitung={evaluate.metrik_klasifikasi(y_val, pred)['macro_f1']:.6f}"),
        ("Data uji belum dibuka", h.get("n_test") == 0 and not any(k.startswith("test_") for k in m), f"n_test={h.get('n_test')}; test metrics={any(k.startswith('test_') for k in m)}"),
    ]
    for label, ok, detail in checks:
        baris.append((folder, str(h.get("model", "")), label, bool(ok), detail))
    if folder == "123450010":
        ps = json.loads((AKAR / "results" / folder / "per_seed.json").read_text("utf-8"))
        ok = str(h.get("seed")) in ps and ps[str(h["seed"])].get("metrik") == m
        baris.append((folder, "ae", "per_seed cocok seed dan metrik", ok, f"seed tersimpan={sorted(ps)}"))


for nim in NIM:
    path = AKAR / "results" / nim / "metrics.json"
    h = json.loads(path.read_text("utf-8"))
    pred = np.load(path.parent / "pred_val.npy")
    cek(nim, h, pred, h.get("metrik", {}), "")

semua_lulus = all(x[3] for x in baris)
teks = ["# Pemeriksaan artefak Sprint 1", "",
        f"Data primer: `data_hash` dihitung ulang = `{expected_hash}`; validasi berisi {len(y_val)} jendela.",
        "Semua `metrics.json` dibandingkan dengan `pred_val.npy` dan label validasi dari `data.muat()`.", "",
        "| NIM | Model | Pemeriksaan | Status | Rincian |", "|---|---|---|---|---|"]
teks.extend(f"| {nim} | {model} | {label} | {'LULUS' if ok else 'GAGAL'} | {detail} |" for nim, model, label, ok, detail in baris)
teks += ["", f"Hasil keseluruhan: **{'LULUS' if semua_lulus else 'GAGAL'}** ({sum(x[3] for x in baris)}/{len(baris)} pemeriksaan)."]
KELUAR.write_text("\n".join(teks) + "\n", encoding="utf-8")
print("\n".join(teks))
print(f"\nditulis: {KELUAR.relative_to(AKAR)}")
raise SystemExit(0 if semua_lulus else 1)
