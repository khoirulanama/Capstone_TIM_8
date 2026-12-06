"""Pemeriksaan artefak Sprint 2 jalur RNN/GRU (NIM 122450041).

Memeriksa tanpa melatih ulang: data_hash, metrics.json, pred_val.npy,
per_seed.json, berkas ablation/diagnostik, artefak ONNX, contoh validasi, dan
keluaran inferensi.  Jalankan dari akar repo::

    .venv\\Scripts\\python.exe -X utf8 sprint/sprint-2/verifikasi_artefak_122450041.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate, manifest, split  # noqa: E402

HASIL: list[tuple[bool, str]] = []


def periksa(syarat: bool, pesan: str) -> None:
    HASIL.append((bool(syarat), pesan))
    print(f"[{'LULUS' if syarat else 'GAGAL'}] {pesan}")


def main() -> int:
    print("== Pemeriksaan artefak Sprint 2 / 122450041 ==")
    hash_data = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    print(f"data_hash (split:{split.SEED_SPLIT}): {hash_data}")

    hasil = json.loads((AKAR / "results/122450041/metrics.json").read_text("utf-8"))
    periksa(hasil.get("data_hash") == hash_data,
            f"metrics.json data_hash = {hasil.get('data_hash')}")
    wajib = {"metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test"}
    periksa(wajib <= set(hasil), f"kunci metrics.json lengkap: {sorted(wajib - set(hasil)) or 'ya'}")
    periksa(hasil.get("model") == "rnn", f"model = {hasil.get('model')}")
    periksa(hasil.get("n_test") == 0, f"data uji belum dibuka: n_test={hasil.get('n_test')}")
    periksa({"val_acc", "val_macro_f1"} <= set(hasil.get("metrik", {})),
            "metrik memuat val_acc dan val_macro_f1")

    pred_path = AKAR / "results/122450041/pred_val.npy"
    pred = np.load(pred_path)
    periksa(pred.shape[0] == hasil.get("n_val"),
            f"panjang pred_val {pred.shape[0]} = n_val {hasil.get('n_val')}")
    metrik_ulang, ukuran = evaluate.nilai(str(pred_path))
    for kunci in ("val_acc", "val_macro_f1"):
        beda = abs(metrik_ulang[kunci] - hasil["metrik"][kunci])
        periksa(beda <= 1e-6,
                f"{kunci}: tercatat {hasil['metrik'][kunci]:.6f}, "
                f"hitung ulang {metrik_ulang[kunci]:.6f}")

    per_seed_path = AKAR / "results/122450041/per_seed.json"
    periksa(per_seed_path.exists(), "per_seed.json ada")
    if per_seed_path.exists():
        per_seed = json.loads(per_seed_path.read_text("utf-8"))
        periksa(set(per_seed) == {"1", "2", "3"},
                f"per_seed memuat seed 1,2,3: {sorted(per_seed)}")
        for s in ("1", "2", "3"):
            if s in per_seed:
                periksa(0.0 <= per_seed[s]["metrik"]["val_macro_f1"] <= 1.0,
                        f"seed {s}: val_macro_f1={per_seed[s]['metrik']['val_macro_f1']}")

    for nama in ("s0", "s1", "c1"):
        p = AKAR / f"reports/sprint-2/ablation_{nama}_seed1.json"
        periksa(p.exists(), f"ablation {nama.upper()} tercatat ({p.relative_to(AKAR)})")
        if p.exists():
            d = json.loads(p.read_text("utf-8"))
            periksa("val_macro_f1" in d, f"ablation {nama.upper()}: val_macro_f1 ada")
    for nama in ("diagnostik_m0_rms_median.csv", "diagnostik_m1_efek.csv",
                 "diagnostik_m1_efek.json"):
        p = AKAR / "reports/sprint-2" / nama
        periksa(p.exists(), f"diagnostik M0/M1 ada: {nama}")

    onnx_path = AKAR / "models/122450041/artefak/gru_kipas.onnx"
    periksa(onnx_path.exists(), f"ONNX ada ({onnx_path.relative_to(AKAR)})")
    if onnx_path.exists():
        import onnx
        onnx.checker.check_model(str(onnx_path))
        periksa(True, f"ONNX lolos checker; ukuran {onnx_path.stat().st_size / 1024:.1f} KB")

    contoh_path = AKAR / "models/122450041/artefak/contoh_val.npz"
    periksa(contoh_path.exists(), "contoh_val.npz ada")
    if contoh_path.exists():
        d = np.load(contoh_path)
        periksa(3 <= len(d["y"]) <= 5, f"jumlah contoh validasi {len(d['y'])} (3--5)")
        periksa(d["X"].shape[1:] == (6, 400), f"bentuk contoh {d['X'].shape}")

    inf_path = AKAR / "reports/sprint-2/inferensi_contoh.json"
    periksa(inf_path.exists(), "keluaran inferensi contoh ada")
    if inf_path.exists():
        inf = json.loads(inf_path.read_text("utf-8"))
        periksa(3 <= len(inf["contoh"]) <= 5,
                f"contoh inferensi {len(inf['contoh'])} (3--5)")
        periksa(inf.get("ukuran_kb", 0) > 0, f"ukuran ONNX tercatat {inf.get('ukuran_kb')} KB")
        periksa(inf.get("latensi_ms_median", 0) > 0,
                f"latensi tercatat {inf.get('latensi_ms_median')} ms")

    gagal = [p for ok, p in HASIL if not ok]
    print(f"\nRingkasan: {len(HASIL) - len(gagal)}/{len(HASIL)} pemeriksaan LULUS")
    if gagal:
        print("Yang gagal:")
        for p in gagal:
            print(f" - {p}")
        return 1
    print("Status: SEMUA LULUS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
