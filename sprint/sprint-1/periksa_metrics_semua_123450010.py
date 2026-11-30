"""Pemeriksaan validitas metrics.json untuk SEMUA jalur tim (kartu #3, Demo Sprint 1).

Jalankan dari akar repo, setelah `git pull origin main` supaya hasil semua anggota ikut:
    py sprint/sprint-1/periksa_metrics_semua_123450010.py

Tiap folder results/<nama>/ diperiksa: skema metrics.json, data_hash sama dengan data tim,
panjang pred_val.npy sama dengan data validasi, metrik dihitung ulang dari pred_val.npy, dan
data uji belum dibuka. Tidak mengubah berkas hasil siapa pun.
Keluaran: dicetak dan ditulis ke sprint/sprint-1/periksa-metrics-semua.md
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

KELUAR = Path(__file__).resolve().parent / "periksa-metrics-semua.md"
hash_tim = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
_, _, _, y_val, _, _ = data.muat()
y_val = np.asarray(y_val)
WAJIB = ["metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test", "durasi_detik"]

baris = []
for folder in sorted(p for p in (manifest.AKAR / "results").iterdir() if p.is_dir()):
    catatan = []
    mp = folder / "metrics.json"
    if not mp.exists():
        baris.append((folder.name, "-", "-", "-", "-", "-", "-", "GAGAL", "tidak ada metrics.json"))
        continue
    try:
        m = json.loads(mp.read_text("utf-8"))
    except json.JSONDecodeError as e:
        baris.append((folder.name, "-", "-", "-", "-", "-", "-", "GAGAL", f"metrics.json bukan JSON valid: {e}"))
        continue
    metrik = m.get("metrik", {}) if isinstance(m.get("metrik"), dict) else {}
    hilang = [k for k in WAJIB if k not in m]
    if hilang:
        catatan.append(f"kunci hilang: {hilang}")
    if not metrik or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in metrik.values()):
        catatan.append("metrik bukan angka hingga")
    h = str(m.get("data_hash", ""))
    sama_hash = h == hash_tim
    if not re.fullmatch(r"[0-9a-f]{32}", h):
        catatan.append("data_hash bukan heksadesimal 32 karakter")
    elif not sama_hash:
        catatan.append(f"data_hash {h} berbeda dari data tim {hash_tim}")
    if m.get("n_test") != 0 or any(k.startswith("test_") for k in metrik):
        catatan.append("data uji tampak sudah dibuka")
    n_ok, hitung_ok = False, False
    pp = folder / "pred_val.npy"
    if not pp.exists():
        catatan.append("pred_val.npy tidak ada")
    else:
        pred = np.load(pp)
        n_ok = len(pred) == len(y_val) == m.get("n_val")
        if not n_ok:
            catatan.append(f"panjang pred_val {len(pred)}, y_val {len(y_val)}, n_val {m.get('n_val')}")
        else:
            hit = evaluate.metrik_klasifikasi(y_val, pred)
            hitung_ok = all(metrik.get(f"val_{k}") is not None and abs(hit[k] - metrik[f"val_{k}"]) < 1e-5 for k in ("acc", "macro_f1"))
            if not hitung_ok:
                catatan.append(f"metrik tercatat {metrik} berbeda dari hitung ulang {({k: round(v, 6) for k, v in hit.items()})}")
    ok = not catatan
    baris.append((folder.name, m.get("model", "-"), m.get("seed", "-"), "ya" if sama_hash else "tidak",
                  "ya" if n_ok else "tidak", "ya" if hitung_ok else "tidak",
                  metrik.get("val_macro_f1", "-"), "LULUS" if ok else "GAGAL", "; ".join(catatan) or "-"))

teks = ["# Pemeriksaan metrics.json semua jalur (kartu #3)", "",
        f"data_hash tim (dihitung dari data/MANIFEST.json): `{hash_tim}`; data validasi: {len(y_val)} jendela (lipatan 0).", "",
        "| Folder hasil | Model | Seed | data_hash sama | pred_val sesuai | Metrik cocok hitung ulang | val_macro_f1 | Status | Catatan |",
        "|---|---|---|---|---|---|---|---|---|"]
teks += ["| " + " | ".join(str(x) for x in b) + " |" for b in baris]
KELUAR.write_text("\n".join(teks) + "\n", encoding="utf-8")
print("\n".join(teks))
print(f"\nditulis: {KELUAR.name}")
raise SystemExit(0 if all(b[7] == "LULUS" for b in baris) else 1)