"""Pemeriksaan artefak AE (kartu #18): results/123450010/metrics.json, pred_val.npy, per_seed.json.

Jalankan dari akar repo:
    py sprint/sprint-1/periksa_artefak_123450010.py

Keluaran: dicetak dan ditulis ke sprint/sprint-1/periksa-artefak-123450010.md
Tidak mengubah berkas hasil; hanya membaca, menghitung ulang, dan membandingkan.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = "123450010"
HASIL = manifest.AKAR / "results" / NIM
KELUAR = Path(__file__).resolve().parent / f"periksa-artefak-{NIM}.md"

baris: list[tuple[str, bool, str]] = []


def cek(nama: str, ok: bool, rinci: str) -> None:
    baris.append((nama, bool(ok), rinci))


m = json.loads((HASIL / "metrics.json").read_text("utf-8"))
metrik = m.get("metrik", {})

wajib = ["metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test", "durasi_detik"]
hilang = [k for k in wajib if k not in m]
cek("Skema metrics.json lengkap", not hilang, f"kunci: {', '.join(m)}" if not hilang else f"kunci hilang: {hilang}")
cek("Metrik berupa angka hingga", bool(metrik) and all(isinstance(v, (int, float)) and np.isfinite(v) for v in metrik.values()), json.dumps(metrik))

hash_baru = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
cek("data_hash berbentuk heksadesimal", bool(re.fullmatch(r"[0-9a-f]{32}", str(m.get("data_hash", "")))), str(m.get("data_hash")))
cek("data_hash sama dengan data tim (dihitung ulang dari data/MANIFEST.json)", m.get("data_hash") == hash_baru,
    f"metrics.json = {m.get('data_hash')}; dihitung ulang = {hash_baru}")

pred = np.load(HASIL / "pred_val.npy")
_, _, _, y_val, _, _ = data.muat()
cek("pred_val.npy sepanjang data validasi", len(pred) == len(y_val) == m.get("n_val"),
    f"pred_val {len(pred)}, y_val {len(y_val)}, n_val di metrics.json {m.get('n_val')}")

hitung = evaluate.metrik_klasifikasi(np.asarray(y_val), pred)
for k in ("acc", "macro_f1"):
    tercatat = metrik.get(f"val_{k}")
    cek(f"val_{k} dihitung ulang dari pred_val.npy", tercatat is not None and abs(hitung[k] - tercatat) < 1e-5,
        f"dihitung ulang = {hitung[k]:.6f}; tercatat = {tercatat}")

cek("Data uji belum dibuka (n_test = 0, tanpa metrik test_)", m.get("n_test") == 0 and not any(k.startswith("test_") for k in metrik),
    f"n_test = {m.get('n_test')}")

ps_path = HASIL / "per_seed.json"
ps = json.loads(ps_path.read_text("utf-8")) if ps_path.exists() else {}
seed = str(m.get("seed"))
cek("per_seed.json memuat seed yang sama dengan metrics.json", seed in ps and ps[seed].get("metrik") == metrik,
    f"seed di per_seed.json: {sorted(ps)}")
asing = [s for s in ps if s != seed]
cek("per_seed.json hanya berisi seed yang dijalankan pada data asli", not asing,
    "ya" if not asing else f"ada seed lain ({asing}) dengan metrik {[ps[s].get('metrik') for s in asing]}; pastikan bukan sisa data simulasi")

teks = ["# Pemeriksaan artefak AE (kartu #18)", "",
        f"- Berkas: `results/{NIM}/metrics.json`, `pred_val.npy`, `per_seed.json`",
        f"- Model {m.get('model')}, seed {m.get('seed')}, perangkat {m.get('perangkat')}, durasi {m.get('durasi_detik')} detik", "",
        "| Pemeriksaan | Status | Rincian |", "|---|---|---|"]
teks += [f"| {a} | {'LULUS' if b else 'GAGAL'} | {c} |" for a, b, c in baris]
KELUAR.write_text("\n".join(teks) + "\n", encoding="utf-8")
print("\n".join(teks))
print(f"\nditulis: {KELUAR.name}")
raise SystemExit(0 if all(b for _, b, _ in baris) else 1)