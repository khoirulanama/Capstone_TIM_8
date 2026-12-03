"""Periksa artefak Sprint 1 untuk 122450041 (tugas #14).

Memeriksa ulang tanpa melatih model:

1. berkas data di ``data/MANIFEST.json`` ada dan ``sha256`` label.csv cocok;
2. ``data_hash`` dihitung ulang dari data dan dibandingkan dengan
   ``results/122450041/metrics.json`` serta ``results/non_dl/metrics.json``;
3. skema ``metrics.json`` lengkap dan nilainya masuk akal;
4. ``pred_val.npy`` sepanjang ``n_val`` dan berisi label 0--3;
5. metrik di ``metrics.json`` dihitung ulang dari ``pred_val.npy`` memakai
   penilai tim (``src.common.evaluate``) supaya angkanya dapat dibuktikan.

Pemakaian (dari akar repo):
    .venv\\Scripts\\python.exe -X utf8 sprint/sprint-1/verifikasi_artefak_122450041.py
"""

from __future__ import annotations

import hashlib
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


def sha256_berkas(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for potongan in iter(lambda: f.read(1 << 20), b""):
            h.update(potongan)
    return h.hexdigest()


def main() -> int:
    print("== Pemeriksaan artefak Sprint 1 / 122450041 ==")
    print(f"akar repo : {AKAR}")

    # 1. Manifest dan berkas data.
    m = manifest.baca()
    print(f"MANIFEST  : {m.get('sumber', '-')}")
    print(f"sesi      : {m.get('sesi', '-')}")
    for nama in m["berkas"]:
        p = AKAR / nama
        periksa(p.exists(), f"berkas data ada: {nama} ({p.stat().st_size if p.exists() else 0} bita)")

    label = AKAR / "data/sesi-20261116-182908/label.csv"
    sha_label = sha256_berkas(label)
    print(f"sha256 label.csv : {sha_label}")
    periksa(
        sha_label == m.get("sha256_label"),
        f"sha256 label.csv sama dengan MANIFEST ({m.get('sha256_label', '-')})",
    )

    # 2. data_hash.
    hash_data = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    print(f"data_hash (split:{split.SEED_SPLIT}) : {hash_data}")
    metrik_path = AKAR / "results/122450041/metrics.json"
    hasil = json.loads(metrik_path.read_text("utf-8"))
    print(f"metrics.json      : {metrik_path.relative_to(AKAR)}")
    periksa(
        hasil.get("data_hash") == hash_data,
        f"metrics.json data_hash = {hasil.get('data_hash')} (sama dengan hitungan ulang)",
    )

    # 3. Skema metrics.json.
    wajib = {"metrik", "seed", "data_hash", "perangkat", "model", "n_val", "n_test"}
    periksa(wajib <= set(hasil), f"kunci wajib metrics.json lengkap: {sorted(wajib - set(hasil)) or 'tidak ada yang kurang'}")
    metrik = hasil.get("metrik", {})
    periksa({"val_acc", "val_macro_f1"} <= set(metrik), "metrik memuat val_acc dan val_macro_f1")
    periksa(hasil.get("seed") == 1, f"seed = {hasil.get('seed')} (seharusnya 1)")
    periksa(hasil.get("model") == "rnn", f"model = {hasil.get('model')} (jalur RNN)")
    periksa(0.0 <= metrik["val_acc"] <= 1.0, f"0 <= val_acc <= 1 ({metrik['val_acc']})")
    periksa(0.0 <= metrik["val_macro_f1"] <= 1.0, f"0 <= val_macro_f1 <= 1 ({metrik['val_macro_f1']})")

    # 4. pred_val.npy.
    pred_path = AKAR / "results/122450041/pred_val.npy"
    pred = np.load(pred_path)
    periksa(pred_path.exists(), f"pred_val.npy ada ({pred_path.relative_to(AKAR)})")
    periksa(pred.ndim == 1, f"pred_val 1 dimensi: bentuk {pred.shape}")
    periksa(pred.shape[0] == hasil.get("n_val"), f"panjang pred_val {pred.shape[0]} = n_val {hasil.get('n_val')}")
    periksa(
        np.issubdtype(pred.dtype, np.integer) and pred.min() >= 0 and pred.max() <= 3,
        f"isi pred_val berupa label 0--3 (dtype {pred.dtype}, min {pred.min()}, maks {pred.max()})",
    )

    # 5. Hitung ulang metrik dari prediksi + label protokol.
    metrik_ulang, ukuran = evaluate.nilai(str(pred_path))
    print(f"metrik hitung ulang : {json.dumps(metrik_ulang, ensure_ascii=False)}")
    periksa(ukuran["n_val"] == hasil.get("n_val"), f"n_val protokol {ukuran['n_val']} = metrics.json {hasil.get('n_val')}")
    for kunci in ("val_acc", "val_macro_f1"):
        beda = abs(metrik_ulang[kunci] - metrik[kunci])
        periksa(beda <= 1e-6, f"{kunci}: tercatat {metrik[kunci]:.6f}, hitung ulang {metrik_ulang[kunci]:.6f} (selisih {beda:.2e})")

    # 6. Pembanding non-DL memakai hash yang sama.
    non_dl_path = AKAR / "results/non_dl/metrics.json"
    non_dl = json.loads(non_dl_path.read_text("utf-8"))
    print(f"non_dl metrics.json : val_acc {non_dl['metrik']['val_acc']:.6f}, "
          f"val_macro_f1 {non_dl['metrik']['val_macro_f1']:.6f}, data_hash {non_dl['data_hash']}")
    periksa(non_dl.get("data_hash") == hash_data, "pembanding non-DL memakai data_hash yang sama")
    periksa(non_dl.get("seed") == 1, f"pembanding non-DL memakai seed {non_dl.get('seed')} (sama dengan RNN)")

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
