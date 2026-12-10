"""Tulis ringkasan kesalahan validasi semua jalur dari pred_val.npy.

Tidak membaca atau mengevaluasi label data uji. Jalankan setelah ``run_all.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common import evaluate, manifest, split
from . import data

ROOT = Path(__file__).resolve().parents[2]
LABELS = ("0 mur", "1 mur", "2 mur", "3 mur")


def main() -> None:
    _, _, _, y_val, _, _ = data.muat()
    meta_val = data.muat_meta()["val"]
    speed = np.asarray(meta_val["kipas"]).ravel()
    if len(speed) != len(y_val):
        raise ValueError("metadata kecepatan tidak sejajar dengan label validasi")
    names = ["baseline", "non_dl"] + sorted(
        path.name for path in (ROOT / "models").iterdir()
        if path.is_dir() and (path / "run.py").exists()
    )
    rows = []
    speed_rows = []
    sections = []
    for name in names:
        folder = ROOT / "results" / name
        metric_path, pred_path = folder / "metrics.json", folder / "pred_val.npy"
        if not metric_path.exists() or not pred_path.exists():
            continue
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        pred = np.asarray(np.load(pred_path)).astype(np.int64).ravel()
        if len(pred) != len(y_val):
            raise ValueError(f"{name}: pred_val berisi {len(pred)}, label validasi {len(y_val)}")
        cm = np.zeros((4, 4), dtype=np.int64)
        for truth, guess in zip(np.asarray(y_val, dtype=np.int64), pred):
            if truth in range(4) and guess in range(4):
                cm[truth, guess] += 1
        accuracy = evaluate.akurasi(np.asarray(y_val), pred)
        f1 = evaluate.macro_f1(np.asarray(y_val), pred)
        data_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
        if metrics.get("data_hash") != data_hash:
            raise ValueError(f"{name}: data_hash berbeda dari MANIFEST")
        rows.append((name, int(metrics["seed"]), accuracy, f1))
        per_speed = {
            int(pwm): float(np.mean(pred[speed == pwm] == np.asarray(y_val)[speed == pwm]))
            for pwm in np.unique(speed)
        }
        speed_rows.append((name, int(metrics["seed"]), per_speed))
        header = "| Label benar \\ Prediksi | " + " | ".join(LABELS) + " |"
        rule = "|---|" + "---:|" * 4
        body = [f"| {LABELS[i]} | " + " | ".join(str(int(v)) for v in cm[i]) + " |" for i in range(4)]
        sections += [f"## {name} (seed {metrics['seed']})", "", header, rule, *body, ""]

    summary = [
        "| Jalur | Seed terakhir | Akurasi validasi | F1-makro validasi |",
        "|---|---:|---:|---:|",
    ]
    summary.extend(f"| {name} | {seed} | {acc:.4f} | {f1:.4f} |" for name, seed, acc, f1 in rows)
    speed_summary = [
        "| Jalur | Seed terakhir | PWM 100 | PWM 160 | PWM 220 | PWM 255 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    speed_summary.extend(
        f"| {name} | {seed} | " + " | ".join(f"{scores.get(pwm, float('nan')):.4f}" for pwm in (100, 160, 220, 255)) + " |"
        for name, seed, scores in speed_rows
    )
    text = "\n".join([
        "# Analisis kesalahan validasi", "",
        f"Data hash: `{manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode())}`. "
        "Analisis menggunakan validasi lipatan 0 "
        "dan prediksi seed terakhir yang disimpan di `results/<jalur>/pred_val.npy`. "
        "Data uji tidak dibaca.", "",
        *summary, "", "## Akurasi validasi per kecepatan", "",
        "Diagnostik seed terakhir; kelompok dibentuk dari metadata PWM untuk jendela validasi yang sama.",
        "", *speed_summary, "", "Matriks konfusi dihitung dengan baris sebagai label benar dan kolom sebagai prediksi.", "",
        *sections,
    ])
    out = ROOT / "reports" / "kesalahan.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"analisis kesalahan → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
