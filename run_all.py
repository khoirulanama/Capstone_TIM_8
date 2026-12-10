"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...] [--lanjutkan] [--tanpa-latih]

Menjalankan baseline dosen dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu
merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json`` dengan rerata dan
simpangan baku sampel antar-seed.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout

from src.common import manifest, split

AKAR = Path(__file__).resolve().parent


class _Tee:
    """Tulis keluaran ke terminal sekaligus ke berkas log."""
    def __init__(self, *tujuan):
        self.tujuan = tujuan

    def write(self, teks: str) -> int:
        for tujuan in self.tujuan:
            tujuan.write(teks)
            tujuan.flush()
        return len(teks)

    def flush(self) -> None:
        for tujuan in self.tujuan:
            tujuan.flush()


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    hasil = subprocess.run(perintah, check=True, cwd=AKAR, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if hasil.stdout:
        print(hasil.stdout, end="" if hasil.stdout.endswith("\n") else "\n", flush=True)


def _baca_hasil_seeds(nim: str, metrik_akhir: dict) -> list[dict]:
    """Baca metrik per-seed bila tersedia, dengan metadata dari metrics.json baku."""
    per_seed = AKAR / "results" / nim / "per_seed.json"
    if not per_seed.exists():
        return [metrik_akhir]
    hasil = json.loads(per_seed.read_text("utf-8"))
    return [
        {**metrik_akhir, "seed": int(seed), "metrik": nilai["metrik"],
         "durasi_detik": nilai.get("durasi_detik")}
        for seed, nilai in sorted(hasil.items(), key=lambda pasangan: int(pasangan[0]))
    ]


def _catat_per_seed(nim: str, hasil: dict) -> None:
    """Simpan checkpoint tiap seed agar komparasi dapat dilanjutkan setelah interupsi."""
    path = AKAR / "results" / nim / "per_seed.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data_seed = json.loads(path.read_text("utf-8")) if path.exists() else {}
    seed = str(hasil["seed"])
    catatan = data_seed.get(seed, {})
    catatan.update({"metrik": hasil["metrik"], "durasi_detik": hasil.get("durasi_detik")})
    data_seed[seed] = catatan
    path.write_text(json.dumps(data_seed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _hasil_seed_tersimpan(nim: str, seed: int, expected_hash: str) -> dict | None:
    """Pakai hasil lengkap yang sudah tersimpan bila split dan hash masih cocok."""
    metrics_path = AKAR / "results" / nim / "metrics.json"
    seeds_path = AKAR / "results" / nim / "per_seed.json"
    if not metrics_path.exists() or not seeds_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text("utf-8"))
    records = json.loads(seeds_path.read_text("utf-8"))
    record = records.get(str(seed))
    if metrics.get("data_hash") != expected_hash or not record or "metrik" not in record:
        return None
    return {**metrics, "seed": seed, "metrik": record["metrik"],
            "durasi_detik": record.get("durasi_detik")}


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--lanjutkan", action="store_true",
                    help="pakai seed yang tersimpan jika data_hash cocok; default menjalankan ulang")
    ap.add_argument("--tanpa-latih", action="store_true",
                    help="rakit tabel dari metrics.json yang sudah ada tanpa melatih ulang")
    a = ap.parse_args()
    expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

    baseline_ringkas: list[dict] = []
    baseline_path = AKAR / "results" / "baseline" / "metrics.json"
    if not a.tanpa_baseline and not a.tanpa_latih:
        for s in a.seeds:
            hasil = _hasil_seed_tersimpan("baseline", s, expected_hash) if a.lanjutkan and not a.final else None
            if hasil:
                print(f"pakai hasil baseline seed {s} dari per_seed.json (hash cocok)")
            else:
                jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(s)])
                hasil = json.loads(baseline_path.read_text("utf-8"))
            baseline_ringkas.append(hasil)
            _catat_per_seed("baseline", hasil)
    elif baseline_path.exists():
        baseline_ringkas = _baca_hasil_seeds("baseline", json.loads(baseline_path.read_text("utf-8")))
    rf_ringkas: list[dict] = []
    rf_script = AKAR / "models" / "122450039" / "non_dl.py"
    if rf_script.exists() and not a.tanpa_latih:
        for s in a.seeds:
            hasil = _hasil_seed_tersimpan("non_dl", s, expected_hash) if a.lanjutkan and not a.final else None
            if hasil:
                print(f"pakai hasil non-DL seed {s} dari per_seed.json (hash cocok)")
            else:
                jalankan([sys.executable, str(rf_script), "--seed", str(s)])
                hasil = json.loads((AKAR / "results" / "non_dl" / "metrics.json").read_text("utf-8"))
            rf_ringkas.append(hasil)
            _catat_per_seed("non_dl", hasil)
    elif (AKAR / "results" / "non_dl" / "metrics.json").exists():
        rf_ringkas = _baca_hasil_seeds("non_dl", json.loads((AKAR / "results" / "non_dl" / "metrics.json").read_text("utf-8")))
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                    and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    ringkas: dict[str, list[dict]] = {}
    for m in anggota:
        if not a.tanpa_latih:
            for s in a.seeds:
                hasil = _hasil_seed_tersimpan(m.name, s, expected_hash) if a.lanjutkan and not a.final else None
                if hasil:
                    print(f"pakai hasil {m.name} seed {s} dari per_seed.json (hash cocok)")
                else:
                    perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
                    if a.final and s == a.seeds[-1]:
                        perintah.append("--final")
                    jalankan(perintah)
                    hasil = json.loads((AKAR / "results" / m.name / "metrics.json").read_text("utf-8"))
                ringkas.setdefault(m.name, []).append(hasil)
                _catat_per_seed(m.name, hasil)
        else:
            hasil_path = AKAR / "results" / m.name / "metrics.json"
            if hasil_path.exists():
                ringkas[m.name] = _baca_hasil_seeds(m.name, json.loads(hasil_path.read_text("utf-8")))

    semua_hasil = baseline_ringkas + rf_ringkas
    semua_hasil += [h for daftar in ringkas.values() for h in daftar]
    sumber_metrics = []
    if baseline_ringkas:
        sumber_metrics.append("results/baseline/metrics.json")
    if rf_ringkas:
        sumber_metrics.append("results/non_dl/metrics.json")
    sumber_metrics.extend(f"results/{nim}/metrics.json" for nim, daftar in ringkas.items() if daftar)
    print("sumber metrics.json:", ", ".join(sumber_metrics))
    hashes = {h.get("data_hash") for h in semua_hasil}
    if hashes != {expected_hash}:
        raise SystemExit(
            "data_hash tidak seragam / tidak cocok dengan data saat ini: "
            f"expected={expected_hash}, ditemukan={sorted(str(h) for h in hashes)}. "
            "Jalankan ulang semua komponen pada environment dan data yang sama."
        )
    print(f"data_hash bersama ({len(semua_hasil)} hasil): {expected_hash}")

    from statistics import mean, stdev

    def rerata_sb(daftar: list[dict], metrik: str) -> str:
        values = [float(h["metrik"][metrik]) for h in daftar if metrik in h.get("metrik", {})]
        if not values:
            return "—"
        sd = stdev(values) if len(values) > 1 else 0.0
        return f"{mean(values):.4f} ± {sd:.4f}"

    baris = ["| NIM | Model | seed | val_acc (rerata ± SB) | val_macro_f1 (rerata ± SB) | test_acc | data_hash | durasi rerata (s) | perangkat |",
            "|---|---|---|---|---|---|---|---:|---|"]

    def tambah_baris(nim: str, model: str, daftar: list[dict]) -> None:
        if not daftar:
            return
        seeds = ", ".join(str(h["seed"]) for h in daftar)
        test_acc = rerata_sb(daftar, "test_acc")
        durations = [float(h["durasi_detik"]) for h in daftar if h.get("durasi_detik") is not None]
        durasi = f"{mean(durations):.1f}" if len(durations) == len(daftar) else "—"
        h = daftar[0]
        baris.append(f"| {nim} | {model} | {seeds} | {rerata_sb(daftar, 'val_acc')} | "
                     f"{rerata_sb(daftar, 'val_macro_f1')} | {test_acc} | `{h['data_hash']}` | "
                     f"{durasi} | {h.get('perangkat', '')} |")

    tambah_baris("baseline", "softmax NumPy", baseline_ringkas)
    tambah_baris("non_dl", "random_forest", rf_ringkas)
    for nim, daftar in ringkas.items():
        tambah_baris(nim, daftar[0].get("model", ""), daftar)
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n"
                   f"`data_hash` bersama: `{expected_hash}`\n\n" + "\n".join(baris) + "\n", encoding="utf-8")
    print("tabel komparasi →", out.relative_to(AKAR))


if __name__ == "__main__":
    (AKAR / "reports").mkdir(exist_ok=True)
    log = AKAR / "reports" / "run_all.log"
    with log.open("a", encoding="utf-8") as berkas:
        print(f"\n=== run_all mulai {datetime.now().astimezone().isoformat(timespec='seconds')} ===", file=berkas, flush=True)
        with redirect_stdout(_Tee(sys.stdout, berkas)), redirect_stderr(_Tee(sys.stderr, berkas)):
            try:
                _main()
            except BaseException as e:
                print(f"run_all gagal: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                raise
            finally:
                print(f"=== run_all selesai {datetime.now().astimezone().isoformat(timespec='seconds')} ===", flush=True)
