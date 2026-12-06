"""Inferensi ringan purwarupa B-min — GRU/ONNX, satu jendela getaran 1 detik.

Contoh::

    python models/122450041/inferensi.py
    python models/122450041/inferensi.py --n 5 --json-out reports/sprint-2/inferensi_contoh.json

Skrip ini memakai ONNX Runtime bila tersedia; bila tidak, ia jatuh ke
``onnx.reference.ReferenceEvaluator`` (lebih lambat, tetapi tetap berjalan).
Tidak ada klaim bahwa model layak dipakai untuk diagnosis: pada split
lintas-pemasangan F1 mendekati tebakan acak (lihat README).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
ARTEFAK = AKAR / "models" / "122450041" / "artefak"
ONNX = ARTEFAK / "gru_kipas.onnx"
CONTOH = ARTEFAK / "contoh_val.npz"
KELAS = ["0 mur", "1 mur", "2 mur", "3 mur"]


def _buat_sesi(path: Path):
    try:
        import onnxruntime as ort  # type: ignore

        opsi = ort.SessionOptions()
        opsi.intra_op_num_threads = 1
        opsi.inter_op_num_threads = 1
        sesi = ort.InferenceSession(str(path), sess_options=opsi,
                                    providers=["CPUExecutionProvider"])
        nama = sesi.get_inputs()[0].name

        def jalan(x: np.ndarray) -> np.ndarray:
            return sesi.run(None, {nama: x})[0]

        return jalan, f"onnxruntime {ort.__version__}"
    except Exception as e:  # onnxruntime tidak tersedia untuk Python ini
        from onnx.reference import ReferenceEvaluator

        sesi = ReferenceEvaluator(str(path))

        def jalan(x: np.ndarray) -> np.ndarray:
            return sesi.run(None, {"jendela": x})[0]

        return jalan, f"onnx.reference (fallback; onnxruntime tidak ada: {type(e).__name__})"


def _siapkan(X: np.ndarray, mu: float, sd: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None, ...]
    if X.shape[1] == 6 and X.shape[2] == 400:
        X = np.transpose(X, (0, 2, 1))
    if X.shape[1:] != (400, 6):
        raise ValueError(f"bentuk jendela {X.shape}, seharusnya (N, 6, 400) atau (N, 400, 6)")
    return ((X - mu) / sd).astype(np.float32)


def _ukur_latensi(jalan, x: np.ndarray, ulang: int) -> float:
    for _ in range(3):
        jalan(x)
    waktu = []
    for _ in range(ulang):
        t0 = time.perf_counter()
        jalan(x)
        waktu.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(waktu))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default=str(ONNX))
    ap.add_argument("--contoh", default=str(CONTOH))
    ap.add_argument("--npy", default=None, help="satu jendela .npy (6,400) atau (400,6)")
    ap.add_argument("--label", type=int, default=None, help="label untuk --npy")
    ap.add_argument("--n", type=int, default=5, help="jumlah contoh dari npz")
    ap.add_argument("--ulang", type=int, default=20, help="ulangan pengukuran latensi")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    onnx_path = Path(a.onnx)
    jalan, runtime = _buat_sesi(onnx_path)
    ukuran_kb = onnx_path.stat().st_size / 1024
    print(f"ONNX: {onnx_path.name} | {ukuran_kb:.1f} KB | runtime: {runtime}")

    if a.npy:
        X = np.load(a.npy)
        y = None if a.label is None else np.asarray([a.label])
        meta = {}
    else:
        d = np.load(a.contoh, allow_pickle=True)
        pilih = slice(0, min(a.n, len(d["y"])))
        X = d["X"][pilih]
        y = d["y"][pilih]
        mu, sd = float(d["mu"]), float(d["sd"])
        meta = {k: np.asarray(d[k])[pilih] for k in ("kondisi", "blok", "ulangan", "kipas")
                if k in d.files}
    if a.npy:
        d = np.load(a.contoh, allow_pickle=True)
        mu, sd = float(d["mu"]), float(d["sd"])

    Xn = _siapkan(X, mu, sd)
    logits = np.asarray(jalan(Xn), dtype=np.float64)
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    pred = prob.argmax(axis=1)

    latensi = _ukur_latensi(jalan, Xn[:1], a.ulang)
    print(f"latensi satu jendela di CPU: median {latensi:.2f} ms ({a.ulang} ulangan)")
    print(f"\n{'#':>2}  {'label':>7}  {'prediksi':>9}  {'keyakinan':>9}  keterangan")
    baris = []
    for i in range(len(pred)):
        label = None if y is None else int(y[i])
        ket = ""
        if label is not None:
            ket = "BENAR" if pred[i] == label else "SALAH"
        if meta:
            ket += f" | blok {int(meta['blok'][i])}, pasang {int(meta['ulangan'][i]) + 1}, kipas {int(meta['kipas'][i])}"
        print(f"{i + 1:>2}  {('?' if label is None else KELAS[label]):>7}  "
              f"{KELAS[int(pred[i])]:>9}  {prob[i, pred[i]]:>8.3f}  {ket}")
        baris.append({
            "i": i + 1,
            "label": None if label is None else KELAS[label],
            "prediksi": KELAS[int(pred[i])],
            "keyakinan": round(float(prob[i, pred[i]]), 6),
            "benar": None if label is None else bool(pred[i] == label),
            "meta": ({k: int(v[i]) for k, v in meta.items()} if meta else {}),
        })

    hasil = {
        "berkas_onnx": str(onnx_path.relative_to(AKAR)).replace("\\", "/"),
        "ukuran_kb": round(ukuran_kb, 1),
        "runtime": runtime,
        "latensi_ms_median": round(latensi, 3),
        "contoh": baris,
        "disclaimer": (
            "Prediksi hanya demonstrasi B-min. Pada split lintas-pemasangan "
            "macro-F1 validasi GRU ~0,18 (mendekati acak untuk 4 kelas); "
            "jangan dipakai sebagai diagnosis beban yang dapat diandalkan."
        ),
    }
    if a.json_out:
        out = Path(a.json_out)
        if not out.is_absolute():
            out = AKAR / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[output] {out.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
