"""Diagnostik mutu getaran (M0/M1) — Sprint 2 jalur RNN, NIM 122450041.

M0: tabel RMS getaran median untuk 0/1/2/3 mur per pemasangan (``ulangan``)
    dan per kecepatan kipas.
M1: bandingkan selisih antar-taraf mur **di dalam** pemasangan dengan
    selisih **antar-pemasangan** untuk taraf yang sama.  Ini menjawab temuan
    Sprint 1: variasi pemasangan lebih besar daripada efek jumlah mur.

RMS dihitung dari tiga kanal akselerometer setelah rata-rata (DC) tiap
jendela dibuang, yaitu ``sqrt(mean(ax'^2 + ay'^2 + az'^2))``.  Data mentah
dipakai apa adanya; tidak ada pengambilan data ulang.

Pemakaian::

    python models/122450041/diagnostik.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

KELAS = ["0 mur", "1 mur", "2 mur", "3 mur"]


def rms_getaran(X: np.ndarray) -> np.ndarray:
    """RMS akselerasi 3 sumbu setelah komponen DC per jendela dibuang."""
    Z = np.asarray(X, dtype=np.float64)[:, :3, :]
    Z = Z - Z.mean(axis=2, keepdims=True)
    return np.sqrt(np.mean(np.sum(Z * Z, axis=1), axis=1))


def main() -> None:
    d = data._jendela(1.0)  # jendela 1 detik, tanpa tumpang-tindih
    rms = rms_getaran(d["X"])
    tabel = pd.DataFrame({
        "rms": rms,
        "beban": d["y"],
        "ulangan": d["ulangan"],
        "blok": d["blok"],
        "kipas": d["kipas"],
        "kondisi": d["kondisi"],
    })

    # ---------- M0: RMS median per (kecepatan, mur, pemasangan) ----------
    m0 = (tabel.groupby(["kipas", "beban", "ulangan"])["rms"]
          .median().unstack("ulangan").round(2))
    m0.columns = [f"pasang {int(c) + 1}" for c in m0.columns]
    m0.index = pd.MultiIndex.from_tuples(
        [(int(k), KELAS[int(b)]) for k, b in m0.index], names=["kipas", "mur"]
    )

    # ---------- M1: efek dalam vs antar pemasangan ----------
    median = (tabel.groupby(["kipas", "beban", "ulangan"])["rms"]
              .median().reset_index())
    baris = []
    for kipas, sub in median.groupby("kipas"):
        pivot = sub.pivot(index="beban", columns="ulangan", values="rms")
        # selisih antar-taraf mur di dalam satu pemasangan
        dalam = (pivot.max(axis=0) - pivot.min(axis=0))
        # selisih antar-pemasangan untuk taraf mur yang sama
        antar = (pivot.max(axis=1) - pivot.min(axis=1))
        baris.append({
            "kipas": int(kipas),
            "dalam_pemasangan_median": float(dalam.median()),
            "antar_pemasangan_median": float(antar.median()),
            "rasio_dalam_antar": float(dalam.median() / antar.median())
            if antar.median() else None,
            "rms_min": float(sub["rms"].min()),
            "rms_max": float(sub["rms"].max()),
        })
    m1 = pd.DataFrame(baris)
    m1["rasio_dalam_antar"] = m1["rasio_dalam_antar"].round(3)
    m1[["dalam_pemasangan_median", "antar_pemasangan_median"]] = (
        m1[["dalam_pemasangan_median", "antar_pemasangan_median"]].round(2)
    )

    out = AKAR / "reports" / "sprint-2"
    out.mkdir(parents=True, exist_ok=True)
    tabel.to_csv(out / "diagnostik_rms_jendela.csv", index=False)
    m0.to_csv(out / "diagnostik_m0_rms_median.csv")
    m1.to_csv(out / "diagnostik_m1_efek.csv", index=False)

    ringkas = {
        "n_jendela": int(len(tabel)),
        "n_kondisi": int(tabel["kondisi"].nunique()),
        "n_blok": int(tabel["blok"].nunique()),
        "n_pemasangan": int(tabel["ulangan"].nunique()),
        "rms_median_global": round(float(tabel["rms"].median()), 3),
        "m1": m1.to_dict(orient="records"),
        "catatan": (
            "RMS = akselerasi 3 sumbu setelah DC per jendela dibuang. "
            "M1 memakai jangkauan (maks-min) median RMS; rasio < 1 berarti "
            "variasi antar-pemasangan lebih besar daripada efek mur."
        ),
    }
    (out / "diagnostik_m1_efek.json").write_text(
        json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("=== M0: RMS median (m/s^2 relatif) ===")
    print(m0.to_string())
    print("\n=== M1: efek mur dalam vs antar pemasangan ===")
    print(m1.to_string(index=False))
    print(f"\n[output] {out.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
