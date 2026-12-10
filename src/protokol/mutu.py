"""Buat laporan mutu amplitudo RMS antar-pemasangan dari data dev.

Memakai pemasangan latih dan validasi lipatan 0 saja. Pemasangan uji tidak dibaca.
Jalankan: ``python -m src.protokol.mutu``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common import manifest
from . import data


def _markdown(table: pd.DataFrame, index: bool = False) -> str:
    try:
        return table.to_markdown(index=index)
    except ImportError:
        frame = table.reset_index() if index else table
        head = "| " + " | ".join(map(str, frame.columns)) + " |"
        rule = "|" + "---|" * len(frame.columns)
        rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
        return "\n".join([head, rule, *rows])


def main() -> None:
    # Quality analysis uses only dev installations; the held-out test installation is excluded.
    r_train, r_val, r_test = data.peran_lipatan(0)
    windows = data._jendela(data.LANGKAH_EVAL)
    use = np.isin(windows["ulangan"], [r_train, r_val])
    assert not np.any(windows["ulangan"][use] == r_test)
    x = np.asarray(windows["X"][use], dtype=np.float64)[:, :3, :]
    x -= x.mean(axis=2, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(x * x, axis=1), axis=1))
    table = pd.DataFrame({
        "pemasangan": windows["ulangan"][use] + 1,
        "kipas_pwm": windows["kipas"][use],
        "mur": windows["y"][use],
        "rms": rms,
    })
    med = table.groupby(["pemasangan", "kipas_pwm", "mur"], as_index=False)["rms"].median()
    m0 = med.pivot(index=["pemasangan", "kipas_pwm"], columns="mur", values="rms")
    m0.columns = [f"{int(c)} mur" for c in m0.columns]
    m0 = m0.reset_index().round(3)

    rows = []
    monotonic = total = 0
    for speed, part in med.groupby("kipas_pwm"):
        pivot = part.pivot(index="mur", columns="pemasangan", values="rms").sort_index()
        within = pivot.loc[3] - pivot.loc[0]
        between_by_load = pivot.max(axis=1) - pivot.min(axis=1)
        effect = float(within.abs().median())
        between = float(between_by_load.median())
        for installation in pivot.columns:
            total += 1
            monotonic += int(bool(np.all(np.diff(pivot[installation].to_numpy()) > 0)))
        rows.append({
            "kipas_pwm": int(speed),
            "efek_mur_0_ke_3_median_dalam_blok": effect,
            "rentang_median_antar_blok": between,
            "rasio_efek_mur_terhadap_antar_blok": effect / between if between else np.nan,
        })
    m1 = pd.DataFrame(rows).round(3)
    count_ge = int((m1["rentang_median_antar_blok"] >= m1["efek_mur_0_ke_3_median_dalam_blok"]).sum())
    monotonic_text = f"{monotonic} dari {total}"
    conclusion = (
        f"Rentang RMS antar-pemasangan setidaknya sebesar efek 0→3 mur pada "
        f"{count_ge} dari {len(m1)} kecepatan. RMS naik monoton pada {monotonic_text} "
        "kombinasi pemasangan × kecepatan. Data dev ini belum menunjukkan efek mur "
        "yang konsisten lintas-pemasangan."
    )
    text = "\n".join([
        "# Mutu data: amplitudo getaran antar-pemasangan", "",
        f"Sumber: `{manifest.baca()['sesi']}`. "
        f"Analisis hanya memakai pemasangan dev lipatan 0 (latih {r_train + 1}, "
        f"validasi {r_val + 1}); pemasangan uji {r_test + 1} tidak dipakai. "
        "RMS dihitung dari tiga kanal akselerometer setelah offset DC per jendela dihilangkan.", "",
        "## M0 — median RMS per jumlah mur, kecepatan, dan pemasangan", "",
        _markdown(m0), "",
        "## M1 — efek mur dalam pemasangan dibanding variasi antar-pemasangan", "",
        "Efek mur adalah magnitudo selisih median RMS 0→3 mur dalam satu pemasangan; "
        "variasi antar-pemasangan adalah median rentang RMS antar-pemasangan pada taraf mur yang sama.", "",
        _markdown(m1), "",
        "## Temuan", "", conclusion, "",
        "Ini pemeriksaan mutu pada data yang tersedia, bukan klaim performa model. "
        "Data uji tidak dibuka dan tidak ada pengambilan data ulang.", "",
    ])
    out = Path(__file__).resolve().parents[2] / "reports" / "mutu-data.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"laporan mutu → {out.relative_to(Path(__file__).resolve().parents[2])}")


if __name__ == "__main__":
    main()
