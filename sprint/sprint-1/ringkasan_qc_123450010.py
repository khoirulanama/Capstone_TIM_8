"""Ringkasan QC sesi untuk kartu #5: laju sampel, keseragaman amplitudo 0 mur antarblok,
dan dampak anomali pada jendela yang dipakai.

Jalankan dari akar repo (sesi diambil dari data/MANIFEST.json):
    py sprint/sprint-1/ringkasan_qc_123450010.py

Keluaran (di folder ini):
    ringkasan-qc-123450010.md   ringkasan yang dapat ditinjau
    kondisi-qc-123450010.csv    satu baris per kondisi (laju, celah, RMS, jendela dibuang)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from src.common import manifest, split  # noqa: E402
from src.protokol import data, jendela, periksa_mutu  # noqa: E402

KELUAR = Path(__file__).resolve().parent
AMBANG_FS = periksa_mutu.AMBANG_FS
AMBANG_RASIO = periksa_mutu.AMBANG_RASIO_0MUR

m = manifest.baca()
sesi = Path(sys.argv[1]) if len(sys.argv) > 1 else manifest.AKAR / m["sesi"]
keluarkan = tuple(m.get("keluarkan", []))
label = jendela.baca_label(sesi / "label.csv")
t, v = jendela.baca_imu(sesi / "imu.csv")
_, df = periksa_mutu.periksa(sesi, len(label), keluarkan, None)   # no, blok, ulangan, kipas, beban, fs, rms


def tabel(d: pd.DataFrame) -> str:
    kol = list(d.columns)
    baris = ["| " + " | ".join(map(str, kol)) + " |", "|" + "---|" * len(kol)]
    baris += ["| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(baris)


# --- jendela per kondisi (aturan sama dengan jendela.potong, langkah 1 detik) ---
isi = []
for r in label.itertuples():
    total = dibuang = 0
    s0 = r.t_mulai + 1.0
    while s0 + 1.0 <= r.t_selesai + 1e-6:
        total += 1
        i0 = np.searchsorted(t, s0, side="left")
        i1 = np.searchsorted(t, s0 + 1.0, side="left")
        tt = t[i0:i1]
        ok = len(tt) >= jendela.MIN_SAMPEL and np.max(np.diff(np.concatenate([[s0], tt, [s0 + 1.0]]))) <= jendela.MAKS_CELAH
        dibuang += int(not ok)
        s0 += 1.0
    j0, j1 = np.searchsorted(t, r.t_mulai), np.searchsorted(t, r.t_selesai)
    celah = float(np.diff(t[j0:j1]).max()) if j1 - j0 > 1 else float("nan")
    isi.append({"no": r.no, "jendela_total": total, "jendela_dibuang": dibuang, "celah_maks_detik": round(celah, 3)})
kond = df.merge(pd.DataFrame(isi), on="no")
kond["pemasangan"] = kond["ulangan"] + 1
kond["fs"] = kond["fs"].round(1)
kond["rasio_rms"] = (kond["rms"] / kond.groupby("kipas")["rms"].transform("median")).round(1)   # terhadap median kecepatan yang sama
kond["rms"] = kond["rms"].round(4)
kond[["no", "blok", "pemasangan", "kipas", "beban", "fs", "celah_maks_detik", "rms", "rasio_rms", "jendela_total", "jendela_dibuang"]].to_csv(
    KELUAR / "kondisi-qc-123450010.csv", index=False)

tot, drop = int(kond["jendela_total"].sum()), int(kond["jendela_dibuang"].sum())
rendah = kond[kond["fs"] < AMBANG_FS].sort_values("fs")
drop_rendah = int(rendah["jendela_dibuang"].sum())

K = []
K.append("# Ringkasan QC sesi (kartu #5)\n")
K.append(f"- Sesi: `{sesi.name}`; kondisi di label.csv: {len(label)}; kondisi dikeluarkan: {', '.join(map(str, keluarkan)) or 'tidak ada'}")
K.append(f"- data_hash: `{manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode())}`")
K.append("- Berkas per kondisi: `kondisi-qc-123450010.csv` (laju, celah terbesar, RMS, jendela dibuang)\n")

K.append("## 1. Laju sampel IMU per kondisi\n")
K.append(f"- Median {kond['fs'].median():.0f}/s, terendah {kond['fs'].min():.0f}/s, tertinggi {kond['fs'].max():.0f}/s (rencana 400/s; ambang masalah {AMBANG_FS}/s).")
K.append(f"- Kondisi di bawah {AMBANG_FS}/s: {len(rendah)} dari {len(kond)}.\n")
if len(rendah):
    K.append(tabel(rendah[["no", "blok", "pemasangan", "kipas", "beban", "fs", "celah_maks_detik", "jendela_dibuang", "jendela_total"]]
                   .rename(columns={"fs": "laju/s", "celah_maks_detik": "celah maks (s)", "jendela_dibuang": "jendela dibuang", "jendela_total": "jendela total"})))
    K.append("")

K.append("## 2. Keseragaman amplitudo '0 mur' antarpemasangan\n")
K.append("RMS AC akselerasi (satuan sama dengan imu.csv), median kondisi 0 mur, per kecepatan kipas dan pemasangan. "
         f"Rasio = terkecil/terbesar antarpemasangan; ambang {AMBANG_RASIO} adalah perkiraan, bukan angka pembimbing.\n")
nol = kond[kond["beban"] == 0].groupby(["kipas", "pemasangan"])["rms"].median().unstack()
rasio = nol.min(axis=1) / nol.max(axis=1)
t2 = nol.round(4).copy()
t2.columns = [f"pemasangan {c}" for c in t2.columns]
t2["rasio min/maks"] = rasio.round(2)
t2["status"] = np.where(rasio < AMBANG_RASIO, "PERINGATAN", "LULUS")
t2.insert(0, "kecepatan (PWM)", t2.index)
K.append(tabel(t2.reset_index(drop=True)))
K.append("")

K.append("## 2b. Kondisi dengan RMS jauh di atas kondisi lain\n")
tinggi = kond[kond["rasio_rms"] > 3].sort_values("rasio_rms", ascending=False)
K.append(f"Ambang: RMS lebih dari 3 kali median kecepatan kipas yang sama (angka 3 adalah perkiraan). Ditemukan {len(tinggi)} dari {len(kond)} kondisi.\n")
if len(tinggi):
    K.append(tabel(tinggi[["no", "blok", "pemasangan", "kipas", "beban", "rms", "rasio_rms", "celah_maks_detik", "jendela_total", "jendela_dibuang"]]))
    K.append("")
    K.append("Kondisi ini tidak dikeluarkan; jendelanya ikut dipakai. Belum diperiksa apakah lonjakan hanya beberapa sampel atau berlangsung sepanjang kondisi, dan belum diuji pengaruhnya pada normalisasi dan hasil model.\n")

K.append("## 3. Dampak anomali pada jendela yang dipakai\n")
K.append(f"- Jendela 1 detik (setelah 1 detik pertama tiap kondisi dibuang): {tot} terbentuk, {drop} dibuang otomatis ({100 * drop / tot:.1f}%) karena sampel kurang atau celah > {jendela.MAKS_CELAH} s.")
K.append(f"- Dari {drop} jendela yang dibuang, {drop_rendah} berasal dari {len(rendah)} kondisi berlaju rendah; sisanya {drop - drop_rendah} dari kondisi lain.")
K.append("- Tidak ada kondisi yang dikeluarkan; jendela berlubang dibuang, jendela yang lolos diinterpolasi ke 400 sampel (kondisi berlaju rendah lebih banyak diinterpolasi).\n")
d = jendela.potong(sesi, langkah=1.0, keluarkan=keluarkan)
sisa = pd.crosstab(d["ulangan"] + 1, d["y"])
sisa.index.name, sisa.columns = "pemasangan", [f"{c} mur" for c in sisa.columns]
sisa["total"] = sisa.sum(axis=1)
K.append("Jendela yang dipakai (uji/validasi, langkah 1 detik) per pemasangan dan taraf mur:\n")
K.append(tabel(sisa.reset_index()))
K.append("")
K.append("Peran tiap pemasangan di tiap lipatan (pemasangan ke-1..3):\n")
peran = []
for k in range(data.N_LIPATAN):
    tr, va, te = data.peran_lipatan(k)
    peran.append({"lipatan": k, "latih": tr + 1, "validasi": va + 1, "uji": te + 1})
K.append(tabel(pd.DataFrame(peran)))
K.append("")
if (rasio < AMBANG_RASIO).any():
    for kp in rasio[rasio < AMBANG_RASIO].index:
        baris = nol.loc[kp]
        K.append(f"- Kecepatan {kp}: RMS 0 mur terendah pada pemasangan {int(baris.idxmin())}, tertinggi pada pemasangan {int(baris.idxmax())}. "
                 f"Pemasangan {int(baris.idxmin())} menjadi data uji di lipatan "
                 f"{[x['lipatan'] for x in peran if x['uji'] == int(baris.idxmin())]}, "
                 f"validasi di lipatan {[x['lipatan'] for x in peran if x['validasi'] == int(baris.idxmin())]}, "
                 f"latih di lipatan {[x['lipatan'] for x in peran if x['latih'] == int(baris.idxmin())]}.")
K.append("\nBelum diuji: seberapa besar anomali ini mengubah hasil model (belum ada pengujian tanpa kondisi anomali).")

(KELUAR / "ringkasan-qc-123450010.md").write_text("\n".join(K) + "\n", encoding="utf-8")
print("\n".join(K))
print("\nditulis: ringkasan-qc-123450010.md dan kondisi-qc-123450010.csv")