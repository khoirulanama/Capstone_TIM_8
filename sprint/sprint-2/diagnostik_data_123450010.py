"""Diagnostik mutu data Sprint 1 (kartu #24): di mana sinyal mur hilang? -> diagnostik-data-123450010.md

    py sprint/sprint-2/diagnostik_data_123450010.py

Aturan protokol: HANYA pemasangan latih dan validasi lipatan 0 yang dipakai (pemasangan uji lipatan 0
dikecualikan, ``--final`` tidak dijalankan). Data Sprint 1 dipakai apa adanya. Pembanding acak = 0,25.
Lima diagnostik:
  A. Konsistensi efek mur: RMS getaran per pemasangan x kecepatan x taraf mur; efek mur DALAM pemasangan
     dibanding selisih ANTAR pemasangan untuk taraf yang sama.
  B. Uji acak label: label mur diacak per blok (4! = 24 permutasi) pada data latih; seberapa jauh F1 nyata
     dari sebaran F1 permutasi.
  C. Sidik pemasangan: leave-one-blok-out; pemasangan dan mur mana yang lebih mudah dikenali.
  D. Modalitas: akselerasi saja / giroskop saja / semua; arus kipas dari daya.csv (tidak dipakai model).
  E. Mutu rekaman: pengaruh membuang 4 kondisi beramplitudo ekstrem (14, 87, 97, 98); jendela terbuang.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import manifest  # noqa: E402
from src.protokol import data, jendela  # noqa: E402

SEED = 1
OUTLIER = (14, 87, 97, 98)          # kondisi RMS ekstrem menurut data/CATATAN-SESI.md
PITA = [(1, 10), (10, 30), (30, 60), (60, 120), (120, 200)]   # Hz (jendela 1 detik = 1 Hz per bin)


def fitur(X: np.ndarray, kanal=range(6)) -> np.ndarray:
    X = X[:, list(kanal), :]
    X = X - X.mean(axis=2, keepdims=True)
    f = [X.std(axis=2)]
    sp = np.abs(np.fft.rfft(X, axis=2))
    for a, b in PITA:
        f.append(np.log1p(np.sqrt((sp[:, :, a:b] ** 2).mean(axis=2))))
    return np.concatenate(f, axis=1)


def rf() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1, class_weight="balanced")


def f1m(y, p) -> float:
    return float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0))


def lintas(F, y, ul, a, b, mask=None) -> float:
    """latih pada pemasangan a, nilai pada pemasangan b (lintas pemasangan)."""
    m = np.ones(len(y), bool) if mask is None else mask
    tr, va = (ul == a) & m, (ul == b) & m
    return f1m(y[va], rf().fit(F[tr], y[tr]).predict(F[va]))


def md_tabel(df: pd.DataFrame, indeks=True) -> str:
    try:
        return df.to_markdown(index=indeks)
    except ImportError:                      # paket tabulate tidak ada: tulis tabel markdown sendiri
        d = df.reset_index() if indeks else df
        kepala = "| " + " | ".join(map(str, d.columns)) + " |"
        garis = "|" + "---|" * len(d.columns)
        isi = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
        return "\n".join([kepala, garis, *isi])


def main() -> None:
    d = data._jendela(data.LANGKAH_EVAL)
    r_tr, r_va, r_te = data.peran_lipatan(0)
    dev = (d["ulangan"] == r_tr) | (d["ulangan"] == r_va)       # pemasangan uji TIDAK dipakai
    assert not np.any(d["ulangan"][dev] == r_te)
    X, y = d["X"][dev], d["y"][dev]
    ul, kond, kipas = d["ulangan"][dev], d["kondisi"][dev], d["kipas"][dev]
    blok = np.array([f"{u}-{b}" for u, b in zip(ul, d["blok"][dev])])
    F = fitur(X)
    k_ac = np.sqrt((X[:, :3, :] - X[:, :3, :].mean(axis=2, keepdims=True)).var(axis=2).sum(axis=1))
    out = [f"# Diagnostik mutu data Sprint 1 — jalur AE (Devi Rahayu, 123450010)", "",
           f"Dihasilkan oleh `sprint/sprint-2/diagnostik_data_123450010.py`. Data: `{manifest.baca()['sesi']}`, "
           f"lipatan 0. Hanya pemasangan **latih ({r_tr})** dan **validasi ({r_va})** yang dipakai; pemasangan uji "
           f"({r_te}) dan `--final` tidak disentuh. Jendela dev: {len(y)}. Pembanding acak: macro-F1 = 0,25. "
           "Pembanding fitur: simpangan baku per kanal + energi pita FFT (RF 100 pohon, seed 1); bukan model capstone.", ""]

    # ---- A
    df = pd.DataFrame({"ul": ul, "kipas": kipas, "mur": y, "rms": k_ac})
    med = df.groupby(["ul", "kipas", "mur"])["rms"].median().unstack("mur").round(1)
    med.index.names = ["pemasangan", "kipas"]
    out += ["## A. Konsistensi efek mur (RMS AC akselerasi, median per kondisi-jendela)", "", md_tabel(med.reset_index(), indeks=False), ""]
    baris, naik, total = [], 0, 0
    for kp in sorted(df["kipas"].unique()):
        sub = med.xs(kp, level="kipas")
        dalam = ((sub[3] - sub[0]) / sub[0]).round(2)                       # efek 0->3 mur per pemasangan
        antar = {t: round(float((sub[t].max() - sub[t].min()) / sub[t].min()), 2) for t in range(4)}
        for u in sub.index:
            total += 1
            naik += int(np.all(np.diff(sub.loc[u].values) > 0))
        baris.append({"kipas": kp, **{f"efek 0→3 mur, pemasangan {u}": float(dalam[u]) for u in dalam.index},
                      **{f"selisih antar-pemasangan, {t} mur": antar[t] for t in range(4)}})
    mt = pd.DataFrame(baris).set_index("kipas")
    out += ["Efek 0→3 mur DALAM satu pemasangan, dibandingkan dengan selisih ANTAR pemasangan untuk taraf yang sama "
            "(relatif terhadap nilai terkecil). Bila selisih antar-pemasangan ≥ efek mur, mur tidak bisa dibedakan dari "
            "variasi pemasangan.", "", md_tabel(mt.reset_index(), indeks=False), "",
            f"RMS naik monoton bersama jumlah mur pada **{naik} dari {total}** kombinasi (pemasangan × kecepatan).", ""]
    bandingkan = 0
    for kp in mt.index:
        efek = mt.loc[kp, [c for c in mt.columns if c.startswith("efek")]].abs().max()
        antar = mt.loc[kp, [c for c in mt.columns if c.startswith("selisih")]].max()
        bandingkan += int(antar >= efek)
    out += [f"Selisih antar-pemasangan terbesar ≥ efek mur terbesar pada **{bandingkan} dari {len(mt)}** kecepatan.", ""]

    # ---- B
    out += ["## B. Uji acak label per blok (24 permutasi)", "",
            "Latih pada satu pemasangan, nilai pada pemasangan lain (lintas pemasangan). Label mur pada 4 blok latih "
            "diacak dengan semua 24 permutasi; p = bagian permutasi (termasuk label asli) dengan F1 ≥ F1 nyata.", "",
            "| Arah | F1 nyata | rerata F1 permutasi | maks F1 permutasi | p |", "|---|---|---|---|---|"]
    for a, b in ((r_tr, r_va), (r_va, r_tr)):
        tr, va = ul == a, ul == b
        blok_tr = sorted(set(blok[tr]))
        peta_asli = {bl: int(y[tr][blok[tr] == bl][0]) for bl in blok_tr}
        asli = f1m(y[va], rf().fit(F[tr], y[tr]).predict(F[va]))
        hasil = []
        for perm in itertools.permutations(range(4)):
            peta = {bl: perm[peta_asli[bl]] for bl in blok_tr}
            yp = np.array([peta[x] for x in blok[tr]])
            hasil.append(f1m(y[va], rf().fit(F[tr], yp).predict(F[va])))
        hasil = np.array(hasil)
        p = float((hasil >= asli - 1e-12).mean())
        out.append(f"| latih {a} → nilai {b} | {asli:.3f} | {hasil.mean():.3f} | {hasil.max():.3f} | {p:.2f} |")
    out += ["", "p besar (> 0,05) berarti F1 nyata tidak bisa dibedakan dari label acak.", ""]

    # ---- C
    bl = sorted(set(blok))
    pem_true, pem_pred, mur_true, mur_pred = [], [], [], []
    for lepas in bl:
        te = blok == lepas
        tr = ~te
        pem_true.append(ul[te]); pem_pred.append(rf().fit(F[tr], ul[tr]).predict(F[te]))
        mur_true.append(y[te]); mur_pred.append(rf().fit(F[tr], y[tr]).predict(F[te]))
    pt, pp = np.concatenate(pem_true), np.concatenate(pem_pred)
    mt_, mp_ = np.concatenate(mur_true), np.concatenate(mur_pred)
    out += ["## C. Sidik pemasangan (leave-one-blok-out, 8 blok)", "",
            "| Yang ditebak | Akurasi | Acak |", "|---|---|---|",
            f"| pemasangan (2 kelas) | {accuracy_score(pt, pp):.3f} | 0,50 |",
            f"| taraf mur (4 kelas), macro-F1 | {f1m(mt_, mp_):.3f} | 0,25 |", "",
            "Akurasi pemasangan di atas 0,50 berarti ada ciri pemasangan yang terbawa lintas taraf mur; macro-F1 mur di bawah 0,25 "
            "berarti tebakan taraf mur dari pemasangan lain tidak lebih baik dari acak (pada data ini justru lebih buruk).", ""]

    # ---- D
    out += ["## D. Modalitas", "", "| Masukan | F1 latih→val | F1 val→latih | rerata |", "|---|---|---|---|"]
    for nama, kn in (("akselerasi (3 kanal)", [0, 1, 2]), ("giroskop (3 kanal)", [3, 4, 5]), ("semua 6 kanal", range(6))):
        Fk = fitur(X, kn)
        s1, s2 = lintas(Fk, y, ul, r_tr, r_va), lintas(Fk, y, ul, r_va, r_tr)
        out.append(f"| {nama} | {s1:.3f} | {s2:.3f} | {(s1+s2)/2:.3f} |")
    folder = AKAR / manifest.baca()["sesi"]
    lab = jendela.baca_label(folder / "label.csv")
    lab = lab[lab["ulangan"].isin([r_tr, r_va])]
    daya = pd.read_csv(folder / "daya.csv")
    daya = daya[daya["kanal"] == "kipas"]
    t, arus = daya["t_host"].to_numpy(), daya["arus_mA"].to_numpy()
    baris = []
    for r in lab.itertuples():
        i0, i1 = np.searchsorted(t, r.t_mulai + 1.0), np.searchsorted(t, r.t_selesai)
        seg = arus[i0:i1]
        if len(seg) > 10:
            baris.append({"kondisi": r.no, "ul": r.ulangan, "kipas": r.kipas, "mur": r.beban,
                          "arus_rata": float(seg.mean()), "arus_sb": float(seg.std())})
    A = pd.DataFrame(baris)
    medA = A.groupby(["ul", "kipas", "mur"])["arus_rata"].median().unstack("mur").round(1)
    medA.index.names = ["pemasangan", "kipas"]
    ca = ["kipas", "arus_rata", "arus_sb"]
    sa = []
    for a, b in ((r_tr, r_va), (r_va, r_tr)):
        tr, va = A["ul"] == a, A["ul"] == b
        sa.append(f1m(A.loc[va, "mur"].to_numpy(), rf().fit(A.loc[tr, ca], A.loc[tr, "mur"]).predict(A.loc[va, ca])))
    out += [f"| arus kipas `daya.csv` (per kondisi; bukan jendela IMU) | {sa[0]:.3f} | {sa[1]:.3f} | {np.mean(sa):.3f} |", "",
            "Median arus kipas rata-rata (mA) per pemasangan × kecepatan × taraf mur (`daya.csv` tidak dipakai model mana pun "
            f"di Sprint 1; {len(A)} kondisi dev):", "", md_tabel(medA.reset_index(), indeks=False), ""]

    # ---- E
    bersih = ~np.isin(kond, OUTLIER)
    s_all = np.mean([lintas(F, y, ul, a, b) for a, b in ((r_tr, r_va), (r_va, r_tr))])
    s_ber = np.mean([lintas(F, y, ul, a, b, bersih) for a, b in ((r_tr, r_va), (r_va, r_tr))])
    jendela.potong(folder, langkah=data.LANGKAH_EVAL)
    lap = jendela.potong.laporan
    out += ["## E. Mutu rekaman", "", "| Perlakuan | rerata F1 lintas pemasangan |", "|---|---|",
            f"| semua kondisi | {s_all:.4f} |", f"| tanpa kondisi {', '.join(map(str, OUTLIER))} | {s_ber:.4f} |", "",
            f"Jendela 1 detik terbuang otomatis (celah/sampel kurang): {lap['dibuang']} dari {lap['total']} "
            f"({100*lap['dibuang']/lap['total']:.1f}%) — seluruh sesi. Rincian per kondisi: `sprint/sprint-1/ringkasan-qc-123450010.md`.", ""]

    # ---- F
    out += ["## F. Satu kecepatan vs semua (V0 / V1)", "", "| Masukan | F1 latih→val | F1 val→latih | rerata |", "|---|---|---|---|"]
    for nama, m in [("V0 semua kecepatan", np.ones(len(y), bool))] + [(f"V1 hanya kipas {k}", kipas == k) for k in (255, 220, 160, 100)]:
        s1, s2 = lintas(F, y, ul, r_tr, r_va, m), lintas(F, y, ul, r_va, r_tr, m)
        out.append(f"| {nama} | {s1:.3f} | {s2:.3f} | {(s1+s2)/2:.3f} |")
    out.append("")

    teks = "\n".join(out)
    (Path(__file__).parent / "diagnostik-data-123450010.md").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()
