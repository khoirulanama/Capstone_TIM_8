"""Ablation Sprint 2 untuk jalur RNN/GRU (NIM 122450041).

Skrip ini **tidak** menggantikan ``run.py`` resmi.  Ia hanya menjalankan varian
ablation yang diminta pembimbing dan menyimpan ringkasan ke
``reports/sprint-2/``.  Data yang dipakai tetap data Sprint 1 apa adanya
(``data/MANIFEST.json`` tidak diubah).

Varian yang tersedia
--------------------
``s0``  Validasi lintas-pemasangan (protokol final Sprint 1; pembanding).
``s1``  Validasi dari pemasangan yang sama dengan latih, acak per kondisi
        (sengaja membocorkan; untuk menunjukkan hafalan pemasangan).
``c1``  Kelas biner 0 mur vs >=1 mur pada split lintas-pemasangan.
``v1``  Hanya kecepatan kipas 255 pada split lintas-pemasangan.

Contoh::

    python models/122450041/eksperimen.py --ablation s1 --seed 1
    python models/122450041/eksperimen.py --ablation c1 --seed 1
    python models/122450041/eksperimen.py --ablation v1 --seed 1
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common import manifest  # noqa: E402
from src.protokol import data  # noqa: E402
from run import (  # noqa: E402
    GRUKipas,
    atur_seed,
    macro_f1,
    normalisasi,
    siapkan_urut,
)

NIM = "122450041"
KELAS = ["0 mur", "1 mur", "2 mur", "3 mur"]


def f1_per_kelas(y: np.ndarray, p: np.ndarray, n_kelas: int) -> list[float]:
    hasil = []
    for c in range(n_kelas):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        hasil.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return [float(v) for v in hasil]


def latih_generik(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden: int,
    layers: int,
    dropout: float,
    patience: int,
    augmentasi: bool,
    bobot_kelas: bool,
    n_keluaran: int,
) -> tuple[np.ndarray, np.ndarray, torch.nn.Module, int, float, float]:
    """Latih GRU dengan pengaturan yang sama seperti ``run.py``.

    Mengembalikan ``(pred_val, prob_val, model, epoch_terbaik, f1_terbaik, durasi)``.
    """
    atur_seed(seed)
    t0 = time.time()
    Xtr_t = torch.from_numpy(np.asarray(Xtr, dtype=np.float32))
    Xva_t = torch.from_numpy(np.asarray(Xva, dtype=np.float32))
    ytr_t = torch.tensor(np.asarray(ytr, dtype=np.int64))
    yva_np = np.asarray(yva, dtype=np.int64).reshape(-1)

    model = GRUKipas(n_keluaran, hidden=hidden, layers=layers, dropout=dropout)

    bobot = None
    if bobot_kelas:
        kelas, jumlah = np.unique(ytr, return_counts=True)
        w = np.ones(n_keluaran, dtype=np.float32)
        for c, n_c in zip(kelas, jumlah):
            w[int(c)] = len(ytr) / (n_keluaran * float(n_c))
        bobot = torch.tensor(w)
    kriteria = nn.CrossEntropyLoss(weight=bobot)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=max(1, patience // 3)
    )

    rng = np.random.default_rng(seed)
    n = len(Xtr_t)
    terbaik = copy.deepcopy(model.state_dict())
    skor_terbaik = -float("inf")
    epoch_terbaik = 0
    sabar = 0

    for epoch in range(1, epochs + 1):
        model.train()
        idx = rng.permutation(n)
        total_loss = 0.0
        for awal in range(0, n, batch_size):
            pilih = idx[awal:awal + batch_size]
            xb = Xtr_t[pilih].clone()
            yb = ytr_t[pilih]
            if augmentasi:
                for j in range(len(xb)):
                    geser = int(rng.integers(-20, 21))
                    if geser:
                        xb[j] = torch.roll(xb[j], shifts=geser, dims=0)
                xb += torch.from_numpy(
                    rng.normal(0.0, 0.01, size=tuple(xb.shape)).astype(np.float32)
                )
            opt.zero_grad(set_to_none=True)
            loss = kriteria(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            total_loss += float(loss.item()) * len(pilih)

        model.eval()
        with torch.no_grad():
            keluar_val = model(Xva_t)
        pred_val_epoch = keluar_val.argmax(dim=1).numpy()
        skor = macro_f1(yva_np, pred_val_epoch)
        scheduler.step(skor)
        print(
            f"epoch {epoch:02d}/{epochs} loss={total_loss / n:.4f} "
            f"val_macro_f1={skor:.4f} lr={opt.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        if skor > skor_terbaik + 1e-6:
            skor_terbaik = skor
            epoch_terbaik = epoch
            terbaik = copy.deepcopy(model.state_dict())
            sabar = 0
        else:
            sabar += 1
        if sabar >= patience:
            print(f"[early-stop] kembali ke epoch {epoch_terbaik}")
            break

    model.load_state_dict(terbaik)
    model.eval()
    with torch.no_grad():
        logits = model(Xva_t)
        prob = torch.softmax(logits, dim=1).numpy()
    pred = prob.argmax(axis=1).astype(np.int64)
    return pred, prob, model, epoch_terbaik, float(skor_terbaik), time.time() - t0


def _normalisasi_per_kanal(
    Xtr: np.ndarray, Xva: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalisasi per kanal dari data latih saja, seperti ``data.muat()``."""
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    return ((Xtr - mu) / sd).astype(np.float32), ((Xva - mu) / sd).astype(np.float32)


def susun_s0():
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr = siapkan_urut(Xtr, "train")
    Xva = siapkan_urut(Xva, "val")
    Xtr, Xva, _, _, _ = normalisasi(Xtr, Xva, None)
    return Xtr, ytr, Xva, yva


def susun_s1(seed: int):
    """Validasi = jendela acak dari pemasangan (ulangan) yang sama dengan latih.

    Inilah protokol yang **sengaja salah** untuk final.  Tujuannya hanya
    memperlihatkan bahwa F1 tinggi dapat berasal dari kebocoran pemasangan.
    """
    r_tr, _, _ = data.peran_lipatan(0)
    d = data._jendela(data.LANGKAH_LATIH)  # jendela 0,5 dtk (tumpang tindih)
    pilih = d["ulangan"] == r_tr
    X = d["X"][pilih]
    y = d["y"][pilih]
    kondisi = d["kondisi"][pilih]

    rng = np.random.default_rng(seed)
    idx_latih: list[int] = []
    idx_val: list[int] = []
    for k in np.unique(kondisi):
        idx = np.flatnonzero(kondisi == k)
        rng.shuffle(idx)
        n_val = max(1, int(round(0.2 * len(idx))))
        idx_val.extend(idx[:n_val].tolist())
        idx_latih.extend(idx[n_val:].tolist())
    idx_latih = np.asarray(sorted(idx_latih))
    idx_val = np.asarray(sorted(idx_val))

    Xtr, Xva = _normalisasi_per_kanal(X[idx_latih], X[idx_val])
    Xtr = siapkan_urut(Xtr, "train")
    Xva = siapkan_urut(Xva, "val")
    Xtr, Xva, _, _, _ = normalisasi(Xtr, Xva, None)
    return Xtr, y[idx_latih], Xva, y[idx_val]


def susun_c1():
    Xtr, ytr, Xva, yva = susun_s0()
    return Xtr, (ytr > 0).astype(np.int64), Xva, (yva > 0).astype(np.int64)


def susun_v1():
    """Hanya kipas 255; split tetap lintas-pemasangan (lipatan 0)."""
    r_tr, r_va, _ = data.peran_lipatan(0)
    dtr = data._jendela(data.LANGKAH_LATIH)
    dva = data._jendela(data.LANGKAH_EVAL)
    mtr = (dtr["ulangan"] == r_tr) & (dtr["kipas"] == 255)
    mva = (dva["ulangan"] == r_va) & (dva["kipas"] == 255)
    Xtr, ytr = dtr["X"][mtr], dtr["y"][mtr]
    Xva, yva = dva["X"][mva], dva["y"][mva]
    Xtr, Xva = _normalisasi_per_kanal(Xtr, Xva)
    Xtr = siapkan_urut(Xtr, "train")
    Xva = siapkan_urut(Xva, "val")
    Xtr, Xva, _, _, _ = normalisasi(Xtr, Xva, None)
    return Xtr, ytr, Xva, yva


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablation", choices=["s0", "s1", "c1", "v1"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=8)
    a = ap.parse_args()

    if a.ablation == "s0":
        Xtr, ytr, Xva, yva = susun_s0()
        n_keluaran = 4
        keterangan = "lintas-pemasangan (protokol final)"
    elif a.ablation == "s1":
        Xtr, ytr, Xva, yva = susun_s1(a.seed)
        n_keluaran = 4
        keterangan = "dalam-pemasangan (val acak dari pemasangan latih; sengaja bocor)"
    elif a.ablation == "c1":
        Xtr, ytr, Xva, yva = susun_c1()
        n_keluaran = 2
        keterangan = "biner 0 mur vs >=1 mur, lintas-pemasangan"
    else:
        Xtr, ytr, Xva, yva = susun_v1()
        n_keluaran = 4
        keterangan = "hanya kipas 255, lintas-pemasangan"

    print(f"[{a.ablation}] {keterangan} | train={Xtr.shape} val={Xva.shape} "
          f"kelas_train={np.bincount(ytr, minlength=n_keluaran).tolist()} "
          f"kelas_val={np.bincount(yva, minlength=n_keluaran).tolist()}")

    pred, prob, model, epoch_terbaik, f1_terbaik, durasi = latih_generik(
        Xtr, ytr, Xva, yva,
        seed=a.seed, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
        hidden=a.hidden, layers=a.layers, dropout=a.dropout, patience=a.patience,
        augmentasi=True, bobot_kelas=True, n_keluaran=n_keluaran,
    )
    yva = np.asarray(yva, dtype=np.int64).ravel()
    acc = float((pred == yva).mean())
    f1 = macro_f1(yva, pred)
    per_kelas = f1_per_kelas(yva, pred, n_keluaran)

    label_kelas = KELAS if n_keluaran == 4 else ["0 mur", ">=1 mur"]
    print(f"[selesai] {a.ablation} seed={a.seed} acc={acc:.6f} macro_f1={f1:.6f} "
          f"epoch_terbaik={epoch_terbaik} durasi={durasi:.1f}s")
    for nama, nilai in zip(label_kelas, per_kelas):
        print(f"  F1 {nama}: {nilai:.4f}")

    out = AKAR / "reports" / "sprint-2"
    out.mkdir(parents=True, exist_ok=True)
    ringkas = {
        "ablation": a.ablation,
        "keterangan": keterangan,
        "seed": a.seed,
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "kelas_train": np.bincount(ytr, minlength=n_keluaran).tolist(),
        "kelas_val": np.bincount(yva, minlength=n_keluaran).tolist(),
        "val_acc": round(acc, 6),
        "val_macro_f1": round(f1, 6),
        "f1_per_kelas": {nama: round(v, 6) for nama, v in zip(label_kelas, per_kelas)},
        "epoch_terbaik": int(epoch_terbaik),
        "f1_terbaik_epoch": round(f1_terbaik, 6),
        "durasi_detik": round(durasi, 1),
        "konfigurasi": {
            "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout,
            "lr": a.lr, "batch_size": a.batch_size, "epochs": a.epochs,
            "augmentasi": True, "bobot_kelas": True,
        },
        "data_hash": manifest.data_hash(b"split:2026"),
    }
    path = out / f"ablation_{a.ablation}_seed{a.seed}.json"
    path.write_text(json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.save(out / f"pred_{a.ablation}_seed{a.seed}.npy", pred)
    print(f"[output] {path.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
