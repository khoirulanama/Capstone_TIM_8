"""Ablation #1 (utama, diagnostik): lintas-pemasangan (S0, protokol resmi) vs dalam-pemasangan (S1).
S1: validasi diambil dari ULANGAN (pemasangan) yang SAMA dengan latih, bukan ulangan berbeda.
Tidak mengubah data.py ataupun split final tim. Satu seed cukup (diagnostik).

    python models/123450009/ablation_pemasangan.py --seed 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common.evaluate import macro_f1
from src.protokol import data

N_KELAS = 4
PANJANG_PATCH = 20
D_MODEL = 64
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.1
EPOCH = 8
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 0.01


def buat_model(n_kanal, panjang):
    import torch
    from torch import nn

    class TransformerPatch(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_patch = panjang // PANJANG_PATCH
            self.proj = nn.Linear(PANJANG_PATCH * n_kanal, D_MODEL)
            self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))
            self.pos = nn.Parameter(torch.randn(1, self.n_patch + 1, D_MODEL) * 0.02)
            lapis = nn.TransformerEncoderLayer(
                d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=4 * D_MODEL,
                dropout=DROPOUT, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(lapis, num_layers=N_LAYER, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(D_MODEL)
            self.kepala = nn.Linear(D_MODEL, N_KELAS)

        def forward(self, x):
            B = x.shape[0]
            x = x[:, : self.n_patch * PANJANG_PATCH]
            x = x.reshape(B, self.n_patch, -1)
            x = self.proj(x)
            x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1) + self.pos
            x = self.encoder(x)
            return self.kepala(self.norm(x[:, 0]))

    return TransformerPatch()


def ke_np(X):
    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] == 6 and X.shape[2] != 6:
        X = X.transpose(0, 2, 1)
    return X


def latih_dan_eval(Xtr, ytr, Xva, yva, seed):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    X = torch.from_numpy(ke_np(Xtr))
    y = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xva_t = torch.from_numpy(ke_np(Xva))

    model = buat_model(n_kanal=X.shape[2], panjang=X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    n = len(X)
    for ep in range(EPOCH):
        model.train()
        urut = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = urut[i:i + BATCH]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(1).numpy()
    f1 = macro_f1(np.asarray(yva), pred)
    acc = (pred == np.asarray(yva)).mean()
    return acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    lipatan = 0
    r_tr, r_va, r_te = data.peran_lipatan(lipatan)

    # S0: protokol resmi (lintas-pemasangan)
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat(lipatan=lipatan)
    acc0, f10 = latih_dan_eval(Xtr0, ytr0, Xva0, yva0, a.seed)
    print(f"[S0 lintas-pemasangan] val_acc={acc0:.4f} val_macro_f1={f10:.4f}  (ulangan latih={r_tr}, val={r_va})")

    # S1: dalam-pemasangan -- validasi diambil dari ULANGAN YANG SAMA dengan latih (r_tr)
    d_eval = data._jendela(data.LANGKAH_EVAL)
    Xva1, yva1, _ = data._ambil(d_eval, r_tr)

    Xtr_mentah, _, _, _, _, _ = data.muat(lipatan=lipatan, mentah=True)
    mu = Xtr_mentah.mean(axis=(0, 2), keepdims=True)
    sd = Xtr_mentah.std(axis=(0, 2), keepdims=True) + 1e-6
    Xva1 = ((np.asarray(Xva1, dtype=np.float32) - mu) / sd).astype(np.float32)

    acc1, f11 = latih_dan_eval(Xtr0, ytr0, Xva1, yva1, a.seed)
    print(f"[S1 dalam-pemasangan] val_acc={acc1:.4f} val_macro_f1={f11:.4f}  (ulangan latih=val={r_tr})")


if __name__ == "__main__":
    main()