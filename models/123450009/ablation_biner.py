"""Ablation #4 (diagnostik): kelas digabung jadi biner (0 mur vs >=1 mur).
Pakai split resmi (S0), 1 seed. TIDAK menulis results/123450009/metrics.json resmi.

    python models/123450009/ablation_biner.py --seed 1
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

N_KELAS = 2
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


def main():
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    Xtr, ytr, Xva, yva, _, _ = data.muat()   # protokol resmi (S0), tanpa --final
    ytr_bin = (np.asarray(ytr) >= 1).astype(np.int64)
    yva_bin = (np.asarray(yva) >= 1).astype(np.int64)

    X = torch.from_numpy(ke_np(Xtr))
    y = torch.from_numpy(ytr_bin)
    Xva_t = torch.from_numpy(ke_np(Xva))

    model = buat_model(n_kanal=X.shape[2], panjang=X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    n = len(X)
    for ep in range(EPOCH):
        model.train()
        urut = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = urut[i:i + BATCH]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep + 1}/{EPOCH}  loss={total / n:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(1).numpy()
    f1 = macro_f1(yva_bin, pred)
    acc = (pred == yva_bin).mean()
    print(f"[Ablation#4 biner] val_acc={acc:.4f} val_macro_f1={f1:.4f}")


if __name__ == "__main__":
    main()