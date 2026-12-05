"""Ablation RF S0/S1 (lintas vs dalam-pemasangan) untuk pembanding non-DL (#23).
Tidak mengubah protokol resmi. Satu seed cukup (diagnostik).

    python models/123450009/ablation_pemasangan_rf.py --seed 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common.evaluate import macro_f1
from src.protokol import data

N_PITA = 5


def ke_np(X):
    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] == 6 and X.shape[2] != 6:
        X = X.transpose(0, 2, 1)
    return X


def fitur(X):
    X = ke_np(X)
    rms = np.sqrt((X ** 2).mean(axis=1))
    puncak = np.abs(X).max(axis=1)
    kurt = kurtosis(X, axis=1)
    spek = np.abs(np.fft.rfft(X - X.mean(axis=1, keepdims=True), axis=1)) ** 2
    pita = np.array_split(np.arange(spek.shape[1])[1:], N_PITA)
    energi = np.stack([spek[:, idx, :].sum(axis=1) for idx in pita], axis=1)
    energi = np.log1p(energi).reshape(len(X), -1)
    f = np.concatenate([rms, puncak, np.nan_to_num(kurt), energi], axis=1)
    return f.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    lipatan = 0
    r_tr, r_va, r_te = data.peran_lipatan(lipatan)

    # S0: protokol resmi (lintas-pemasangan)
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat(lipatan=lipatan)
    clf = RandomForestClassifier(n_estimators=300, random_state=a.seed, n_jobs=-1)
    clf.fit(fitur(Xtr0), np.asarray(ytr0))
    pred0 = clf.predict(fitur(Xva0))
    f10 = macro_f1(np.asarray(yva0), pred0)
    acc0 = (pred0 == np.asarray(yva0)).mean()
    print(f"[S0 lintas-pemasangan] val_acc={acc0:.4f} val_macro_f1={f10:.4f}  (ulangan latih={r_tr}, val={r_va})")

    # S1: dalam-pemasangan -- validasi dari ULANGAN YANG SAMA dengan latih
    d_eval = data._jendela(data.LANGKAH_EVAL)
    Xva1, yva1, _ = data._ambil(d_eval, r_tr)

    Xtr_mentah, _, _, _, _, _ = data.muat(lipatan=lipatan, mentah=True)
    mu = Xtr_mentah.mean(axis=(0, 2), keepdims=True)
    sd = Xtr_mentah.std(axis=(0, 2), keepdims=True) + 1e-6
    Xva1 = ((np.asarray(Xva1, dtype=np.float32) - mu) / sd).astype(np.float32)

    pred1 = clf.predict(fitur(Xva1))
    f11 = macro_f1(np.asarray(yva1), pred1)
    acc1 = (pred1 == np.asarray(yva1)).mean()
    print(f"[S1 dalam-pemasangan] val_acc={acc1:.4f} val_macro_f1={f11:.4f}  (ulangan latih=val={r_tr})")


if __name__ == "__main__":
    main()