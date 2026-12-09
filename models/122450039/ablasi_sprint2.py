"""Ablasi CNN Sprint 2: split lintas-pemasangan vs dalam-pemasangan.

S1 sengaja diagnostik dan tidak mengubah split resmi pada metrics.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from run import AKAR, latih_dan_prediksi
from src.common import evaluate, manifest, split
from src.protokol import data


def main() -> None:
    seed = 1
    # Official S0: validation installation is held out from training.
    start = time.time()
    pred_s0, _ = latih_dan_prediksi(seed, False)
    np.save(AKAR / "reports" / "sprint-2" / "cnn_s0_seed1_pred.npy", pred_s0)
    _, _, _, y_s0, _, _ = data.muat()
    s0 = {"acc": evaluate.akurasi(y_s0, pred_s0),
          "macro_f1": evaluate.macro_f1(y_s0, pred_s0),
          "n_train": int(len(data.muat()[1])), "n_val": int(len(y_s0)),
          "seconds": round(time.time() - start, 1)}

    # Diagnostic S1: shuffle windows from the same installation across train/val.
    # Use the official evaluation windows so each sample is a distinct 1-second window.
    r_train, _, _ = data.peran_lipatan(0)
    windows = data._jendela(data.LANGKAH_EVAL)
    X, y, meta = data._ambil(windows, r_train)
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    # Keep each condition represented in both subsets; the condition/block identity
    # is deliberately shared to expose installation-specific leakage.
    for condition in np.unique(meta["kondisi"]):
        idx = np.flatnonzero(meta["kondisi"] == condition)
        idx = rng.permutation(idx)
        n_val = max(1, min(len(idx) - 1, int(round(len(idx) * 0.25))))
        val_indices.extend(idx[:n_val])
        train_indices.extend(idx[n_val:])
    train_indices = np.asarray(train_indices, dtype=int)
    val_indices = np.asarray(val_indices, dtype=int)
    Xtr, ytr, Xva, yva = X[train_indices], y[train_indices], X[val_indices], y[val_indices]

    # Monkey-patch only for this in-process training call; official data.py and
    # output metrics remain untouched. Return a harmless test array, never scored.
    original_loader = data.muat
    data.muat = lambda *args, **kwargs: (Xtr, ytr, Xva, yva, None, None)
    try:
        start = time.time()
        pred_s1, _ = latih_dan_prediksi(seed, False)
        np.save(AKAR / "reports" / "sprint-2" / "cnn_s1_seed1_pred.npy", pred_s1)
        s1 = {"acc": evaluate.akurasi(yva, pred_s1),
              "macro_f1": evaluate.macro_f1(yva, pred_s1),
              "n_train": int(len(ytr)), "n_val": int(len(yva)),
              "n_shared_conditions": int(len(np.intersect1d(meta["kondisi"][train_indices], meta["kondisi"][val_indices]))),
              "seconds": round(time.time() - start, 1)}
    finally:
        data.muat = original_loader

    report = {
        "protocol": "Sprint 2 diagnostic; no test evaluation",
        "seed": seed,
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "random_macro_f1_4_class": 0.25,
        "S0_cross_installation": s0,
        "S1_within_installation": s1,
        "note": "S1 deliberately shares installation and condition identities; it is not the final validation protocol.",
    }
    out = AKAR / "reports" / "sprint-2" / "ablation_cnn_s0_s1_seed1.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
