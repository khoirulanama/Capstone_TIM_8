"""Uji pemotong jendela dan pemisah data Tim 8 (kartu #24, DoD: "tidak ada satuan pemisahan
yang muncul di latih dan validasi sekaligus"; data_hash sama; data uji belum disentuh).

Jalankan dari akar repo:  py -m pytest tests -q

Uji ini memakai folder sesi yang ditunjuk ``data/MANIFEST.json`` (data asli, tidak di-commit).
Bila folder sesi belum ada di mesin ini, uji dilewati (skip), bukan gagal.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.common import manifest, split
from src.protokol import data

AKAR = manifest.AKAR
LIPATAN = [0, 1, 2]


def _perlu_data():
    m = manifest.baca()
    folder = AKAR / m.get("sesi", "")
    if not (folder / "imu.csv").exists() or not (folder / "label.csv").exists():
        pytest.skip(f"folder sesi {folder} belum ada di mesin ini")


@pytest.fixture(scope="module", autouse=True)
def _ada_data():
    _perlu_data()


@pytest.mark.parametrize("lipatan", LIPATAN)
def test_tidak_ada_satuan_pemisahan_di_dua_bagian(lipatan):
    """Blok, kondisi, dan pemasangan (ulangan) tidak boleh ada di latih+val, latih+uji, atau val+uji."""
    ringkas = data.periksa_pemisahan(lipatan)       # melempar AssertionError bila ada irisan
    assert set(ringkas) == {"latih", "val", "uji"}
    for bagian in ringkas.values():
        assert bagian["jendela"] > 0


@pytest.mark.parametrize("lipatan", LIPATAN)
def test_tiap_bagian_memuat_empat_taraf_mur(lipatan):
    _, ytr, _, yva, _, yte = data.muat(lipatan)
    for nama, y in (("latih", ytr), ("val", yva), ("uji", yte)):
        assert set(y.tolist()) == {0, 1, 2, 3}, f"{nama}: taraf {sorted(set(y.tolist()))}"


def test_peran_lipatan_adalah_permutasi_dan_uji_berbeda():
    peran = [data.peran_lipatan(k) for k in LIPATAN]
    for p in peran:
        assert sorted(p) == [0, 1, 2]               # latih, val, uji = tiga pemasangan berbeda
    assert sorted(p[2] for p in peran) == [0, 1, 2]  # tiap pemasangan jadi uji tepat sekali


@pytest.mark.parametrize("lipatan", LIPATAN)
def test_bentuk_dan_normalisasi(lipatan):
    Xtr, ytr, Xva, yva, Xte, yte = data.muat(lipatan)
    for X, y in ((Xtr, ytr), (Xva, yva), (Xte, yte)):
        assert X.ndim == 3 and X.shape[1:] == (6, 400) and len(X) == len(y)
        assert np.isfinite(X).all()
    # normalisasi dari data LATIH saja: rerata per kanal data latih ~0, simpangan baku ~1
    assert np.allclose(Xtr.mean(axis=(0, 2)), 0, atol=1e-3)
    assert np.allclose(Xtr.std(axis=(0, 2)), 1, atol=1e-2)


HASH_KARTU_24 = "7a9fdbd8bfc6ef43e1a9c67599a24497"   # data_hash tim di DoD kartu #24 (Sprint 2)


def _hash_tim() -> str:
    return manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())      # sama dengan evaluate.py


def test_data_hash_manifest_sama_dengan_kartu():
    """MANIFEST.json (empat berkas: aktuator, imu, label, rencana) menghasilkan data_hash di DoD kartu #24."""
    assert _hash_tim() == HASH_KARTU_24


def test_data_hash_hasil_anggota_seragam():
    """Tiap results/*/metrics.json sebaiknya memakai data_hash tim. Hasil yang masih memakai hash lama (Sprint 1,
    berkas MANIFEST: imu+label saja) belum dilatih ulang: dilaporkan sebagai PERINGATAN, bukan kegagalan, sampai
    setiap anggota menjalankan ulang jalurnya di Sprint 2. Hasil yang sudah ada tetapi memakai hash lain yang
    bukan hash lama Sprint 1 dianggap kesalahan."""
    HASH_SPRINT1 = "e952a9c409e0cba3252bf3ec1e64c656"
    hash_tim = _hash_tim()
    berkas = sorted((AKAR / "results").glob("*/metrics.json"))
    assert berkas, "belum ada results/*/metrics.json"
    basi, salah = {}, {}
    for b in berkas:
        h = json.loads(b.read_text("utf-8")).get("data_hash")
        if h == hash_tim:
            continue
        (basi if h == HASH_SPRINT1 else salah)[b.parent.name] = h
    assert not salah, f"data_hash tak dikenal: {salah}"
    if basi:
        warnings.warn(f"{len(basi)} hasil masih memakai data_hash Sprint 1 dan perlu dilatih ulang: {sorted(basi)}")


def test_data_uji_belum_disentuh():
    """Sprint 2: tidak ada hasil --final. metrics.json yang valid memuat n_test == 0."""
    for b in sorted((AKAR / "results").glob("*/metrics.json")):
        m = json.loads(b.read_text("utf-8"))
        assert m.get("n_test", 0) == 0, f"{b.parent.name}: n_test={m.get('n_test')} (data uji tersentuh?)"
