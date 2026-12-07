# Catatan Model RNN/GRU (NIM: 122450041)

Jalur: **RNN (GRU dua arah)**. Masukan protokol terbaru: IMU 6 kanal
(ax, ay, az, gx, gy, gz), jendela 1 detik, (N, 6, 400) → diubah menjadi urutan
(N, 400, 6). Normalisasi per kanal sudah dikerjakan `data.muat()` dari data latih saja.

## Alasan optimizer

- **Optimizer**: AdamW (`torch.optim.AdamW`), `lr=1e-3`, `weight_decay=1e-4`.
- **Alasan**: AdamW mengadaptasi laju pembelajaran per parameter dan memisahkan
  *weight decay* dari gradien (decoupled), sehingga regularisasi L2 tidak ikut
  diskalakan oleh momen adaptif. Pada GRU dengan 6 kanal masukan dan ~1.400 jendela
  latih, AdamW konvergen stabil tanpa tuning laju pembelajaran per layer.
- **Penjadwal**: `ReduceLROnPlateau(mode=max, factor=0.5, patience=2)` memantau
  macro-F1 validasi; laju diturunkan bila tidak membaik.
- **Gradient clipping**: norma 5.0 untuk mencegah ledakan gradien khas RNN.

## Regularisasi

1. **Dropout 0.25** di antara lapisan GRU (karena `num_layers=2`) dan sebelum
   lapisan linier keluaran.
2. **Weight decay 1e-4** (AdamW) pada seluruh parameter.
3. **Early stopping** patience 8 epoch berdasarkan macro-F1 validasi; bobot terbaik
   dikembalikan, bukan bobot epoch terakhir.
4. **Augmentasi data latih**: pergeseran fase acak ≤ 20 sampel (50 ms, sesuai sifat
   periodik getaran) dan noise Gaussian σ=0.01.
5. **Pembobotan kelas** pada cross-entropy (bobot berbanding terbalik dengan
   frekuensi kelas latih) agar kelas minoritas tidak diabaikan.

## Arsitektur

`GRUKipas`: GRU `input_size=6`, `hidden=64`, `num_layers=2`, `bidirectional=True`,
`batch_first=True`; penggabungan *mean pooling* + *max pooling* atas sumbu waktu,
`LayerNorm`, dropout 0.25, lalu `Linear(256 → 4)`.

## Pencarian hyperparameter (tabel)

Sprint 1 memakai konfigurasi awal agar jalur hidup pada data primer. Sprint 2
mempertahankan A1 karena ablation menunjukkan masalah utamanya bukan
hyperparameter, melainkan pemisahan data (lihat di bawah); konfigurasi lain
tidak dibuktikan lebih baik pada protokol lintas-pemasangan.

| Konfigurasi | hidden | layers | dropout | lr | batch | Val macro-F1 | Catatan |
|---|---:|---:|---:|---:|---:|---:|---|
| A1 (dipakai Sprint 1 & final) | 64 | 2 | 0.25 | 1e-3 | 64 | 0.1764 | seed 1, data primer, `--epochs 8` |
| A2 | — | — | — | — | — | — | tidak dijalankan: anggaran dipakai untuk ablation protokol |
| A3 | — | — | — | — | — | — | idem |

## Ablation Sprint 2 (>= 2)

Semua ablation memakai satu seed (seed 1), lipatan 0, anggaran 8 epoch, dan data
Sprint 1 apa adanya. Berkas bukti ada di `reports/sprint-2/`.

### 1. S0 vs S1 — lintas-pemasangan vs dalam-pemasangan (utama)

| Varian | Protokol validasi | n_val | val_acc | val_macro_f1 | F1 kelas 0/1/2/3 |
|---|---|---:|---:|---:|---|
| S0 | validasi = pemasangan berbeda dari latih (final) | 809 | 0.2522 | **0.1764** | 0.428 / 0.206 / 0.008 / 0.063 |
| S1 | validasi = jendela acak dari pemasangan latih (sengaja bocor) | 300 | 0.5333 | **0.5189** | 0.527 / 0.430 / 0.786 / 0.333 |

**Kesimpulan:** S1 jauh lebih tinggi karena jendela validasi berasal dari
pemasangan yang sama (bahkan tumpang-tindih dengan jendela latih). F1 tinggi
pada validasi seblok adalah hafalan pemasangan; protokol final **tetap S0**.

### 2. M0 vs M1 — konsistensi efek mur (utama, diagnostik mutu)

RMS = akselerasi tiga sumbu setelah DC per jendela dibuang. Tabel lengkap:
`reports/sprint-2/diagnostik_m0_rms_median.csv` dan `diagnostik_m1_efek.json`.

| Kecepatan | Selisih dalam pemasangan (efek mur) | Selisih antar-pemasangan (taraf sama) | Rasio dalam/antar |
|---:|---:|---:|---:|
| 100 | 4.60 | 4.50 | 1.022 |
| 160 | 4.63 | 4.91 | 0.944 |
| 220 | 4.82 | 8.00 | 0.603 |
| 255 | 9.95 | 29.59 | 0.336 |

**Kesimpulan:** pada 220–255 variasi antar-pemasangan lebih besar daripada
efek jumlah mur (rasio 0.60 dan 0.34), sehingga urutan RMS tidak konsisten
lintas-pemasangan—temuan Sprint 1 terbukti secara kuantitatif.

### 3. C0 vs C1 — kelas digabung (diagnostik kasar)

| Varian | Kelas | n_val | val_acc | val_macro_f1 | F1 0 mur / ≥1 mur |
|---|---|---:|---:|---:|---|
| C0 | 4 kelas | 809 | 0.2522 | 0.1764 | — |
| C1 | biner 0 vs ≥1 | 809 | 0.6242 | 0.4481 | 0.136 / 0.760 |

**Kesimpulan:** C1 tidak lebih baik dari tebakan: konstanta kelas mayoritas
memberi akurasi 0.748 dan macro-F1 0.428, sedangkan tebakan acak seragam
memberi macro-F1 ≈ 0.466. Akurasi C1 (0.624) di bawah konstanta mayoritas dan
F1 kelas 0 hanya 0.136; penggabungan kelas tidak menyelamatkan sinyal.

### 4. V0 vs V1 — semua kecepatan vs hanya 255 (opsional)

| Varian | Data | n_val | val_acc | val_macro_f1 | F1 0/1/2/3 |
|---|---|---:|---:|---:|---|
| V0 | semua kecepatan | 809 | 0.2522 | 0.1764 | 0.428 / 0.206 / 0.008 / 0.063 |
| V1 | hanya kipas 255 | 204 | 0.3137 | 0.2300 | 0.476 / 0.029 / 0.000 / 0.415 |

**Kesimpulan:** V1 tetap sekitar acak (0.23); membatasi kecepatan tidak
memperbaiki pemisahan lintas-pemasangan.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir = A1. Tiga seed dijalankan pada protokol S0 (bukan S1).
Data uji tidak dibuka. Tabel per seed ada di `results/122450041/per_seed.json`;
ringkasan:

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|---:|---:|---:|---:|
| 1 | 0.2522 | 0.1764 | 411.0 |
| 2 | 0.2633 | 0.1722 | 365.2 |
| 3 | 0.1916 | 0.1635 | 375.9 |
| **Rerata ± sb** | **0.2357 ± 0.0386** | **0.1707 ± 0.0066** | 384.0 ± 24.0 |

Pembanding pada split yang sama: baseline softmax `val_macro_f1 0.2011`,
Random Forest non-DL `0.1735`. Rerata RNN (0.1707) **di bawah** keduanya;
jadi RNN tidak terbukti lebih baik dari baseline/acak.

**Batas:** hasil ini setara baseline/acak; jangan diklaim sebagai model
diagnosis yang layak. Lihat `sprint/sprint-2/122450041.md` untuk diskusi.

## Uji kerangka pada data simulasi (tugas #13, 19 Nov 2026)

Tujuan: memastikan `run.py` memanggil `data.muat()`, menulis hasil lewat
`src.common.evaluate`, dan bentuk masukan/keluaran sesuai jenis tugas sebelum data
meja dipakai. Data simulasi dibangkitkan dengan
`python -m src.protokol.simulasi --keluar data/sesi-simulasi --tulis-manifest`
(96 kondisi, 12 detik, bukan data penelitian).

Perintah dan hasil (`python models/122450041/run.py --seed 1`, log lengkap di
`sprint/sprint-1/bukti-simulasi-122450041.log`):

| Butir | Nilai |
|---|---|
| Bentuk masukan `data.muat()` | train `(672, 400, 6)`, val `(352, 400, 6)`, test `(352, 400, 6)` |
| Bentuk urutan untuk GRU | `(N, 400, 6)` — 400 langkah waktu, 6 kanal IMU |
| Bentuk keluaran | 4 logits (klasifikasi 4 kelas: 0–3 mur) |
| `val_acc` / `val_macro_f1` | 1.0000 / 1.0000 |
| Durasi | 513,4 detik (CPU laptop) |
| `data_hash` simulasi | `51dbc6994ddc5b601f28d5bf8320d4d8` |

> Angka simulasi **bukan** hasil penelitian dan tidak boleh dibandingkan dengan metrik
> data primer. Setelah uji ini, `data/MANIFEST.json` dikembalikan ke sesi asli
> (`e952a9c4…`) dan artefak simulasi tidak menggantikan `results/122450041/metrics.json`.

## Hasil Sprint 1 — data primer meja (seed 1)

Perintah: `python models/122450041/run.py --seed 1` (lipatan 0, perangkat CPU laptop).

| Butir | Nilai |
|---|---|
| Data | IMU 6 kanal, sesi `sesi-20261116-182908` |
| Split | lipatan 0: latih 1.442 / validasi 809 / uji 807 jendela |
| `val_acc` | **0.252163** (0,2522) |
| `val_macro_f1` (metrik utama) | **0.176390** (0,1764) |
| Durasi pelatihan | 547,1 detik (≈ 9,1 menit; anggaran ≤ 20 menit) |
| `data_hash` | `e952a9c409e0cba3252bf3ec1e64c656` (saat Sprint 1) |
| Epoch | 8 (bawaan `run.py` di `main`) |

> **Riwayat:** PR #20 (19 Nov, `--epochs 30`, early stop epoch 13) mencatat
> `val_acc 0.2460` / `val_macro_f1 0.1990` / 832,7 detik. Commit `dc8fb25`
> (29 Nov) mengubah bawaan menjadi `--epochs 8` dan menjalankan ulang seluruh
> jalur lewat `run_all.py`; angka di tabel mengikuti artefak resmi di `main`.

> **Perubahan `data_hash` (7 Des 2026).** `MANIFEST` tim kini mencantumkan empat berkas
> (`aktuator.csv`, `imu.csv`, `label.csv`, `rencana.yaml`), sehingga `data_hash` menjadi
> `7a9fdbd8bfc6ef43e1a9c67599a24497`. Berkas yang dipakai melatih (`imu.csv`, `label.csv`)
> tidak berubah, jadi prediksi dan metrik sama; seluruh artefak Sprint 2 dijalankan ulang
> dengan hash baru, sedangkan angka Sprint 1 di atas tetap dicatat dengan hash lamanya sebagai riwayat.

Pembanding non-DL tim (fitur statistik + FFT + Random Forest, seed 1, data yang sama):

| Model | val_acc | val_macro_f1 |
|---|---:|---:|
| RNN/GRU (122450041) | 0.2522 | **0.1764** |
| Random Forest non-DL | 0.1953 | 0.1735 |

Analisis kesalahan (matriks konfusi validasi, baris = label, kolom = prediksi):

```
        pred 0  pred 1  pred 2  pred 3
0 mur     149      23      25       7
1 mur     150      47       2       5
2 mur      81     116       1       5
3 mur     112      66      13       7
```

Model condong memprediksi kelas 0–1; hanya 1 dari 203 jendela kelas 2 yang
diprediksi benar (dari 41 prediksi kelas 2). Ini konsisten dengan catatan sesi
bahwa getaran tidak naik rapi mengikuti jumlah mur dan variasi antar-pemasangan
lebih besar daripada pengaruh mur. Belum ada tuning/ablation; hasil ini bukan
estimasi akhir. Data uji **belum** dievaluasi.
