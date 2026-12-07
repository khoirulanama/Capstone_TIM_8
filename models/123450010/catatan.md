# Catatan model 123450010 — jalur AE (Devi Rahayu)

> **DRAF.** Bagian "alasan" di bawah adalah rancangan awal; ubah dengan kata-kata Anda sendiri setelah
> memahaminya dan setelah hasil pada data meja tersedia. Semua angka di sini harus berasal dari
> data meja (bukan data simulasi) dan dari `results/123450010/metrics.json` / `per_seed.json`.

## Rancangan
Autoencoder 1D-konvolusi (3 blok Conv1d + BatchNorm + ReLU, laten 16 dimensi, decoder transpos
simetris). Tahap 1: dipralatih tanpa label dengan rekonstruksi MSE dan derau Gauss pada masukan
(denoising). Tahap 2: encoder + kepala klasifikasi (BatchNorm → Dropout → Linear, 4 kelas) di-fine-tune
dengan cross-entropy; epoch dipilih dari macro-F1 validasi. Masukan: tensor (6, 400) dari `data.muat()`.

## Alasan optimizer
AdamW, lr 1e-3 (kepala 1e-2, encoder saat fine-tune 1e-4), weight decay 1e-2. Hipotesis awal: laju belajar
adaptif menangani skala kanal akselerasi/giroskop dan lapisan BatchNorm tanpa penjadwalan lr manual; bobot
decay terpisah dari gradien (AdamW) cocok untuk regularisasi pada data kecil. **Belum dibandingkan dengan
SGD+momentum** — bila ingin klaim "lebih baik", tambahkan percobaan di tabel pencarian.

## Regularisasi (≥ 1)
Derau masukan σ = 0,1 saat pralatih (denoising), weight decay, dropout 0,2 pada kepala, BatchNorm,
pemilihan epoch dengan validasi, dan jendela latih tumpang-tindih 50 % (augmentasi ringan).

## Pencarian hyperparameter
Tidak dijalankan di Sprint 2. Kartu #22 dan catatan pembimbing menyatakan bahwa semua jalur setara tebakan acak pada validasi
lintas pemasangan, dan menyetel hyperparameter tidak memenuhi DoD. `ablasi.py` (latent/lr/weight decay, A1–A3) tetap ada tetapi
belum dipakai pada data meja; tidak ada klaim dari skrip itu di laporan.

## Ablation Sprint 2 (dua ablation pilihan pembimbing; satu seed; hanya validasi lipatan 0; pembanding acak = 0,25)

### Ablation 2 — konsistensi efek mur (mutu data, bukan model)
Dihasilkan oleh `sprint/sprint-2/diagnostik_data_123450010.py` (pemasangan latih dan validasi lipatan 0). Rinci: `sprint/sprint-2/diagnostik-data-123450010.md`.

| Varian | Metrik | Hasil |
|---|---|---|
| M0 tabel RMS median 0/1/2/3 mur per pemasangan × kecepatan | RMS naik monoton bersama jumlah mur | 1 dari 8 kombinasi |
| M1 selisih antar-pemasangan vs efek mur dalam pemasangan | selisih antar-pemasangan terbesar ≥ efek 0→3 mur terbesar | 4 dari 4 kecepatan |

Kesimpulan: variasi antar-pemasangan sama besar atau lebih besar daripada efek mur pada semua kecepatan, sehingga sinyal beban tidak konsisten antar-pemasangan.

### Ablation 3 — satu kecepatan vs semua (model AE, konfigurasi akhir, seed 1)
Dihasilkan oleh `ablasi_sprint2.py` → `ablasi-sprint2.md`. Latih dan validasi sama-sama disaring ke kecepatan yang disebut.

| Varian | Jendela latih / val | val_macro_f1 | val_acc |
|---|---|---|---|
| V0 semua kecepatan | 1442 / 809 | 0,1921 | 0,2732 |
| V1 hanya kipas 255 | 344 / 204 | 0,2730 | 0,3235 |
| V1 hanya kipas 100 | 368 / 202 | 0,2175 | 0,2574 |

Kesimpulan: membatasi ke satu kecepatan tidak memberi sinyal mur yang konsisten (0,27 dan 0,22 dengan satu seed dan sekitar 200 jendela validasi, sehingga selisih dari 0,25 tidak bermakna); jadi masalahnya bukan "kecepatan mengacaukan", melainkan variasi pemasangan.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir = bawaan `run.py` (latent 16, derau 0,1, pralatih + fine-tune). Validasi lipatan 0 (lintas pemasangan), `data_hash`
`7a9fdbd8bfc6ef43e1a9c67599a24497`, `n_test = 0` (data uji tidak disentuh).
```bash
for s in 1 2 3; do py models/123450010/run.py --seed $s; done
```
Sumber: `results/123450010/per_seed.json`. Ukuran ONNX dan latensi belum diukur di Sprint 2 (`--ukur` tidak dijalankan).

| seed | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|
| 1 | 0,2732 | 0,1921 | 164 |
| 2 | 0,2571 | 0,2108 | 210 |
| 3 | 0,2855 | 0,2199 | 197 |
| rerata ± sb | 0,2719 ± 0,0143 | 0,2076 ± 0,0142 | |

Kesimpulan: macro-F1 0,208 ± 0,014 berada di bawah tebakan acak (0,25) pada protokol lintas pemasangan, jadi hasilnya setara acak. Ini konsisten
dengan diagnostik data (`sprint/sprint-2/diagnostik-data-123450010.md`): batasnya ada pada data (variasi pemasangan > efek mur), bukan pada arsitektur AE.

## Temuan awal pada DATA SIMULASI (bukan hasil capstone)
Untuk menguji kode saja: encoder beku + kepala linear sangat lemah (≈ 0,35 macro-F1), fine-tune ≈ 0,94.
Dugaan (belum diuji): MSE rekonstruksi didominasi sinyal beramplitudo besar, sehingga sinyal kecil kurang
terwakili di laten, padahal kelas ditentukan oleh amplitudo relatif terhadap frekuensi putar. Verifikasi
ulang pada data meja sebelum menjadi klaim di laporan.
