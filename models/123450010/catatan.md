# Catatan model 123450010 — jalur AE (Devi Rahayu)

Catatan ini merangkum konfigurasi dan hasil AE pada data meja. Angka konfigurasi
akhir bersumber dari `results/123450010/metrics.json` dan `per_seed.json`.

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
Dihasilkan pada Sprint 2 dari data dev lipatan 0. Rinciannya ada di
[`reports/mutu-data.md`](../../reports/mutu-data.md).

| Varian | Metrik | Hasil |
|---|---|---|
| M0 tabel RMS median 0/1/2/3 mur per pemasangan × kecepatan | RMS naik monoton bersama jumlah mur | 1 dari 8 kombinasi |
| M1 selisih antar-pemasangan vs efek mur dalam pemasangan | rentang antar-pemasangan ≥ efek mur | 3 dari 4 kecepatan |

Kesimpulan: variasi antar-pemasangan menyamai atau melebihi efek mur pada sebagian besar kecepatan, sehingga sinyal beban belum konsisten lintas-pemasangan.

### Ablation 3 — satu kecepatan vs semua (model AE, konfigurasi akhir, seed 1)
Dihasilkan oleh skrip ablation Sprint 2; latih dan validasi sama-sama disaring
ke kecepatan yang disebut.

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
| 1 | 0,2621 | 0,2003 | 192,7 |
| 2 | 0,3498 | 0,2765 | 223,8 |
| 3 | 0,2151 | 0,2026 | 245,7 |
| rerata ± sb | 0,2756 ± 0,0684 | 0,2265 ± 0,0433 | |

Kesimpulan: rerata macro-F1 0,227 masih di bawah acuan acak seragam 0,25 dan
bervariasi besar antar-seed. Ini konsisten dengan diagnostik mutu data
([`reports/mutu-data.md`](../../reports/mutu-data.md)): AE belum membuktikan
generalisasi efek mur lintas-pemasangan.

## Temuan awal pada DATA SIMULASI (bukan hasil capstone)
Untuk menguji kode saja: encoder beku + kepala linear sangat lemah (≈ 0,35 macro-F1), fine-tune ≈ 0,94.
Dugaan (belum diuji): MSE rekonstruksi didominasi sinyal beramplitudo besar, sehingga sinyal kecil kurang
terwakili di laten, padahal kelas ditentukan oleh amplitudo relatif terhadap frekuensi putar. Verifikasi
ulang pada data meja sebelum menjadi klaim di laporan.
