# Catatan model 123450009

## Alasan optimizer
Saya memakai AdamW (lr=1e-3, weight_decay=0.01). Transformer punya banyak
parameter dengan skala gradien yang berbeda-beda (proyeksi patch, atensi,
feed-forward, kepala klasifikasi), sehingga laju belajar adaptif per parameter
pada Adam lebih stabil daripada SGD yang memakai satu laju belajar untuk semua.
AdamW dipilih dibanding Adam biasa karena weight decay dipisahkan dari
pembaruan gradien, sehingga regularisasinya bekerja sebagaimana mestinya
dan tidak ikut diskalakan oleh statistik adaptif. Ini pilihan awal; pilihan
akhir akan dibandingkan dengan SGD dan Adam pada data meja.

## Regularisasi
- Dropout 0,1 pada setiap lapis encoder.
- Weight decay 0,01 melalui AdamW.
- Normalisasi per kanal dengan statistik dari data latih saja.
Data meja relatif kecil, sehingga model rawan overfitting. Pengaruh dropout
dan weight decay akan diuji di ablation.

## Pencarian hyperparameter (tabel)
| Konfigurasi | lr | batch | dropout | epoch | d_model | patch | lapis | catatan |
|---|---|---|---|---|---|---|---|---|
| awal | 1e-3 | 64 | 0,1 | 8 | 64 | 20 | 2 | belum diuji di data meja |

## Ablation (>= 2) — Sprint 2

| Ablation | Varian | val_acc | val_macro_f1 |
|---|---|---|---|
| #1 Lintas vs dalam-pemasangan | S0 (protokol resmi) | 0.2015 | 0.1759 |
| #1 Lintas vs dalam-pemasangan | S1 (dalam-pemasangan) | 0.8804 | 0.8799 |
| #4 Kelas digabung (biner) | 0 mur vs ≥1 mur | 0.5167 | 0.4054 |

**Ablation #1 (utama):** F1-makro melonjak dari 0,176 (S0) ke 0,880 (S1) saat validasi diambil dari pemasangan yang sama dengan latih — bukti kuat model menghafal karakteristik pemasangan sensor, bukan pola beban sebenarnya. Protokol resmi (lintas-pemasangan) sudah benar dan wajib dipertahankan; ini menjelaskan mengapa tim dengan split per-blok bisa terlihat "sempurna" secara semu.

**Ablation #4:** disederhanakan jadi biner, akurasi (51,67%) tetap di bawah strategi tebak-mayoritas (±75% bila distribusi 25/75) — menguatkan bahwa keterbatasan ada pada data/pemasangan, bukan arsitektur model.

## Hasil RF (pembanding non-DL, #8)

**Baseline RF (seed 1, data primer meja, 16 Nov 2026):**
- val_acc = 0.241
- val_macro_f1 = 0.222

Hasil ini mendekati tebakan acak (0.25 untuk 4 kelas). Dari pemeriksaan RMS getaran
sebelumnya, amplitudo '0 mur' sampai '3 mur' pada kecepatan kipas yang sama ternyata
hampir sama — jadi fitur statistik dasar (RMS, puncak, kurtosis) kemungkinan tidak
cukup membedakan kelas beban. Sinyal pembeda mungkin ada di domain frekuensi
(energi pita FFT), yang sudah dimasukkan sebagai fitur tapi belum dominan.

## Hasil konfigurasi akhir
Karena F1-makro pada protokol resmi (S0) tetap ≈ atau di bawah tebakan acak (lihat Ablation #1), sesuai aturan Sprint 2, konfigurasi akhir cukup **satu seed** — tidak perlu seed 2 dan 3.

Seed 1 (data primer meja): val_acc = 0.2015, val_macro_f1 = 0.1759 (`results/123450009/metrics.json`, data_hash sesuai MANIFEST tim).