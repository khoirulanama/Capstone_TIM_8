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

## Hasil RF Sprint 2 (#23): tiga seed + ablation

**Tiga seed pada konfigurasi akhir (protokol resmi, S0):**

| seed | val_acc | val_macro_f1 |
|---|---|---|
| 1 | 0.2410 | 0.2221 |
| 2 | 0.2522 | 0.2308 |
| 3 | 0.2435 | 0.2229 |
| **rerata ± simpangan baku** | **0.2456 ± 0.0048** | **0.2252 ± 0.0039** |

`results/123450009_rf/metrics.json` (folder terpisah dari hasil Transformer, supaya tidak saling menimpa), `data_hash` sesuai MANIFEST tim.

**Ablation S0/S1 (lintas vs dalam-pemasangan):**

| Varian | val_acc | val_macro_f1 |
|---|---|---|
| S0 (protokol resmi) | 0.2410 | 0.2221 |
| S1 (dalam-pemasangan) | 1.0000 | 1.0000 |

**Kesimpulan:** F1-makro RF melonjak dari 0,222 (S0) ke sempurna 1,000 (S1) hanya karena validasi diambil dari pemasangan yang sama dengan latih — bukti paling kuat bahwa fitur statistik (RMS, puncak, kurtosis, energi FFT) sangat spesifik terhadap pemasangan sensor, bukan terhadap taraf beban mur. Ini menguatkan temuan ablation Transformer: protokol resmi (lintas-pemasangan) wajib dipertahankan sebagai satu-satunya cara evaluasi yang valid untuk kasus ini.

## Hasil konfigurasi akhir
Setelah ablation diagnostik satu seed, konfigurasi akhir dijalankan tiga seed
untuk komparasi tim. Validasi memakai protokol resmi lintas-pemasangan; data
uji tidak dibuka.

| seed | val_acc | val_macro_f1 |
|---:|---:|---:|
| 1 | 0,2015 | 0,1819 |
| 2 | 0,2176 | 0,1888 |
| 3 | 0,2015 | 0,1713 |
| **rerata ± sb** | **0,2068 ± 0,0093** | **0,1807 ± 0,0088** |

Macro-F1 berada di bawah acuan acak 0,25. Lihat
[`reports/hasil_komparasi.md`](../../reports/hasil_komparasi.md) untuk hasil
semua jalur dan `data_hash` bersama.
