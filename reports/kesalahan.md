# Analisis kesalahan validasi

Data hash: `7a9fdbd8bfc6ef43e1a9c67599a24497`. Analisis menggunakan validasi lipatan 0 dan prediksi seed terakhir yang disimpan di `results/<jalur>/pred_val.npy`. Data uji tidak dibaca.

| Jalur | Seed terakhir | Akurasi validasi | F1-makro validasi |
|---|---:|---:|---:|
| baseline | 3 | 0.2126 | 0.1879 |
| non_dl | 3 | 0.2064 | 0.1863 |
| 122450039 | 3 | 0.2633 | 0.2271 |
| 122450041 | 3 | 0.1916 | 0.1635 |
| 123450009 | 3 | 0.2015 | 0.1713 |
| 123450010 | 3 | 0.2151 | 0.2026 |

Matriks konfusi dihitung dengan baris sebagai label benar dan kolom sebagai prediksi.

## baseline (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 47 | 69 | 31 | 57 |
| 1 mur | 49 | 83 | 17 | 55 |
| 2 mur | 54 | 71 | 0 | 78 |
| 3 mur | 60 | 77 | 19 | 42 |

## non_dl (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 95 | 43 | 34 | 32 |
| 1 mur | 93 | 36 | 26 | 49 |
| 2 mur | 104 | 26 | 16 | 57 |
| 3 mur | 59 | 57 | 62 | 20 |

## 122450039 (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 100 | 52 | 50 | 2 |
| 1 mur | 55 | 40 | 92 | 17 |
| 2 mur | 88 | 38 | 70 | 7 |
| 3 mur | 64 | 36 | 95 | 3 |

## 122450041 (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 90 | 24 | 48 | 42 |
| 1 mur | 107 | 44 | 19 | 34 |
| 2 mur | 67 | 111 | 3 | 22 |
| 3 mur | 86 | 70 | 24 | 18 |

## 123450009 (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 88 | 44 | 16 | 56 |
| 1 mur | 113 | 47 | 17 | 27 |
| 2 mur | 62 | 60 | 0 | 81 |
| 3 mur | 76 | 77 | 17 | 28 |

## 123450010 (seed 3)

| Label benar \ Prediksi | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---:|---:|---:|---:|
| 0 mur | 50 | 54 | 96 | 4 |
| 1 mur | 76 | 58 | 55 | 15 |
| 2 mur | 97 | 34 | 53 | 19 |
| 3 mur | 30 | 102 | 53 | 13 |
