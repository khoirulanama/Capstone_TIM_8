# Diagnostik mutu data Sprint 1 — jalur AE (Devi Rahayu, 123450010)

Dihasilkan oleh `sprint/sprint-2/diagnostik_data_123450010.py`. Data: `data/sesi-20261116-182908`, lipatan 0. Hanya pemasangan **latih (2)** dan **validasi (0)** yang dipakai; pemasangan uji (1) dan `--final` tidak disentuh. Jendela dev: 1553. Pembanding acak: macro-F1 = 0,25. Pembanding fitur: simpangan baku per kanal + energi pita FFT (RF 100 pohon, seed 1); bukan model capstone.

## A. Konsistensi efek mur (RMS AC akselerasi, median per kondisi-jendela)

|   pemasangan |   kipas |    0 |    1 |    2 |    3 |
|-------------:|--------:|-----:|-----:|-----:|-----:|
|            0 |     100 | 33.7 | 35.2 | 33.7 | 32.9 |
|            0 |     160 | 49.9 | 44.2 | 42.1 | 44.3 |
|            0 |     220 | 45.9 | 50.5 | 43.9 | 54.6 |
|            0 |     255 | 44.9 | 45.8 | 43.3 | 74.8 |
|            2 |     100 | 38.6 | 38.2 | 32.6 | 37.6 |
|            2 |     160 | 43.5 | 46.9 | 48.1 | 48.2 |
|            2 |     220 | 53.4 | 57.9 | 58.2 | 54.6 |
|            2 |     255 | 72.7 | 71   | 75.1 | 70.5 |

Efek 0→3 mur DALAM satu pemasangan, dibandingkan dengan selisih ANTAR pemasangan untuk taraf yang sama (relatif terhadap nilai terkecil). Bila selisih antar-pemasangan ≥ efek mur, mur tidak bisa dibedakan dari variasi pemasangan.

|   kipas |   efek 0→3 mur, pemasangan 0 |   efek 0→3 mur, pemasangan 2 |   selisih antar-pemasangan, 0 mur |   selisih antar-pemasangan, 1 mur |   selisih antar-pemasangan, 2 mur |   selisih antar-pemasangan, 3 mur |
|--------:|-----------------------------:|-----------------------------:|----------------------------------:|----------------------------------:|----------------------------------:|----------------------------------:|
|     100 |                        -0.02 |                        -0.03 |                              0.15 |                              0.09 |                              0.03 |                              0.14 |
|     160 |                        -0.11 |                         0.11 |                              0.15 |                              0.06 |                              0.14 |                              0.09 |
|     220 |                         0.19 |                         0.02 |                              0.16 |                              0.15 |                              0.33 |                              0    |
|     255 |                         0.67 |                        -0.03 |                              0.62 |                              0.55 |                              0.73 |                              0.06 |

RMS naik monoton bersama jumlah mur pada **1 dari 8** kombinasi (pemasangan × kecepatan).

Selisih antar-pemasangan terbesar ≥ efek mur terbesar pada **4 dari 4** kecepatan.

## B. Uji acak label per blok (24 permutasi)

Latih pada satu pemasangan, nilai pada pemasangan lain (lintas pemasangan). Label mur pada 4 blok latih diacak dengan semua 24 permutasi; p = bagian permutasi (termasuk label asli) dengan F1 ≥ F1 nyata.

| Arah | F1 nyata | rerata F1 permutasi | maks F1 permutasi | p |
|---|---|---|---|---|
| latih 2 → nilai 0 | 0.219 | 0.246 | 0.360 | 0.58 |
| latih 0 → nilai 2 | 0.219 | 0.240 | 0.315 | 0.71 |

p besar (> 0,05) berarti F1 nyata tidak bisa dibedakan dari label acak.

## C. Sidik pemasangan (leave-one-blok-out, 8 blok)

| Yang ditebak | Akurasi | Acak |
|---|---|---|
| pemasangan (2 kelas) | 0.599 | 0,50 |
| taraf mur (4 kelas), macro-F1 | 0.059 | 0,25 |

Akurasi pemasangan di atas 0,50 berarti ada ciri pemasangan yang terbawa lintas taraf mur; macro-F1 mur di bawah 0,25 berarti tebakan taraf mur dari pemasangan lain tidak lebih baik dari acak (pada data ini justru lebih buruk).

## D. Modalitas

| Masukan | F1 latih→val | F1 val→latih | rerata |
|---|---|---|---|
| akselerasi (3 kanal) | 0.227 | 0.219 | 0.223 |
| giroskop (3 kanal) | 0.217 | 0.221 | 0.219 |
| semua 6 kanal | 0.219 | 0.219 | 0.219 |
| arus kipas `daya.csv` (per kondisi; bukan jendela IMU) | 0.273 | 0.120 | 0.196 |

Median arus kipas rata-rata (mA) per pemasangan × kecepatan × taraf mur (`daya.csv` tidak dipakai model mana pun di Sprint 1; 96 kondisi dev):

|   pemasangan |   kipas |     0 |     1 |     2 |     3 |
|-------------:|--------:|------:|------:|------:|------:|
|            0 |     100 |  92   |  91.7 |  96.2 |  92.7 |
|            0 |     160 | 152.7 | 150.1 | 156.3 | 151   |
|            0 |     220 | 213.9 | 207.5 | 209   | 207.2 |
|            0 |     255 | 259.7 | 256.6 | 252.6 | 256.4 |
|            2 |     100 |  96   |  95.7 |  96.2 |  95.9 |
|            2 |     160 | 156.2 | 156.3 | 156.7 | 155.5 |
|            2 |     220 | 208.8 | 209.1 | 209.8 | 208.4 |
|            2 |     255 | 254.5 | 254.8 | 255.2 | 253.4 |

## E. Mutu rekaman

| Perlakuan | rerata F1 lintas pemasangan |
|---|---|
| semua kondisi | 0.2187 |
| tanpa kondisi 14, 87, 97, 98 | 0.2193 |

Jendela 1 detik terbuang otomatis (celah/sampel kurang): 88 dari 2448 (3.6%) — seluruh sesi. Rincian per kondisi: `sprint/sprint-1/ringkasan-qc-123450010.md`.

## F. Satu kecepatan vs semua (V0 / V1)

| Masukan | F1 latih→val | F1 val→latih | rerata |
|---|---|---|---|
| V0 semua kecepatan | 0.219 | 0.219 | 0.219 |
| V1 hanya kipas 255 | 0.238 | 0.114 | 0.176 |
| V1 hanya kipas 220 | 0.150 | 0.128 | 0.139 |
| V1 hanya kipas 160 | 0.209 | 0.239 | 0.224 |
| V1 hanya kipas 100 | 0.303 | 0.247 | 0.275 |
