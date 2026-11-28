# Ringkasan QC sesi (kartu #5)

- Sesi: `sesi-20261116-182908`; kondisi di label.csv: 144; kondisi dikeluarkan: tidak ada
- data_hash: `e952a9c409e0cba3252bf3ec1e64c656`
- Berkas per kondisi: `kondisi-qc-123450010.csv` (laju, celah terbesar, RMS, jendela dibuang)

## 1. Laju sampel IMU per kondisi

- Median 400/s, terendah 199/s, tertinggi 400/s (rencana 400/s; ambang masalah 350/s).
- Kondisi di bawah 350/s: 10 dari 144.

| no | blok | pemasangan | kipas | beban | laju/s | celah maks (s) | jendela dibuang | jendela total |
|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 3 | 255 | 3 | 199.1 | 4.182 | 11 | 17 |
| 143 | 11 | 3 | 160 | 2 | 236.7 | 0.027 | 8 | 17 |
| 125 | 10 | 3 | 160 | 3 | 265.4 | 1.333 | 10 | 17 |
| 95 | 7 | 2 | 100 | 2 | 316.5 | 1.633 | 5 | 17 |
| 38 | 3 | 1 | 160 | 3 | 333.9 | 1.628 | 4 | 17 |
| 100 | 8 | 3 | 100 | 1 | 335.5 | 2.005 | 4 | 17 |
| 127 | 10 | 3 | 255 | 3 | 336.1 | 1.574 | 4 | 17 |
| 124 | 10 | 3 | 255 | 3 | 337.6 | 1.123 | 5 | 17 |
| 144 | 11 | 3 | 100 | 2 | 342.5 | 1.091 | 5 | 17 |
| 119 | 9 | 3 | 255 | 0 | 343.7 | 1.59 | 4 | 17 |

## 2. Keseragaman amplitudo '0 mur' antarpemasangan

RMS AC akselerasi (satuan sama dengan imu.csv), median kondisi 0 mur, per kecepatan kipas dan pemasangan. Rasio = terkecil/terbesar antarpemasangan; ambang 0.67 adalah perkiraan, bukan angka pembimbing.

| kecepatan (PWM) | pemasangan 1 | pemasangan 2 | pemasangan 3 | rasio min/maks | status |
|---|---|---|---|---|---|
| 100 | 40.1902 | 41.079 | 42.829 | 0.94 | LULUS |
| 160 | 54.0469 | 51.7727 | 51.922 | 0.96 | LULUS |
| 220 | 55.4111 | 60.3634 | 58.2629 | 0.92 | LULUS |
| 255 | 50.8594 | 83.1035 | 81.136 | 0.61 | PERINGATAN |

## 3. Dampak anomali pada jendela yang dipakai

- Jendela 1 detik (setelah 1 detik pertama tiap kondisi dibuang): 2448 terbentuk, 88 dibuang otomatis (3.6%) karena sampel kurang atau celah > 0.05 s.
- Dari 88 jendela yang dibuang, 60 berasal dari 10 kondisi berlaju rendah; sisanya 28 dari kondisi lain.
- Tidak ada kondisi yang dikeluarkan; jendela berlubang dibuang, jendela yang lolos diinterpolasi ke 400 sampel (kondisi berlaju rendah lebih banyak diinterpolasi).

Jendela yang dipakai (uji/validasi, langkah 1 detik) per pemasangan dan taraf mur:

| pemasangan | 0 mur | 1 mur | 2 mur | 3 mur | total |
|---|---|---|---|---|---|
| 1 | 204 | 204 | 203 | 198 | 809 |
| 2 | 204 | 203 | 196 | 204 | 807 |
| 3 | 195 | 193 | 191 | 165 | 744 |

Peran tiap pemasangan di tiap lipatan (pemasangan ke-1..3):

| lipatan | latih | validasi | uji |
|---|---|---|---|
| 0 | 3 | 1 | 2 |
| 1 | 2 | 3 | 1 |
| 2 | 1 | 2 | 3 |

- Kecepatan 255: RMS 0 mur terendah pada pemasangan 1, tertinggi pada pemasangan 2. Pemasangan 1 menjadi data uji di lipatan [1], validasi di lipatan [0].

Belum diuji: seberapa besar anomali ini mengubah hasil model (belum ada pengujian tanpa kondisi anomali).
