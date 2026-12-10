# Mutu data: amplitudo getaran antar-pemasangan

Sumber: `data/sesi-20261116-182908`. Analisis hanya memakai pemasangan dev lipatan 0 (latih 3, validasi 1); pemasangan uji 2 tidak dipakai. RMS dihitung dari tiga kanal akselerometer setelah offset DC per jendela dihilangkan.

## M0 — median RMS per jumlah mur, kecepatan, dan pemasangan

| pemasangan | kipas_pwm | 0 mur | 1 mur | 2 mur | 3 mur |
|---|---|---|---|---|---|
| 1 | 100 | 33.726 | 35.227 | 33.682 | 32.939 |
| 1 | 160 | 49.858 | 44.152 | 42.118 | 44.304 |
| 1 | 220 | 45.881 | 50.537 | 43.937 | 54.64 |
| 1 | 255 | 44.908 | 45.829 | 43.296 | 74.842 |
| 3 | 100 | 38.595 | 38.212 | 32.59 | 37.559 |
| 3 | 160 | 43.54 | 46.937 | 48.066 | 48.171 |
| 3 | 220 | 53.355 | 57.851 | 58.179 | 54.586 |
| 3 | 255 | 72.708 | 71.032 | 75.135 | 70.454 |

## M1 — efek mur dalam pemasangan dibanding variasi antar-pemasangan

Efek mur adalah magnitudo selisih median RMS 0→3 mur dalam satu pemasangan; variasi antar-pemasangan adalah median rentang RMS antar-pemasangan pada taraf mur yang sama.

| kipas_pwm | efek_mur_0_ke_3_median_dalam_blok | rentang_median_antar_blok | rasio_efek_mur_terhadap_antar_blok |
|---|---|---|---|
| 100 | 0.912 | 3.803 | 0.24 |
| 160 | 5.092 | 4.907 | 1.038 |
| 220 | 4.995 | 7.394 | 0.676 |
| 255 | 16.094 | 26.501 | 0.607 |

## Temuan

Rentang RMS antar-pemasangan setidaknya sebesar efek 0→3 mur pada 3 dari 4 kecepatan. RMS naik monoton pada 1 dari 8 kombinasi pemasangan × kecepatan. Data dev ini belum menunjukkan efek mur yang konsisten lintas-pemasangan.

Ini pemeriksaan mutu pada data yang tersedia, bukan klaim performa model. Data uji tidak dibuka dan tidak ada pengambilan data ulang.
