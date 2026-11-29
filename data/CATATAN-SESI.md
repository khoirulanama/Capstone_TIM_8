# Catatan sesi (data/CATATAN-SESI.md)

- Sesi yang dipakai: `sesi-20261116-182908` (direkam 16 Nov 2026, 18.29-19.34 WIB menurut `log.txt`; data asli meja uji, diterima 19 Nov 2026)
- Kondisi dikeluarkan: tidak ada (0 dari 144) — alasan: `log.txt` sesi mencatat 144/144 kondisi selesai dan tidak mencatat kondisi yang dibatalkan atau dibuang. Kondisi yang datanya bolong tetap dipakai, tetapi jendela 1 detik yang bolong (kurang dari 360 sampel atau celah lebih dari 0,05 detik) dibuang otomatis oleh pemotong jendela: 88 dari 2448 jendela. Sisanya diinterpolasi linear ke 400 sampel.
- Kejanggalan lain:
  - Laju IMU rata-rata sekitar 386 Hz, bukan 400 Hz seperti rencana. Sepuluh kondisi punya laju di bawah 350/s (daftar di tabel); yang terendah kondisi 128 (sekitar 199 Hz). Sembilan di antaranya punya celah 1,09 sampai 4,18 detik di data IMU; kondisi 143 tidak punya celah besar (maksimum 0,027 detik), lajunya rendah merata (sekitar 237 Hz).
  - `log.txt` mencatat Wi-Fi ESP32 putus 6 kali (tersambung lagi dalam sekitar 5 detik; pukul 18.44, 18.45, 18.46, 18.56 dua kali, dan 19.33). Hanya kondisi 38, 143, dan 144 yang waktunya bertepatan dengan putus tercatat. Tujuh kondisi berlaju rendah lainnya (95, 100, 119, 124, 125, 127, 128) tidak punya putus tercatat; penyebabnya belum diketahui.
  - Kondisi 96 dan 98 punya celah 1,77 dan 1,30 detik di data IMU walau lajunya 360/s (di atas ambang 350); masing-masing 3 jendela dibuang (sumber: `sprint/sprint-1/kondisi-qc-123450010.csv`).
  - Blok 2 (pemasangan ke-1) berlangsung sekitar 18 menit (18.33-18.51), jauh lebih lama daripada blok lain (sekitar 4-5 menit), dan bertepatan dengan tiga putus Wi-Fi. Log tidak mencatat apakah ada kondisi yang diulang; perlu ditanyakan ke pengelola meja.
  - Empat kondisi punya RMS jauh di atas kondisi lain pada kecepatan yang sama (6,8 sampai 12,1 kali median): no. 98 (630,7), 14 (592,4), 87 (502,3), dan 97 (409,6); kondisi berikutnya paling tinggi 86,1. Kondisi 97 dan 98 berurutan dan punya celah di data IMU (0,47 dan 1,30 detik); kondisi 14 dan 87 tidak punya celah. Tidak dikeluarkan; keempatnya tetap menyumbang 62 jendela (langkah 1 detik). Tiap lipatan memuat satu pasang kondisi ini di bagian latih, validasi, dan uji masing-masing. Belum diperiksa apakah lonjakan hanya beberapa sampel atau berlangsung sepanjang kondisi, dan belum diuji pengaruhnya pada normalisasi dan hasil model.
  - Audio direkam 48 kHz (rencana 16 kHz). Tidak dipakai, karena model memakai IMU.
  - Amplitudo kondisi 0 mur pada kecepatan 255: pemasangan 1 sekitar 50,9, sedangkan pemasangan 2 dan 3 sekitar 83,1 dan 81,1 (rasio min/maks 0,61). Getaran juga tidak naik rapi mengikuti jumlah mur. Ini dicatat apa adanya, tidak diperbaiki; beda antarpemasangan dapat sebesar atau lebih besar daripada pengaruh mur.
- sha256 `label.csv`: 234086bd36699773f62fe3b8989b0c9ff181b56bfd4f29fd3e343bc9b7dcea71 (daftar berkas lengkap ada di `data/MANIFEST.json`)

## Hasil pemeriksaan otomatis

| Pemeriksaan | Status | Rincian |
|---|---|---|
| Jumlah kondisi | LULUS | 144 (rencana 144) |
| Struktur blok | LULUS | 12 blok, 3 per taraf |
| Laju sampel IMU | GAGAL | 10 kondisi < 350/s: nomor [38, 95, 100, 119, 124, 125, 127, 128, 143, 144] |
| Amplitudo '0 mur' antarblok | PERINGATAN | rasio min/maks terendah 0.61; kecepatan [255] berbeda jauh, sensor mungkin mengendur |
| Kesesuaian label (RMS naik bersama mur) | PERINGATAN | tidak naik untuk kecepatan [160, 220, 255] (periksa label/sensor; pada kipas pelan beda 0 vs 1 mur memang kecil) |
| Gangguan lembar sesi | LULUS | 0 kondisi dikeluarkan |

## Dampak anomali pada jendela yang dipakai

Rincian per kondisi: `sprint/sprint-1/ringkasan-qc-123450010.md` dan `kondisi-qc-123450010.csv`.

- Dari 2448 jendela 1 detik, 88 (3,6%) dibuang otomatis: 60 dari 10 kondisi berlaju rendah, 28 dari kondisi lain.
- Jendela yang tersisa per pemasangan (uji/validasi): pemasangan 1 = 809, pemasangan 2 = 807, pemasangan 3 = 744. Pemasangan 3 paling banyak kehilangan jendela; taraf 3 mur di pemasangan 3 hanya 165 jendela (pemasangan lain sekitar 200 per taraf).
- Pemasangan 1 (amplitudo 0 mur rendah pada kecepatan 255) menjadi data validasi di lipatan 0, data uji di lipatan 1, dan data latih di lipatan 2.
- Belum diuji: seberapa besar anomali ini mengubah hasil model.

## Pemisahan data
Per blok pemasangan ulang (3 lipatan), bukan per jendela; normalisasi dari data latih saja. Pemeriksaan kebocoran lulus untuk ketiga lipatan (`py -m src.protokol.data`).