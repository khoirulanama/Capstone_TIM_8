# Laporan akhir Sprint 2 — Tim 08

## Ringkasan

Kasus: klasifikasi beban tak seimbang kipas (0–3 mur) dari getaran IMU enam
kanal. **Temuan Sprint 2:** validasi dalam-pemasangan menaikkan F1 pada ablation
S1, sedangkan semua jalur pada split lintas-pemasangan tetap dekat atau di bawah
acuan acak; diagnostik RMS menunjukkan efek mur tidak konsisten dan variasi
pemasangan besar. Hasil ini mendukung batasan data, bukan kesimpulan bahwa
arsitektur tertentu telah gagal secara umum.

## Protokol dan data

- Data satu sesi meja: `sesi-20261116-182908`, direkam 16 November 2026. Data
  Sprint 1 digunakan apa adanya; tidak ada pengambilan ulang.
- 144 kondisi: empat PWM kipas (100, 160, 220, 255), empat label jumlah mur,
  dan tiga pemasangan ulang. Rekaman IMU bertimestamp ESP32, rata-rata sekitar
  386 Hz, diinterpolasi ke 400 Hz.
- Jendela 1 detik. Latih memakai langkah 0,5 detik (tumpang tindih 50%);
  validasi/uji memakai langkah 1 detik. 88 dari 2.448 jendela dibuang oleh
  aturan mutu rekaman.
- Split dibekukan per pemasangan/ulangan-blok (seed split 2026), bukan acak per
  jendela: lipatan 0 berisi 1.442 jendela latih, 809 validasi, 807 uji.
  Normalisasi dihitung dari latih saja. Tidak ada jalur di laporan ini yang
  menjalankan `--final`; nilai uji tidak dilaporkan.
- Metrik utama: F1-makro empat kelas; akurasi per PWM ditampilkan sebagai
  diagnostik. Angka komparasi berasal dari `results/*/per_seed.json` dan
  `reports/hasil_komparasi.md`, tiga seed per jalur. `data_hash` bersama:
  `7a9fdbd8bfc6ef43e1a9c67599a24497`.

## Hasil konfigurasi akhir

Nilai rerata ± simpangan baku sampel dari seed 1–3. Tabel ini mendeskripsikan
hasil validasi lintas-pemasangan dan bukan peringkat kesiapan diagnosis.

| Jalur | Akurasi validasi | F1-makro validasi |
|---|---:|---:|
| Baseline softmax | 0,2188 ± 0,0057 | 0,1958 ± 0,0069 |
| Non-DL Random Forest | 0,2027 ± 0,0064 | 0,1810 ± 0,0066 |
| CNN STFT 2D | 0,2522 ± 0,0134 | 0,2273 ± 0,0078 |
| RNN/GRU dua arah | 0,2357 ± 0,0386 | 0,1707 ± 0,0066 |
| Transformer patch | 0,2068 ± 0,0093 | 0,1807 ± 0,0088 |
| Autoencoder + classifier | 0,2756 ± 0,0684 | 0,2265 ± 0,0433 |

Acuan F1 tebakan acak seragam untuk empat kelas adalah 0,25. Semua rerata
F1-makro di bawah acuan tersebut. Akurasi agregat atau nilai tertinggi satu
seed tidak membuktikan pemisahan beban.

### Akurasi validasi menurut kecepatan

Fakta diagnostik untuk seed 3, dihitung dari jendela validasi saja. Angka ini
menunjukkan variasi antar-kecepatan dan bukan hasil tiga seed.

| Jalur | PWM 100 | PWM 160 | PWM 220 | PWM 255 |
|---|---:|---:|---:|---:|
| Baseline | 0,1832 | 0,2111 | 0,2304 | 0,2255 |
| Non-DL RF | 0,2178 | 0,1859 | 0,2402 | 0,1814 |
| CNN | 0,3267 | 0,1910 | 0,2402 | 0,2941 |
| RNN/GRU | 0,2178 | 0,2060 | 0,1667 | 0,1765 |
| Transformer | 0,2426 | 0,1809 | 0,1569 | 0,2255 |
| Autoencoder | 0,1683 | 0,2714 | 0,2206 | 0,2010 |

## Ablation Sprint 2

Ablation memakai satu seed dan data latih/validasi saja. S0 adalah split resmi
lintas-pemasangan. S1 sengaja memakai validasi dari pemasangan yang sama dan
hanya diagnostik kebocoran; S1 tidak dipakai memilih model atau mengganti
protokol final.

| Jalur | Ablation dan hasil | Kesimpulan satu kalimat |
|---|---|---|
| CNN | S0 F1 0,1759; S1 F1 0,8799. C1 (0 mur vs ≥1) F1 0,4054. | F1 S1 melonjak pada validasi dalam-pemasangan; C1 belum menunjukkan sinyal lintas-pemasangan yang cukup. |
| RNN/GRU | S0 F1 0,1764; S1 F1 0,5189; C1 F1 0,4481; V1 PWM 255 F1 0,2300. | S1 mengukur hafalan pemasangan, sementara penggabungan kelas dan satu kecepatan tidak mengangkat hasil lintas-pemasangan di atas acuan. |
| Transformer | S0 F1 0,1759; S1 F1 0,8799; C1 F1 0,4054. | Pola S0/S1 menunjukkan angka tinggi seblok tidak mewakili generalisasi ke pemasangan baru. |
| Autoencoder | M0: RMS monoton pada 1/8 pasangan pemasangan×kecepatan. M1: rentang antar-pemasangan ≥ efek 0→3 mur pada 3/4 kecepatan. V0 semua PWM F1 0,1921; V1 PWM 255 F1 0,2730; V1 PWM 100 F1 0,2175. | Efek mur dan pengaruh kecepatan belum konsisten; satu seed dan sekitar 200 jendela validasi per subset tidak mendukung klaim sinyal stabil. |
| Non-DL RF tambahan | S0 F1 0,2221; S1 F1 1,0000 (catatan eksperimen terpisah di `models/123450009/catatan.md`). | Fitur RF juga menghafal pemasangan pada S1; nilai ini bukan hasil jalur non-DL utama pada tabel tiga seed. |

### Mutu sinyal dan kesalahan

**Fakta dari laporan mutu:** RMS naik monoton terhadap jumlah mur hanya pada
1 dari 8 kombinasi pemasangan×kecepatan di data dev. Rasio efek mur 0→3
terhadap rentang antar-pemasangan adalah 0,24; 1,038; 0,676; dan 0,607 untuk
PWM 100, 160, 220, dan 255. Jadi rentang antar-pemasangan setidaknya sebesar
efek mur pada tiga dari empat kecepatan. Rincian sel ada di
[`mutu-data.md`](mutu-data.md).

**Fakta dari catatan Sprint 1:** F1 kelas “2 mur” tercatat 0 pada hasil Sprint 1.
Pada artefak RNN S0 seed 1 yang dirangkum di catatan model, F1 kelas itu 0,008;
angka ini berasal dari run/artefak yang berbeda dan tidak menggantikan catatan
Sprint 1. Pada hasil seed 3 terbaru, prediksi benar untuk label 2 mur berbeda
antarjalur, termasuk nol pada baseline dan Transformer. Matriks konfusi validasi
seed 3 seluruh jalur ada di [`kesalahan.md`](kesalahan.md).

**Interpretasi:** bukti yang tersedia konsisten dengan variasi pemasangan
(posisi sensor, selotip, atau perubahan orientasi) yang menutupi sinyal beban.
Penyebab fisik spesifik tersebut belum diisolasi melalui eksperimen, sehingga
tetap merupakan interpretasi/dugaan. Sampel hanya berasal dari satu sesi dan
tiga pemasangan.

## Purwarupa B-min dan rekomendasi

Artefak demo yang tersedia adalah **GRU/ONNX** di
`models/122450041/artefak/gru_kipas.onnx`: 408,8 KB, median latensi CPU 5,41 ms
per jendela. Artefak dipilih karena sudah dapat dijalankan sebagai inferensi
ringkas; pemilihan ini bukan klaim akurasi. Contoh validasi: label 0 mur,
prediksi 2 mur dengan keyakinan 0,945 (salah dengan yakin). Batasnya: satu sesi,
lipatan 0, dan F1 lintas-pemasangan yang tidak melewati acuan acak secara
konsisten. Untuk tampilan portofolio, dashboard diagnostik RMS atau baseline
non-DL dengan disclaimer lebih sesuai daripada demo seolah-olah sistem
diagnosis.

Jangan menyebut model produksi atau diagnosis siap pakai sebelum data/desain
baru menunjukkan F1 lintas-pemasangan yang jelas di atas acuan dengan protokol
yang disepakati pembimbing. Blok uji tidak digunakan untuk klaim Sprint 2.

## Pembagian kerja

| Anggota | NIM | Jalur | Ablation/pekerjaan Sprint 2 | Bagian laporan |
|---|---:|---|---|---|
| Khoirul Anam | 122450039 | CNN + non-DL | S0/S1, C1; komparasi RF | CNN dan pembanding |
| Oktavia Nurwinda Puspitasari | 122450041 | RNN/GRU | S0/S1, C1, V1; purwarupa ONNX | RNN, ablation, B-min |
| May Talitha Dahlia | 123450009 | Transformer | S0/S1, C1; analisis komparasi | Transformer dan analisis |
| Devi Rahayu | 123450010 | Autoencoder/data | M0/M1, V0/V1; diagnostik mutu | AE, mutu data, protokol |

## Referensi artefak

- Hasil tiga seed: [`hasil_komparasi.md`](hasil_komparasi.md) dan `results/<jalur>/metrics.json` / `per_seed.json`.
- Analisis matriks konfusi: [`kesalahan.md`](kesalahan.md).
- Diagnostik RMS: [`mutu-data.md`](mutu-data.md).
- Catatan penggunaan AI: [`../AI_LOG.md`](../AI_LOG.md).
