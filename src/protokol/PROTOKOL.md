# Protokol Evaluasi Tim 8 — Klasifikasi Beban Tak Seimbang Kipas dari Getaran (IMU)

Diisi Penjaga Data & Evaluasi (Devi Rahayu) pada Sprint 0/1, digabung ke `main` lewat *pull request*
yang disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request* baru
yang disetujui pembimbing.

> **STATUS: DRAF — menunggu review rekan dan persetujuan pembimbing (belum dibekukan).** Data asli meja
> (sesi `sesi-20261116-182908`) diterima 19 Nov 2026 dan sudah dicocokkan: 144 kondisi, nama kolom
> `label.csv`/`imu.csv` terverifikasi, `periksa_mutu` dijalankan (hasil di `data/CATATAN-SESI.md`).
> Butir bertanda ⟨…⟩ yang tersisa hanya persetujuan pembimbing.

| Butir | Isi |
|---|---|
| Kasus (kartu Kasus tim) | Diagnosis beban tak seimbang kipas dari getaran; pilar Mesin dan energi; pembimbing Christyan Tamaro Nadeak |
| Sumber dataset | Data primer meja uji Ruang Cerdas 5 V, sesi direkam 16 Nov 2026 (folder `sesi-20261116-182908`; slot semula 10 Nov diundur), diterima tim 19 Nov 2026 sebagai arsip `tim08_sesi-20261116-182908.tar.gz`, rencana `t08-kipas-tak-seimbang.yaml`. Tautan penyimpanan tim: diunduh dari portal https://sd.itera.ac.id/ (arsip meja 5 V, path meja-5v-01/eksperimen/tim08/sesi-20261116-182908.tar.gz) pada 19 Nov 2026; tautan unduhan dari portal bertanda tangan dan kedaluwarsa dalam 15 menit, jadi tidak dicantumkan. Tiap anggota memegang salinan lokal yang tidak di-commit (data_hash keempat anggota sama). (`github.com/sains-data/capstone-dl-2026-starter` hanya berisi kode, bukan data.) |
| Jenis tugas (`TUGAS`) | klasifikasi, 4 kelas |
| Target / label | taraf `beban_kipas` ∈ {0, 1, 2, 3 mur} — berasal dari desain eksperimen dan diperiksa pembimbing sebelum Enter; bukan dari penebakan pasca-rekam |
| Masukan model | `imu.csv` baris `imu = k` (kipas), 6 kanal (ax, ay, az, gx, gy, gz); laju terukur ≈ 386 Hz (bukan 400 Hz), jadi tiap jendela 1 detik diinterpolasi linear ke tensor (6, 400); 1 detik pertama tiap kondisi dibuang; jendela dengan kurang dari 360 sampel atau celah lebih dari 0,05 detik dibuang (88 dari 2448 jendela); kondisi yang dibatalkan atau dibuang menurut log.txt sesi dikeluarkan (pada sesi ini: tidak ada; log.txt mencatat 144/144 kondisi selesai) |
| Rencana yang direkam | 4 kecepatan kipas (PWM 100/160/220/255) × 4 taraf mur; 12 blok (3 pemasangan per taraf). Rencana yang benar-benar direkam: 3 ulangan per kecepatan, durasi 18 detik, jeda 2 detik ⇒ 12 kondisi/blok, **144 kondisi** (usulan 96 kondisi/12 detik tidak dipakai) |
| Faktor pengganggu | Kecepatan kipas (empat taraf) bukan label; dilaporkan sebagai analisis kesalahan per kecepatan |
| Satuan pemisahan | **Blok** (satu pemasangan mur). Tiga blok per taraf ⇒ tiga lipatan: lipatan *k* memuat pemasangan ke-*k* dari keempat taraf |
| Cara split | Satu lipatan = uji, satu = validasi, satu = latih. Urutan peran ditetapkan sekali oleh `np.random.default_rng(2026).permutation(3)` (seed split beku starter). Pengembangan (Sprint 1–2) memakai lipatan uji 0; data uji tidak dilihat. `src/protokol/data.py: muat(lipatan)` |
| Jendela | latih: langkah 0,5 detik (tumpang-tindih 50 %); validasi dan uji: langkah 1 detik. Ukuran per lipatan pada data asli (latih / validasi / uji, jendela): lipatan 0 = 1442 / 809 / 807; lipatan 1 = 1566 / 744 / 809; lipatan 2 = 1569 / 807 / 744 (tiap lipatan 4 blok, 48 kondisi per bagian) |
| Normalisasi | rerata dan simpangan baku per kanal dari data **latih** saja; diterapkan apa adanya pada validasi dan uji |
| Praproses yang sama untuk semua model | seluruh model memanggil `data.muat()` (sudah ternormalisasi). Pembanding non-DL (fitur statistik + FFT) memakai `data.muat(mentah=True)` agar RMS/kurtosis bermakna fisik |
| Metrik utama untuk komparasi | macro-F1 (juga akurasi); rerata ± simpangan baku dari 3 seed; ukuran ONNX (KB) dan latensi (ms) di laptop meja |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (data kecil: ≈ 0,5–2 menit per run; AE ≈ 95 detik di CPU) |
| Evaluasi data uji | Sekali per lipatan, oleh Penjaga Data, pada sprint terakhir: `--final` untuk lipatan 0, 1, 2 (masing-masing 3 seed). Tidak ada pemilihan model atau penyetelan berdasarkan data uji |
| `data_hash` saat dibekukan | 7a9fdbd8bfc6ef43e1a9c67599a24497 sejak Sprint 2 (Sprint 0–1: e952a9c409e0cba3252bf3ec1e64c656, dihitung dari label.csv dan imu.csv saja; sama pada keempat anggota tim; kini dihitung dari aktuator.csv, imu.csv, label.csv, rencana.yaml sesi ini); sha256 `label.csv` sesi ini: `234086bd36699773f62fe3b8989b0c9ff181b56bfd4f29fd3e343bc9b7dcea71` |

Disetujui pembimbing pada: ⟨…⟩ (tautan *pull request*: ⟨…⟩)

## Jalur model dan jadwal meja

1. **CNN**: 1D-CNN untuk pola lokal getaran domain waktu.
2. **RNN**: LSTM/GRU untuk pemodelan sekuensial.
3. **Transformer**: encoder self-attention atas potongan sinyal.
4. **Autoencoder (AE)**: representasi lalu klasifikasi kondisi kipas.
5. **Pembanding non-DL**: fitur statistik + FFT (RMS, puncak, kurtosis, energi pita) + Random Forest.

Jadwal meja uji: sesi data direkam Senin 16 Nov 2026 (semula Selasa 10 Nov 08.00–09.00, diundur);
uji purwarupa Sprint 2 Senin 23 Nov 2026 11.30–12.00 (menurut kartu Kasus tim; cocokkan bila berubah).

## Perubahan dari versi Sprint 0 (4 Nov) dan alasannya

Versi sebelumnya memakai `generate_dummy.py` dan `data/rekaman_kipas_simulasi.npz`. Saat membandingkannya
dengan kartu Kasus tim dan `Rencana/Rencana.yaml`, ditemukan hal berikut; semuanya diubah di PR ini:

| Butir | Versi Sprint 0 | Kasus tim / rencana final | Di PR ini |
|---|---|---|---|
| Sumber masukan | mikrofon 16 kHz diturunkan ke 400 Hz | `imu.csv`, baris `imu = kipas`, 6 kanal, 400 Hz; audio hanya kanal tambahan | IMU 6 kanal, bentuk (N, 6, 400) |
| Ukuran rencana | 144 rekaman, 18 s, 9 blok | usulan di YAML: `ulangan: 2`, `durasi_kondisi_detik: 12`, 12 blok ⇒ 96 kondisi | semula 96 kondisi; sejak data asli (19 Nov): 144 kondisi, 18 s, 12 blok × 12 |
| Arti blok | tiap blok memuat semua taraf mur | mur dilepas dan dipasang ulang tiap blok; satu taraf per blok, 3 blok per taraf | blok = satu pemasangan, 3 lipatan |
| Split validasi | `split.indeks` per jendela dari sesi 1–2 | tim-08: jangan memisahkan per jendela | validasi juga per blok |
| Normalisasi | tertulis di protokol, belum ada di `muat()` | dari data latih saja | diterapkan di `muat()` |
| Berkas data | `.npz` di `data/` (tidak di-commit) | label.csv dan imu.csv + MANIFEST | `MANIFEST.json` menunjuk `data/sesi-20261116-182908` (data asli, tidak di-commit); `data/sesi-simulasi` tetap bisa dibuat ulang dengan `simulasi.py` untuk uji kode |

**Dampak untuk rekan setim:** `muat()` kini mengembalikan X berbentuk **(N, 6, 400)**, bukan (N, 400).
Model CNN/RNN/Transformer perlu menyesuaikan jumlah kanal masukan (6), dan RNN/Transformer menyesuaikan
bentuk urutan. `generate_dummy.py` tidak lagi dipakai oleh `data.py` (tidak dihapus).

## Pembaruan dengan data asli (19 Nov 2026)

Pemotong jendela (`jendela.py`) disesuaikan dengan format data asli yang ternyata berbeda dari simulasi:

| Butir | Simulasi | Data asli |
|---|---|---|
| Penanda baris kipas di `imu.csv` | `imu = kipas` | `imu = k` (keduanya diterima) |
| Waktu mulai/selesai kondisi di `label.csv` | `t_mulai`, `t_selesai` | `t_mulai_host`, `t_selesai_host` |
| Identitas blok | kolom `blok` unik | `blok` tidak unik; blok = pasangan (`ulangan_blok`, `blok`) ⇒ 12 blok. Kolom `ulangan` adalah ulangan dalam blok, **bukan** pemasangan ulang; pemasangan ulang = `ulangan_blok` (1..3) |
| Laju IMU | tepat 400 Hz | ≈ 386 Hz, ada celah akibat Wi-Fi ESP32 putus; jendela dipotong berdasarkan waktu (`t_host`), celah besar dibuang, sisanya diinterpolasi ke 400 sampel |
| Ukuran rencana | 96 kondisi, 12 detik | 144 kondisi, 18 detik ⇒ 17 jendela uji per kondisi |

Pemisahan per blok dan pemeriksaan kebocoran tetap lulus untuk ketiga lipatan. Hasil `periksa_mutu` (laju IMU gagal pada 10 kondisi, dua peringatan amplitudo dan kesesuaian label) dicatat apa adanya di `data/CATATAN-SESI.md`; tidak ada kondisi yang dikeluarkan.

## Protokol Sprint 2 (7 Des 2026) dan perubahannya dari Sprint 1

Sprint 2 memakai data Sprint 1 **apa adanya** (sesi `sesi-20261116-182908`, tanpa pengambilan data ulang). Fokusnya
diagnostik mutu data dan laporan jujur tentang di mana sinyal mur hilang, bukan penyetelan hyperparameter.

| Butir | Sprint 1 | Sprint 2 |
|---|---|---|
| Satuan pemisahan, lipatan, seed split | blok; 3 lipatan; seed 2026 | **tidak berubah** |
| Evaluasi pengembangan | validasi lipatan 0 (lintas pemasangan) | **tidak berubah**; protokol final tidak diganti ke validasi satu-pemasangan |
| Data uji (`--final`) | belum disentuh | **tetap belum disentuh**; `n_test = 0` pada semua `metrics.json` |
| Pembanding acak | tidak dicantumkan | macro-F1 ≈ 0,25 (4 kelas seimbang) dicantumkan di setiap tabel hasil |
| Ablation | belum ada | minimal dua per jalur, satu seed, dicatat di `models/<nim>/catatan.md`; pilihan: lintas- vs dalam-pemasangan, konsistensi efek mur, satu kecepatan vs semua, kelas digabung |
| Tiga seed | untuk semua jalur | hanya untuk konfigurasi akhir, dan hanya bila hasilnya di atas tebakan acak pada protokol lintas pemasangan; bila tetap setara acak, cukup satu seed ditambah diagnostik |
| Uji otomatis | pemeriksa validitas `metrics.json` | ditambah `pytest tests` (pemisah tanpa irisan blok/kondisi/pemasangan, empat taraf mur di tiap bagian, normalisasi dari data latih, `data_hash` seragam, `n_test = 0`) |
| Diagnostik data | catatan QC sesi | `sprint/sprint-2/diagnostik_data_123450010.py` → `diagnostik-data-123450010.md` (hanya pemasangan latih dan validasi lipatan 0) |

**Ringkasan diagnostik (rincian dan angka lengkap di `sprint/sprint-2/diagnostik-data-123450010.md`):**
- RMS getaran naik monoton bersama jumlah mur pada 1 dari 8 kombinasi (pemasangan × kecepatan); pada keempat
  kecepatan, selisih antar-pemasangan untuk taraf mur yang sama sama besar atau lebih besar daripada efek 0→3 mur.
- Uji acak label per blok (24 permutasi): F1 lintas pemasangan 0,219 pada kedua arah, p = 0,58 dan 0,71 (tidak berbeda dari label acak).
- Leave-one-blok-out: pemasangan dikenali dengan akurasi 0,60 (acak 0,50), sedangkan macro-F1 taraf mur 0,06 (acak 0,25).
- Akselerasi saja, giroskop saja, dan keenam kanal sama-sama sekitar 0,22 macro-F1; arus kipas (`daya.csv`) tidak menunjukkan pola per taraf mur.
- Membuang empat kondisi beramplitudo ekstrem (14, 87, 97, 98) tidak mengubah F1 (0,2187 → 0,2193).
- Kesimpulan: pada data Sprint 1, variasi pemasangan lebih besar daripada sinyal beban; data belum cukup untuk menjawab pertanyaan kasus
  pada protokol lintas pemasangan. Ini batas data, bukan kegagalan arsitektur.

**`data_hash`.** Sesuai DoD kartu #24, `data_hash` tim sejak Sprint 2 adalah `7a9fdbd8bfc6ef43e1a9c67599a24497`: `data/MANIFEST.json`
mencantumkan empat berkas (`aktuator.csv`, `imu.csv`, `label.csv`, `rencana.yaml`) dan parameter `split:2026`. Sebelumnya MANIFEST hanya
mencantumkan `imu.csv` dan `label.csv` (hash `e952a9c409e0cba3252bf3ec1e64c656`, dipakai di seluruh hasil Sprint 1). **Datanya sama**;
hanya daftar berkas yang dihitung bertambah. Akibatnya `metrics.json` lama tidak lagi cocok dengan `data_hash` saat ini; setiap anggota
menjalankan ulang jalurnya pada Sprint 2, dan `run_all.py` menolak tabel komparasi sampai hash seragam.

## Mengapa berbeda dari contoh starter (Fashion-MNIST)

1. **Split per blok, bukan `split.indeks` per jendela.** Starter mengacak jendela (`split.indeks`). Pada
   kasus ini jendela dari satu kondisi sangat mirip, sehingga split acak memberi F1 tinggi semu;
   metode umum bag. 9.2 dan tim-08 bag. 6 melarangnya. Seed 2026 tetap dipakai, tetapi hanya untuk
   menetapkan urutan peran lipatan.
2. **`data/MANIFEST.json`** memakai kunci tambahan `sesi`, `sha256_label`, `keluarkan` selain
   `sumber`/`berkas`. `data_hash` tetap dihitung `src.common.manifest` dari `label.csv` dan `imu.csv`.
3. Berkas `data/*` tidak di-commit (aturan `.gitignore` starter); yang di-commit adalah
   `MANIFEST.json`, `CATATAN-SESI.md`, dan `qc_label.png`. Sebelum menjalankan model, taruh folder sesi asli di `data/sesi-20261116-182908/` (isi: `imu.csv`, `label.csv`, dan berkas lain dari arsip); untuk uji kode saja bisa memakai `python -m src.protokol.simulasi --keluar data/sesi-simulasi`.

## Keterbatasan yang diketahui

- Hanya ada **satu pemasangan per taraf per lipatan** sebagai data latih (satu lipatan latih, satu
  validasi, satu uji). Data kecil: variasi antar-pemasangan mur terhadap ketidakseimbangan akan
  menjadi sumber galat utama; laporkan sebaran antar-lipatan, bukan hanya antar-seed.
- Hyperparameter disetel pada validasi lipatan 0. Pemasangan yang menjadi validasi di lipatan 0
  menjadi data uji di salah satu lipatan lain, sehingga hasil lipatan itu sedikit optimistis. Cantumkan
  di laporan tim.
- Kecepatan kipas diatur skrip, tetapi respons sensor dapat bergeser bila sensor mengendur; lihat
  `data/CATATAN-SESI.md`.
- Laju IMU tidak merata (≈ 386 Hz, 10 kondisi di bawah 350/s) karena Wi-Fi ESP32 putus; jendela yang
  bolong dibuang, jadi jumlah jendela per lipatan sedikit berbeda.
- Amplitudo kondisi 0 mur berbeda jauh antarblok pada kecepatan 255 (rasio min/maks 0,61), dan RMS tidak
  naik rapi bersama jumlah mur. Beda antarpemasangan bisa lebih besar daripada pengaruh mur; hasil model
  dilaporkan apa adanya.
