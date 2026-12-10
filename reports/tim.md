# Laporan Tim 08 — Diagnosis Beban Tidak Seimbang Kipas

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan

Tim membandingkan lima keluarga model (CNN, RNN/GRU, Transformer, Autoencoder,
dan pembanding non-DL Random Forest) pada kasus diagnosis beban tidak seimbang
kipas dari jendela getaran IMU 1 detik. Temuan utama: pada split
lintas-pemasangan, semua model berada dekat atau di bawah tebakan acak; skor tinggi
yang muncul pada validasi seblok berasal dari kebocoran pemasangan, bukan kemampuan
generalisasi.

## Protokol

Split beku seed 2026; lipatan 0 memakai pemasangan berbeda untuk latih (1.442
jendela), validasi (809), dan uji (807). Normalisasi per kanal hanya dari data
latih. Metrik utama macro-F1 (4 kelas); anggaran ≤ 20 menit per run di CPU
laptop. Data uji hanya dibuka sekali pada sprint terakhir oleh Penjaga Data;
Sprint 2 **tidak** menjalankan `--final`. Hasil Sprint 1 memakai
`data_hash = e952a9c409e0cba3252bf3ec1e64c656`; sejak 7 Des 2026 `MANIFEST` tim
mencakup empat berkas (aktuator, imu, label, rencana) sehingga `data_hash` menjadi
`7a9fdbd8bfc6ef43e1a9c67599a24497`, dan jalur RNN sudah dijalankan ulang dengan hash itu
(data `imu.csv`/`label.csv` identik, jadi metrik tidak berubah).

## Hasil

Tabel lengkap: `reports/hasil_komparasi.md` (dibangkitkan `run_all.py`). Semua jalur
dan baseline memakai tiga seed dengan hash data Sprint 2 yang sama.

| Model | seed | val_acc | val_macro_f1 |
|---|---:|---:|---:|
| baseline softmax | 1–3 | 0,2188 ± 0,0057 | 0,1958 ± 0,0069 |
| non-DL Random Forest | 1–3 | 0,2027 ± 0,0064 | 0,1810 ± 0,0066 |
| CNN | 1–3 | 0,2522 ± 0,0134 | 0,2273 ± 0,0078 |
| RNN/GRU | 1–3 | 0,2357 ± 0,0386 | 0,1707 ± 0,0066 |
| Transformer | 1–3 | 0,2068 ± 0,0093 | 0,1807 ± 0,0088 |
| Autoencoder | 1–3 | 0,2756 ± 0,0684 | 0,2265 ± 0,0433 |

Analisis kesalahan RNN: kelas 2 hampir tidak pernah benar (F1 0,008 pada seed 1);
prediksi condong ke kelas 0–1. Pola ini konsisten dengan tidak adanya pemisahan
beban yang stabil lintas-pemasangan.

## Analisis

Fakta eksperimen: (1) S0 (validasi beda pemasangan) memberi F1 0,1764,
sedangkan S1 (validasi dari pemasangan yang sama) melonjak ke 0,5189;
(2) pada kecepatan 220–255 selisih RMS antar-pemasangan 1,7–3,0 kali selisih
antar-taraf mur; (3) kelas biner 0 vs ≥1 tidak lebih baik dari tebakan
(akurasi 0,624 < konstanta mayoritas 0,748). Interpretasi: variasi pemasangan
(sensor/posisi/tegangan) mendominasi efek jumlah mur. Ini bukan sekadar
kekurangan tuning; diperlukan desain pengambilan data dengan lebih banyak
pemasangan dan kontrol sensor.

## Rekomendasi

Belum ada model yang layak diklaim sebagai diagnosis beban. Untuk portofolio,
yang jujur adalah **dashboard diagnostik** RMS per mur × kecepatan × pemasangan
(bukan klasifikasi), atau kotak inferensi dengan disclaimer seperti pada
purwarupa B-min RNN. Jika harus memilih model untuk demonstrasi, CNN/AE sedikit
di atas baseline, tetapi selisihnya belum cukup untuk klaim ilmiah.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Khoirul Anam | 122450039 | CNN | CNN dan pembanding Random Forest, ablation Sprint 2 | Bagian CNN dan pembanding |
| Oktavia Nurwinda Puspitasari | 122450041 | RNN/GRU | Ablation Sprint 2, purwarupa ONNX, verifikasi artefak | Bagian RNN, ablation, purwarupa B-min |
| May Talitha Dahlia | 123450009 | Transformer | Transformer dan ablation Sprint 2 | Bagian Transformer |
| Devi Rahayu | 123450010 | Autoencoder | Penjaga Data & Evaluasi, diagnostik mutu data | Bagian AE, mutu data, protokol |

Semua empat jalur anggota dan baseline tersedia pada tabel komparasi.

## Bagian RNN/GRU (122450041) — Sprint 2

Data Sprint 1 dipakai apa adanya (sesi `sesi-20261116-182908`,
`data_hash` Sprint 1 `e952a9c409e0cba3252bf3ec1e64c656`, kini
`7a9fdbd8bfc6ef43e1a9c67599a24497` setelah MANIFEST 4 berkas); tidak ada pengambilan data
ulang dan data uji tidak dibuka. Konfigurasi akhir tetap GRU dua arah
(hidden 64, 2 lapis, dropout 0,25, AdamW, augmentasi, pembobotan kelas).

### Ablation

| Varian | Protokol / data | n_val | val_acc | val_macro_f1 | F1 per kelas |
|---|---|---:|---:|---:|---|
| S0 | lintas-pemasangan (final) | 809 | 0,2522 | **0,1764** | 0,428 / 0,206 / 0,008 / 0,063 |
| S1 | dalam-pemasangan (bocor) | 300 | 0,5333 | **0,5189** | 0,527 / 0,430 / 0,786 / 0,333 |
| C1 | biner 0 vs ≥1, lintas-pemasangan | 809 | 0,6242 | 0,4481 | 0,136 / 0,760 |
| V1 | hanya kipas 255, lintas-pemasangan | 204 | 0,3137 | 0,2300 | 0,476 / 0,029 / 0,000 / 0,415 |

Pembanding C1: konstanta kelas mayoritas memberi akurasi 0,748 dan macro-F1
0,428; tebakan acak seragam memberi macro-F1 ≈ 0,466. Jadi C1 tidak lebih baik
dari tebakan. M0/M1 (RMS per mur × kecepatan × pemasangan) menunjukkan pada
kecepatan 220–255 selisih antar-pemasangan 1,7–3,0 kali selisih antar-taraf mur
(rasio dalam/antar 0,603 dan 0,336). F1 tinggi pada S1 adalah hafalan
pemasangan, bukan generalisasi.

### Tiga seed konfigurasi akhir (S0)

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|---:|---:|---:|---:|
| 1 | 0,2522 | 0,1764 | 642,2 |
| 2 | 0,2633 | 0,1722 | 854,1 |
| 3 | 0,1916 | 0,1635 | 850,0 |
| **Rerata ± sb** | **0,2357 ± 0,0386** | **0,1707 ± 0,0066** | 782,1 ± 121,2 |

Pembanding: baseline softmax 0,2011; Random Forest non-DL 0,1735. Rerata RNN
(0,1707) di bawah keduanya.

**Kesimpulan:** RNN/GRU tidak terbukti lebih baik dari baseline/acak pada split
lintas-pemasangan. Kami **tidak** mengklaim RNN terbaik dan tidak mengganti
protokol final ke S1.

## Purwarupa B-min — jalur RNN (ONNX)

**Jalur terpilih:** GRU/ONNX sebagai kotak inferensi satu jendela 1 detik,
dengan *disclaimer* bahwa akurasi lintas-pemasangan belum layak untuk diagnosis.
Alasan pemilihan menyebut akurasi **dan** latensi/ukuran:

- Akurasi: val_macro_f1 0,1764 (S0) — setara baseline/acak, **bukan** alasan
  memilih model ini sebagai diagnosis.
- Ukuran ONNX: **408,8 KB**; latensi satu jendela di CPU: **5,41 ms** (median,
  ONNX Runtime 1.32, 1 thread, 20 ulangan). Model cukup kecil/cepat untuk
  demonstrasi CPU, tetapi akurasi tidak mendukung klaim diagnosis.
- Alternatif non-DL (RF) memiliki F1 serupa (0,1735) dan latihan lebih cepat,
  tetapi artefak RNN dipilih karena merupakan jalur yang saya kerjakan dan
  dapat diekspor ke ONNX secara ringkas.

Contoh inferensi dari **data validasi** (bukan uji):

| # | Label | Prediksi | Keyakinan | Blok / pemasangan / kipas | Benar? |
|---:|---|---|---:|---|---|
| 1 | 0 mur | 0 mur | 0,396 | 1 / 1 / 100 | ya |
| 2 | 1 mur | 0 mur | 0,381 | 2 / 1 / 100 | tidak |
| 3 | 2 mur | 1 mur | 0,364 | 0 / 1 / 255 | tidak |
| 4 | 3 mur | 0 mur | 0,398 | 3 / 1 / 100 | tidak |
| 5 | 0 mur | 2 mur | 0,945 | 1 / 1 / 255 | **tidak (yakin salah)** |

Cara menjalankan: `python models/122450041/inferensi.py` (atau
`py -3.12 models/122450041/inferensi.py` bila `onnxruntime` tersedia).
Diagnostik mengapa model belum layak: `python models/122450041/diagnostik.py`
(tabel RMS per mur × kecepatan × pemasangan; urutan RMS berubah antar-blok).
