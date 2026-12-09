# Catatan Model CNN (NIM: 122450039)

## Konfigurasi untuk data aktual

Masukan adalah enam kanal IMU 1 detik pada 400 Hz (400 sampel per kanal).
`run.py` mengubah tiap jendela menjadi log-magnitudo STFT ukuran 65 frekuensi ×
9 frame waktu (FFT 128, hop 32), lalu memakai CNN 2D ringkas dengan 16/32/48
kanal. Normalisasi fitur dihitung dari train saja.
AdamW (`lr=0.001`, `weight_decay=1e-3`), dropout, dan pemilihan checkpoint
berdasarkan macro-F1 validasi mengendalikan overfitting pada data yang terbatas.
Pelatihan berhenti setelah 15 epoch tanpa peningkatan, dengan batas 100 epoch.

Empat kelas memiliki 36 interval berlabel per kelas pada data mentah. Walau
jumlah jendela tampak besar (816 per split), jendela-jendela dalam interval
yang sama berkaitan erat; karena itu split protokol tetap dikelompokkan menurut
ulangan eksperimen.

## 1. Alasan Pemilihan Optimizer
- **Optimizer**: AdamW (`torch.optim.AdamW`) dengan `lr=0.001` dan `weight_decay=1e-3`.
- **Alasan**: AdamW memberi pembaruan adaptif dan pemisahan weight decay, dengan laju belajar moderat untuk CNN kecil serta data berjumlah terbatas.

## 2. Regularisasi
- BatchNorm2d dan Dropout2d pada blok fitur; Dropout pada classifier.
- Weight decay `1e-3` melalui AdamW.
- Early stopping memakai macro-F1 validasi (patience 15, maksimum 100 epoch), lalu memulihkan checkpoint terbaik.

## 3. Pencarian Hyperparameter (catatan historis)
Eksperimen berikut dilakukan dengan arsitektur CNN 1D lama pada data simulasi;
hasilnya tidak mewakili arsitektur STFT baru maupun data aktual:

| Konfigurasi | Batch Size | Learning Rate | Kernel Size | Val Acc | Val Macro-F1 | Durasi (s) |
|---|---|---|---|---|---|---|
| C1 (Baseline Conv1D) | 32 | 0.001 | [5, 3, 3] | 0.9816 | 0.9812 | ~16s |
| C2 (Kernel lebih lebar) | 32 | 0.003 | [7, 5, 3] | 1.0000 | 1.0000 | ~16s |
| C3 (High LR) | 64 | 0.010 | [7, 5, 3] | 0.9632 | 0.9615 | ~10s |

Konfigurasi tabel ini adalah catatan historis untuk model 1D simulasi. Tuning
untuk model 2D pada audio aktual belum dilakukan.

## 4. Ablation Sprint 2 (seed 1)

Data Sprint 1 dipakai apa adanya. Pembanding acak macro-F1 untuk 4 kelas seimbang
adalah 0,25. Hasil S0/S1 direproduksi oleh `ablasi_sprint2.py` dan diringkas pada
`reports/sprint-2/ablation_cnn_s0_s1_seed1.json`; tidak ada evaluasi data uji.

| Varian | Protokol / perubahan | Akurasi | F1-makro | Kesimpulan |
|---|---|---:|---:|---|
| S0 | Val pemasangan berbeda dari latih (protokol resmi); 1.442 latih, 809 val | 0,2732 | 0,2548 | Setara tebakan acak; variasi pemasangan membatasi generalisasi. |
| S1 | Val jendela acak dari pemasangan latih; 564 latih, 180 val; 48 kondisi dibagi bersama | 0,3889 | 0,3659 | F1 naik pada validasi se-pemasangan, konsisten dengan hafalan ciri pemasangan/kondisi; bukan protokol final. |
| M1 | Analisis mutu RMS: efek 0→3 mur dalam blok dibanding selisih antar-blok untuk taraf sama (4 kecepatan) | — | — | Selisih antar-pemasangan terbesar ≥ efek mur terbesar di 4/4 kecepatan; RMS monoton hanya 1/8 kombinasi pemasangan × kecepatan. |

M1 bukan perubahan arsitektur; ini ablation mutu data yang diminta pembimbing.
Angkanya berasal dari tabel Sprint 2 tim di
`sprint/sprint-2/diagnostik-data-123450010.md`, dengan rincian pasangan nilai RMS
per kecepatan dan taraf mur. Fitur RMS menunjukkan pengaruh pemasangan setidaknya
sebesar pengaruh mur pada seluruh kecepatan yang diuji.

S0 adalah konfigurasi akhir yang dipertahankan: CNN STFT 128, kanal 16/32/48,
AdamW lr 0,001, weight decay 0,001, batch 64, early stopping maksimum 100 epoch.
Seed 1 menghasilkan F1 `0,2548`, hanya 0,0048 di atas baseline acak dan setara
secara praktis. Sesuai DoD diagnostik, hanya satu seed dijalankan; seed 2 dan 3
tidak dijalankan karena jalur lintas-pemasangan tidak menunjukkan pemisahan yang
bermakna. Jangan menyimpulkan konfigurasi ini berhasil mengidentifikasi taraf
mur pada pemasangan baru.

## 5. Hasil historis seed 1 (CNN 1D, data simulasi)
- **Seed 1**:
  - `val_acc`: 1.0
  - `val_macro_f1`: 1.0
  - `durasi_detik`: ~15.9 detik
  - `data_hash`: `b465868cf947149c235815666db0cc68`

## 6. Validasi awal pada rekaman aktual (arsitektur CNN 1D sebelumnya)

Angka pada bagian ini berasal dari audio primer sesi `sesi-20261116-182908`, bukan
eksperimen simulasi di atas. Audio dipotong menurut timestamp label, dibuang 1 detik
awal, lalu di-resample dari 48 kHz ke 400 Hz dengan filter anti-alias. Split dilakukan
berdasarkan `ulangan_blok` (1=train, 2=validasi, 3=test); test belum dievaluasi.

| Seed | Val Acc | Val Macro-F1 | Durasi | Data hash |
|---|---:|---:|---:|---|
| 1 | 0.368873 | 0.294255 | 6.5 s | `1ff2f8194134ce9c2023b9faa52d9f88` |

Angka ini berasal dari arsitektur CNN 1D sebelum penyesuaian STFT di `run.py`; jangan
dipakai sebagai hasil konfigurasi baru. Hasil CNN STFT aktual Sprint 2 memakai IMU
enam kanal, sesuai protokol tim. Data Sprint 1 tidak cukup untuk menjawab apakah
taraf mur teridentifikasi lintas pemasangan; batasan ini dicatat sebagai batas data,
bukan diperbaiki dengan split se-pemasangan.
