# Diagnosis Beban Tidak Seimbang Kipas dari Getaran IMU

![Sampul proyek](reports/sampul-portofolio.svg)

**Capstone Deep Learning · Tim 08 · Tema Mesin dan Energi · Draf portofolio**

Proyek ini membandingkan model deep learning dan pembanding klasik untuk mengetahui
apakah jumlah mur pada bilah kipas dapat dikenali dari getaran IMU saat pemasangan
berbeda. Temuan utama: pada data yang tersedia, model belum dapat membedakan empat
taraf beban dengan andal lintas-pemasangan.

## Pertanyaan dan data

**Pertanyaan:** apakah sinyal enam sumbu IMU dapat mengidentifikasi 0, 1, 2, atau 3
mur pada kipas, termasuk pada pemasangan yang tidak dipakai saat pelatihan?

| Unsur | Rincian |
|---|---|
| Sesi | Meja uji 5 V, `sesi-20261116-182908`, direkam 16 November 2026 |
| Kondisi | 144 kondisi: 4 kecepatan kipas (PWM 100, 160, 220, 255) × 4 taraf mur × 3 pemasangan |
| Label | Jumlah mur pada bilah kipas: 0, 1, 2, atau 3 |
| Masukan | IMU enam kanal (ax, ay, az, gx, gy, gz); laju terukur sekitar 386 Hz, diinterpolasi ke 400 sampel/detik |
| Berkas sumber | `imu.csv`, `label.csv`, `aktuator.csv`, `rencana.yaml`; dirujuk di [`data/MANIFEST.json`](data/MANIFEST.json) |
| Mutu rekaman | 10 kondisi memiliki laju di bawah 350 Hz; 88 dari 2.448 jendela dibuang karena sampel/celah tidak memenuhi batas. Tidak ada kondisi yang dikeluarkan dari sesi. |

Data sesi tidak disimpan di Git. Untuk mendapatkannya, gunakan arsip asli
`tim08_sesi-20261116-182908.tar.gz` dari Kartu Data meja milik tim, ekstrak isi
sesi ke `data/sesi-20261116-182908/`, lalu cocokkan berkasnya dengan
[`data/MANIFEST.json`](data/MANIFEST.json). **Tidak ada pengambilan data ulang.**
Audio yang mungkin ada di arsip tidak digunakan.

## Protokol evaluasi

Unit pemisahan adalah **pemasangan/blok**, bukan jendela. Pengembangan memakai
lipatan 0: latih dari satu pemasangan, validasi dari pemasangan lain, dan satu
pemasangan ketiga tetap ditahan. Terdapat 1.442 jendela latih, 809 validasi, dan
807 uji. Normalisasi hanya dihitung dari data latih. Metrik utama adalah F1-makro
empat kelas; tebakan acak seragam menjadi acuan 0,25. Evaluasi data uji tidak
dijalankan pada rangkaian Sprint 2 ini (`n_test = 0`).

## Perbandingan model

Nilai adalah rerata ± simpangan baku sampel dari seed 1–3 pada validasi lintas-
pemasangan. Rincian hasil ada di
[`reports/hasil_komparasi.md`](reports/hasil_komparasi.md).

| Jalur | Model | Akurasi validasi | F1-makro validasi |
|---|---|---:|---:|
| Baseline | Softmax NumPy | 0,2188 ± 0,0057 | 0,1958 ± 0,0069 |
| Non-DL | Random Forest | 0,2027 ± 0,0064 | 0,1810 ± 0,0066 |
| CNN | STFT + CNN 2D | 0,2522 ± 0,0134 | 0,2273 ± 0,0078 |
| RNN | GRU dua arah | 0,2357 ± 0,0386 | 0,1707 ± 0,0066 |
| Transformer | Encoder patch | 0,2068 ± 0,0093 | 0,1807 ± 0,0088 |
| Autoencoder | AE + classifier | 0,2756 ± 0,0684 | 0,2265 ± 0,0433 |

Semua jalur berada dekat atau di bawah F1 acak 0,25. Diagnostik RMS menunjukkan
variasi pemasangan dapat menyamai atau melampaui efek penambahan mur. Karena itu,
hasil ini tidak membuktikan bahwa model dapat mendiagnosis jumlah mur pada
pemasangan baru. Detail metode dan batas interpretasi ada di
[`reports/tim.md`](reports/tim.md).

## Purwarupa B-min

Purwarupa inferensi menggunakan **GRU/ONNX** dari jalur RNN. Berkas ONNX berukuran
**408,8 KB** dengan latensi median **5,41 ms** per jendela pada CPU (ONNX Runtime,
satu thread). Nilai tersebut menunjukkan biaya inferensi, bukan kelayakan diagnosis.

Contoh dari validasi: label **0 mur**, prediksi **2 mur**, keyakinan **0,945** —
prediksi salah dengan keyakinan tinggi. Lihat
[`models/122450041/artefak/README.md`](models/122450041/artefak/README.md) dan
[`reports/sprint-2/inferensi_contoh.json`](reports/sprint-2/inferensi_contoh.json).

## Anggota

| Nama | NIM | Jalur |
|---|---:|---|
| Khoirul Anam | 122450039 | CNN dan pembanding non-DL |
| Oktavia Nurwinda Puspitasari | 122450041 | RNN/GRU |
| May Talitha Dahlia | 123450009 | Transformer |
| Devi Rahayu | 123450010 | Autoencoder dan penjaga data/evaluasi |

Catatan kerja tim: [`reports/tim.md`](reports/tim.md) · Penggunaan AI:
[`AI_LOG.md`](AI_LOG.md) · Repositori:
[GitHub Tim 08](https://github.com/khoirulanama/Capstone_TIM_8).

## Cara menjalankan ulang

### 1. Klon, siapkan Python, dan data

```bash
git clone https://github.com/khoirulanama/Capstone_TIM_8.git
cd Capstone_TIM_8
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Data (satu kali) — audio tidak dipakai
mkdir -p data/sesi-20261116-182908
# Ekstrak arsip sesi-20261116-182908 dari Kartu Data meja ke folder di atas.
# Cocokkan isi dengan data/MANIFEST.json.
```

Di Windows PowerShell, aktifkan environment dengan
`.venv\Scripts\Activate.ps1` setelah membuatnya melalui `python -m venv .venv`.

### 2. Mutu, uji, model, dan analisis

Jalankan dari akar repositori setelah data tersedia:

```bash
python -m src.protokol.mutu          # reports/mutu-data.md (konsistensi mur antar-blok)
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis      # reports/kesalahan.md
```

`run_all.py` melatih baseline, non-DL, dan semua jalur anggota untuk seed yang
diberikan, lalu membuat `reports/hasil_komparasi.md`. Seed yang sudah tersimpan
hanya digunakan bila opsi `--lanjutkan` diberikan dan `data_hash` masih sama.
Jangan tambahkan `--final`: data uji belum dievaluasi untuk laporan ini.

## Catatan

- Data dan protokol dibatasi pada satu sesi meja; hasil tidak otomatis berlaku pada kipas, sensor, atau pemasangan lain.
- F1 lintas-pemasangan yang rendah serta variasi RMS antar-pemasangan membatasi jawaban terhadap pertanyaan utama.
- Repo ini adalah draf akademik untuk ditinjau dosen, bukan sistem diagnosis siap pakai.

## Reproduksi klon bersih

Diuji pada Windows 11 x64, Python 3.11.5, CPU laptop, 10 Desember 2026.
Klon bersih commit `635204a`; `pip install -r requirements.txt`, mutu data,
`pytest` (13 lulus), `python run_all.py --seeds 1 2 3`, dan analisis selesai
dalam **1 jam 15 menit** (waktu dinding, termasuk instalasi dependensi).
Semua 18 metrik memuat `data_hash`
`7a9fdbd8bfc6ef43e1a9c67599a24497`, sama dengan MANIFEST. Rincian komparasi
yang dihasilkan ulang ada di [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md).
