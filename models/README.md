# Model dan reproduksi

Setiap folder NIM berisi satu jalur model dengan `run.py` sebagai antarmuka yang
dipanggil oleh `run_all.py`. Semua model memakai `src.protokol.data.muat()`, seed
yang diberikan, dan hanya menilai data validasi kecuali opsi `--final` dipakai
(pada evaluasi terakhir yang dikendalikan Penjaga Data).

| NIM | Jalur | Model |
|---|---|---|
| 122450039 | CNN | Log-STFT + CNN 2D |
| 122450041 | RNN | GRU dua arah |
| 123450009 | Transformer | Encoder patch |
| 123450010 | AE | Autoencoder + classifier |

Contoh satu jalur:

```bash
python models/122450039/run.py --seed 1
```

Untuk membandingkan seluruh jalur dan baseline dalam tiga seed, siapkan data sesuai
bagian **Cara menjalankan ulang** di README utama, lalu jalankan:

```bash
python run_all.py --seeds 1 2 3
```

Hasil metrik baku ditulis ke `results/<nim>/metrics.json`; hasil setiap seed juga
disimpan di `results/<nim>/per_seed.json`. Model besar/checkpoint tidak dibutuhkan
untuk reproduksi dan tidak disimpan dalam repo. Satu artefak ONNX kecil tersedia
khusus demonstrasi B-min di `models/122450041/artefak/`.
