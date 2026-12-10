# Analisis kesalahan validasi

Data hash: `7a9fdbd8bfc6ef43e1a9c67599a24497`. Analisis menggunakan validasi lipatan 0 dan prediksi seed terakhir yang disimpan di `results/<jalur>/pred_val.npy`. Data uji tidak dibaca.

| Jalur | Seed terakhir | Akurasi validasi | F1-makro validasi |
|---|---:|---:|---:|

## Akurasi validasi per kecepatan

Diagnostik seed terakhir; kelompok dibentuk dari metadata PWM untuk jendela validasi yang sama.

| Jalur | Seed terakhir | PWM 100 | PWM 160 | PWM 220 | PWM 255 |
|---|---:|---:|---:|---:|---:|

Matriks konfusi dihitung dengan baris sebagai label benar dan kolom sebagai prediksi.
