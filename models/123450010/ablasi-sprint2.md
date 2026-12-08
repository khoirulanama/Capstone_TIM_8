# Ablation 3 jalur AE: satu kecepatan vs semua (lipatan 0, validasi lintas pemasangan)

Seed 1; dibangkitkan oleh `ablasi_sprint2.py`. Data uji tidak dipakai. Acak: macro-F1 = 0,25.

| Varian | Latih (jendela) | Val (jendela) | val_macro_f1 | val_acc | durasi (s) |
|---|---|---|---|---|---|
| V0 semua kecepatan (konfigurasi akhir) | 1442 | 809 | 0.1921 | 0.2732 | 174 |
| V1 hanya kipas 255 | 344 | 204 | 0.2730 | 0.3235 | 45 |
| V1 hanya kipas 100 | 368 | 202 | 0.2175 | 0.2574 | 48 |
