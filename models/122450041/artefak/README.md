# Artefak purwarupa B-min — jalur RNN/GRU (122450041)

Berkas di folder ini adalah **demonstrasi inferensi**, bukan model yang layak
dipakai untuk diagnosis beban. Pada split lintas-pemasangan (protokol final),
macro-F1 validasi GRU hanya sekitar 0,18—setara baseline/tebakan acak untuk
empat kelas. Artefak disertakan agar alur “satu jendela 1 detik → prediksi
0–3 mur” dapat dijalankan dan diukur, dengan *disclaimer* yang jelas.

| Berkas | Isi |
|---|---|
| `gru_kipas.onnx` | Model GRU dua arah (input `[batch, 400, 6]`, output 4 logits) |
| `onnx_meta.json` | Ukuran (408,8 KB), bentuk masukan/keluaran, normalisasi global |
| `contoh_val.npz` | 5 jendela **validasi** (bukan uji), label, metadata blok/pemasangan/kecepatan |
| `contoh_val.json` | Ringkasan contoh dan prediksi PyTorch |
| `model.pt` | State dict PyTorch (tidak di-commit; dibuat ulang oleh `run.py --simpan-artefak`) |

## Menjalankan inferensi

```bash
python models/122450041/inferensi.py
# bila onnxruntime tersedia (mis. Python 3.12):
py -3.12 models/122450041/inferensi.py --json-out reports/sprint-2/inferensi_contoh.json
```

Skrip memakai `onnxruntime` bila ada; bila tidak, ia jatuh ke
`onnx.reference.ReferenceEvaluator` (lebih lambat). Latensi yang dilaporkan
adalah median satu jendela di CPU. Pada pengukuran ini: **408,8 KB** dan
**5,41 ms** (ONNX Runtime 1.32, 1 thread, 20 ulangan).

## Kesimpulan purwarupa

Model cukup kecil dan latensinya rendah untuk sebuah kotak inferensi, tetapi
**akurasi lintas-pemasangan tidak mendukung klaim diagnosis**. Bukti mengapa:
lihat `models/122450041/diagnostik.py` (RMS per mur × kecepatan × pemasangan)
dan `reports/sprint-2/diagnostik_m1_efek.json`—variasi antar-pemasangan lebih
besar daripada efek jumlah mur, terutama pada kecepatan 255.
