# Pemeriksaan metrics.json semua jalur (kartu #3)

data_hash tim (dihitung dari data/MANIFEST.json): `e952a9c409e0cba3252bf3ec1e64c656`; data validasi: 809 jendela (lipatan 0).

| Folder hasil | Model | Seed | data_hash sama | pred_val sesuai | Metrik cocok hitung ulang | val_macro_f1 | Status | Catatan |
|---|---|---|---|---|---|---|---|---|
| 122450039 | cnn | 1 | ya | ya | ya | 0.235095 | LULUS | - |
| 122450041 | rnn | 1 | ya | ya | ya | 0.17639 | LULUS | - |
| 123450009 | trf | 1 | ya | ya | ya | 0.181882 | LULUS | - |
| 123450010 | ae | 1 | ya | ya | ya | 0.200338 | LULUS | - |
| baseline | baseline | 1 | ya | ya | ya | 0.201134 | LULUS | - |
| non_dl | random_forest | 1 | ya | ya | ya | 0.173548 | LULUS | - |
