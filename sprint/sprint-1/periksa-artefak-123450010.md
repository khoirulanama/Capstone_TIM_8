# Pemeriksaan artefak AE (kartu #18)

- Berkas: `results/123450010/metrics.json`, `pred_val.npy`, `per_seed.json`
- Model ae, seed 1, perangkat cpu laptop, durasi 136.6 detik

| Pemeriksaan | Status | Rincian |
|---|---|---|
| Skema metrics.json lengkap | LULUS | kunci: metrik, seed, data_hash, perangkat, model, n_val, n_test, durasi_detik |
| Metrik berupa angka hingga | LULUS | {"val_acc": 0.273177, "val_macro_f1": 0.192088} |
| data_hash berbentuk heksadesimal | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| data_hash sama dengan data tim (dihitung ulang dari data/MANIFEST.json) | LULUS | metrics.json = e952a9c409e0cba3252bf3ec1e64c656; dihitung ulang = e952a9c409e0cba3252bf3ec1e64c656 |
| pred_val.npy sepanjang data validasi | LULUS | pred_val 809, y_val 809, n_val di metrics.json 809 |
| val_acc dihitung ulang dari pred_val.npy | LULUS | dihitung ulang = 0.273177; tercatat = 0.273177 |
| val_macro_f1 dihitung ulang dari pred_val.npy | LULUS | dihitung ulang = 0.192088; tercatat = 0.192088 |
| Data uji belum dibuka (n_test = 0, tanpa metrik test_) | LULUS | n_test = 0 |
| per_seed.json memuat seed yang sama dengan metrics.json | LULUS | seed di per_seed.json: ['1'] |
| per_seed.json hanya berisi seed yang dijalankan pada data asli | LULUS | ya |
