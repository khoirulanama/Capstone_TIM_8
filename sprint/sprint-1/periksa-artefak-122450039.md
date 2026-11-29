# Pemeriksaan artefak Sprint 1

Data primer: `data_hash` dihitung ulang = `e952a9c409e0cba3252bf3ec1e64c656`; validasi berisi 809 jendela.
Semua `metrics.json` dibandingkan dengan `pred_val.npy` dan label validasi dari `data.muat()`.

| NIM | Model | Pemeriksaan | Status | Rincian |
|---|---|---|---|---|
| 122450039 | cnn | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| 122450039 | cnn | Metrik finite | LULUS | {"val_acc": 0.255871, "val_macro_f1": 0.235095} |
| 122450039 | cnn | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| 122450039 | cnn | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| 122450039 | cnn | val_acc cocok hitung ulang | LULUS | tercatat=0.255871; hitung=0.255871 |
| 122450039 | cnn | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.235095; hitung=0.235095 |
| 122450039 | cnn | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |
| 122450041 | rnn | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| 122450041 | rnn | Metrik finite | LULUS | {"val_acc": 0.252163, "val_macro_f1": 0.17639} |
| 122450041 | rnn | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| 122450041 | rnn | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| 122450041 | rnn | val_acc cocok hitung ulang | LULUS | tercatat=0.252163; hitung=0.252163 |
| 122450041 | rnn | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.17639; hitung=0.176390 |
| 122450041 | rnn | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |
| 123450009 | trf | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| 123450009 | trf | Metrik finite | LULUS | {"val_acc": 0.201483, "val_macro_f1": 0.181882} |
| 123450009 | trf | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| 123450009 | trf | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| 123450009 | trf | val_acc cocok hitung ulang | LULUS | tercatat=0.201483; hitung=0.201483 |
| 123450009 | trf | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.181882; hitung=0.181882 |
| 123450009 | trf | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |
| 123450010 | ae | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| 123450010 | ae | Metrik finite | LULUS | {"val_acc": 0.262052, "val_macro_f1": 0.200338} |
| 123450010 | ae | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| 123450010 | ae | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| 123450010 | ae | val_acc cocok hitung ulang | LULUS | tercatat=0.262052; hitung=0.262052 |
| 123450010 | ae | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.200338; hitung=0.200338 |
| 123450010 | ae | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |
| 123450010 | ae | per_seed cocok seed dan metrik | LULUS | seed tersimpan=['1'] |
| baseline | baseline | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| baseline | baseline | Metrik finite | LULUS | {"val_acc": 0.223733, "val_macro_f1": 0.201134} |
| baseline | baseline | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| baseline | baseline | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| baseline | baseline | val_acc cocok hitung ulang | LULUS | tercatat=0.223733; hitung=0.223733 |
| baseline | baseline | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.201134; hitung=0.201134 |
| baseline | baseline | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |
| non_dl | random_forest | Skema lengkap | LULUS | kunci=metrik,seed,data_hash,perangkat,model,n_val,n_test,durasi_detik |
| non_dl | random_forest | Metrik finite | LULUS | {"val_acc": 0.195303, "val_macro_f1": 0.173548} |
| non_dl | random_forest | Hash sesuai data primer | LULUS | e952a9c409e0cba3252bf3ec1e64c656 |
| non_dl | random_forest | Prediksi validasi cocok ukuran | LULUS | pred=809, y_val=809, n_val=809 |
| non_dl | random_forest | val_acc cocok hitung ulang | LULUS | tercatat=0.195303; hitung=0.195303 |
| non_dl | random_forest | val_macro_f1 cocok hitung ulang | LULUS | tercatat=0.173548; hitung=0.173548 |
| non_dl | random_forest | Data uji belum dibuka | LULUS | n_test=0; test metrics=False |

Hasil keseluruhan: **LULUS** (43/43 pemeriksaan).
