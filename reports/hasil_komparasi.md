# Hasil komparasi (dibangkitkan run_all.py)

`data_hash` bersama: `e952a9c409e0cba3252bf3ec1e64c656`

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | data_hash | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|
| baseline | softmax NumPy | 1 | 0.2488 | 0.2112 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 0 | cpu laptop |
| non_dl | random_forest | 1 | 0.3603 | 0.3250 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 1 | cpu laptop |
| 122450039 | cnn | 1 | 0.4301 | 0.3634 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 13 | cpu laptop |
| 122450041 | rnn | 1 | 0.2525 | 0.2132 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 340 | cpu laptop |
| 123450009 | trf | 1 | 0.2083 | 0.1210 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 12 | cpu laptop |
| 123450010 | ae | 1 | 0.3211 | 0.3030 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 73 | cpu laptop |
