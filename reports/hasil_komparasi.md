# Hasil komparasi (dibangkitkan run_all.py)

`data_hash` bersama: `e952a9c409e0cba3252bf3ec1e64c656`

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | data_hash | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|
| baseline | softmax NumPy | 1 | 0.2237 | 0.2011 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 7 | cpu laptop |
| non_dl | random_forest | 1 | 0.1953 | 0.1735 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 18 | cpu laptop |
| 122450039 | cnn | 1 | 0.2559 | 0.2351 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 74 | cpu laptop |
| 122450041 | rnn | 3 | 0.1916 | 0.1635 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 339 | cpu laptop |
| 123450009 | trf | 1 | 0.2015 | 0.1819 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 46 | cpu laptop |
| 123450010 | ae | 1 | 0.2621 | 0.2003 | — | `e952a9c409e0cba3252bf3ec1e64c656` | 170 | cpu laptop |
