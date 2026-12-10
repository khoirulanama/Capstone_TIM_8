# Hasil komparasi (dibangkitkan run_all.py)

`data_hash` bersama: `7a9fdbd8bfc6ef43e1a9c67599a24497`

| NIM | Model | seed | val_acc (rerata ± SB) | val_macro_f1 (rerata ± SB) | test_acc | data_hash | durasi rerata (s) | perangkat |
|---|---|---|---|---|---|---|---:|---|
| baseline | softmax NumPy | 1, 2, 3 | 0.2188 ± 0.0057 | 0.1958 ± 0.0069 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 6.5 | cpu laptop |
| non_dl | random_forest | 1, 2, 3 | 0.2027 ± 0.0064 | 0.1810 ± 0.0066 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 17.6 | cpu laptop |
| 122450039 | cnn | 1, 2, 3 | 0.2522 ± 0.0134 | 0.2273 ± 0.0078 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 56.5 | cpu laptop |
| 122450041 | rnn | 1, 2, 3 | 0.2357 ± 0.0386 | 0.1707 ± 0.0066 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 689.5 | cpu laptop |
| 123450009 | trf | 1, 2, 3 | 0.2068 ± 0.0093 | 0.1807 ± 0.0088 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 51.4 | cpu laptop |
| 123450010 | ae | 1, 2, 3 | 0.2756 ± 0.0684 | 0.2265 ± 0.0433 | — | `7a9fdbd8bfc6ef43e1a9c67599a24497` | 220.7 | cpu laptop |
