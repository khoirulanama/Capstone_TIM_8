# Catatan model 122450039 — CNN (Khoirul Anam)

## Konfigurasi akhir

Jalur CNN memakai spektrogram STFT sebagai masukan ke CNN 2D dan dievaluasi
dengan split lipatan 0 lintas-pemasangan. Tidak dilakukan pencarian grid
hyperparameter karena diagnostik menunjukkan masalah generalisasi pada data,
bukan sekadar pilihan kapasitas model. Data uji tidak dibuka.

## Ablation Sprint 2

Semua ablation berikut menggunakan satu seed dan hanya data latih/validasi.

| Ablation | Varian | val_acc | val_macro_f1 |
|---|---|---:|---:|
| Lintas vs dalam-pemasangan | S0 lintas-pemasangan (protokol resmi) | 0,2015 | 0,1759 |
| Lintas vs dalam-pemasangan | S1 dalam-pemasangan | 0,8804 | 0,8799 |
| Kelas digabung | 0 mur vs ≥1 mur | 0,5167 | 0,4054 |

Kesimpulan: validasi dalam-pemasangan menaikkan F1 secara tajam karena model
mengenali karakteristik pemasangan; S0 tetap dekat tebakan acak, dan
penggabungan kelas tidak memulihkan sinyal lintas-pemasangan.

## Konfigurasi akhir, tiga seed

Setelah diagnostik Sprint 2, konfigurasi akhir dijalankan tiga seed dalam
konsolidasi tim. Rerata dan simpangan baku sama dengan tabel
[`reports/hasil_komparasi.md`](../../reports/hasil_komparasi.md).

| seed | val_acc | val_macro_f1 |
|---:|---:|---:|
| 1 | 0,2559 | 0,2351 |
| 2 | 0,2373 | 0,2195 |
| 3 | 0,2633 | 0,2271 |
| **rerata ± sb** | **0,2522 ± 0,0134** | **0,2273 ± 0,0078** |

Macro-F1 akhir masih di bawah acuan acak 0,25. Batas utama interpretasi adalah
variasi pemasangan yang lebih besar daripada efek mur; model belum menunjukkan
kemampuan mengenali taraf mur pada pemasangan baru.
