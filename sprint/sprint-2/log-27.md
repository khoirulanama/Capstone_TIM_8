# Log Sprint 2 — pekerjaan saya pada kartu #27

**Kartu:** Rapikan repo tim menjadi draf Portofolio yang bisa dijalankan ulang.

## Selesai

- Merapikan isi repo: menghapus log/prediksi sementara dan berkas gladi yang
  tidak diperlukan; memperluas `.gitignore` agar data sesi, cache, dan bobot
  model besar tidak ikut dikomit.
- Menyusun README sebagai ikhtisar proyek, berisi kasus, data dan split,
  protokol, tabel komparasi tiga seed, batas klaim, B-min, anggota tim, tautan
  laporan, dan perintah reproduksi.
- Menambahkan laporan diagnostik mutu data dan analisis kesalahan validasi;
  laporan akhir memisahkan fakta hasil dari interpretasi dan mencatat bahwa
  kelas “2 mur” memiliki F1 = 0 pada catatan Sprint 1.
- Menguji dari klon bersih pada Windows x64/Python 3.11.5: instalasi
  requirements, mutu data, `pytest` (13 lulus),
  `python run_all.py --seeds 1 2 3`, dan analisis selesai. Durasi keseluruhan
  sekitar 1 jam 15 menit, termasuk instalasi dependensi. Hash seluruh 18 hasil
  sama dengan MANIFEST: `7a9fdbd8bfc6ef43e1a9c67599a24497`.
- Mendorong perubahan repo ke `main`; commit kartu #27 `d6bd949`. Laporan akhir
  Sprint 2 dilanjutkan pada commit #28 `f52b76d`.

## Batas / tindak lanjut

- Repo dan sampul siap untuk diimpor sebagai draf. Impor, penautan GitHub,
  penambahan anggota, dan perubahan status draf di Portofolio belum selesai
  karena halaman Workbench/Portofolio tidak dapat dijangkau dari sesi ini.
- Kartu #25 (komparasi semua jalur) dan #19 (ablation CNN) menjadi masukan yang
  sudah tersedia di repo; log ini hanya mencatat pekerjaan saya pada #27.

## Bukti

- [`README.md`](../../README.md)
- [`reports/tim.md`](../../reports/tim.md)
- [`reports/hasil_komparasi.md`](../../reports/hasil_komparasi.md)
- [`reports/mutu-data.md`](../../reports/mutu-data.md)
- [`reports/kesalahan.md`](../../reports/kesalahan.md)
- Repo publik: <https://github.com/khoirulanama/Capstone_TIM_8>
