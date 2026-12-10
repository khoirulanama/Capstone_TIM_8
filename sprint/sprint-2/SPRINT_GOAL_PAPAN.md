# Sprint Goal Sprint 2 — teks siap ditempel ke Papan Tim

**Goal:** Dengan memakai data Sprint 1 apa adanya, tentukan secara jujur apakah
getaran IMU sesi meja memuat sinyal jumlah mur yang dapat digeneralisasi ke
pemasangan baru. Buktikan batas data melalui ablation lintas-vs-dalam-pemasangan
(S0/S1) dan diagnostik efek mur terhadap variasi antar-pemasangan (M0/M1), lalu
laporkan hasil lintas-pemasangan, kegagalan pemisahan kelas, serta batas berlaku
tanpa tuning hyperparameter untuk mengejar F1 dan tanpa membuka blok uji.

**Kriteria selesai:**

- Minimal dua ablation terdokumentasi untuk setiap jalur yang mengerjakannya;
  S1 hanya diagnostik kebocoran dan S0 tetap protokol final.
- Jalur konfigurasi akhir yang dijalankan memakai tiga seed; semua artefak
  memakai `data_hash` MANIFEST yang sama.
- `reports/mutu-data.md`, `reports/kesalahan.md`, dan `reports/tim.md` memisahkan
  fakta hasil artefak dari interpretasi serta menyebut bahwa F1 kelas 2 mur
  tercatat 0 pada Sprint 1.
- Repo dapat direproduksi dari klon bersih dan disiapkan sebagai draf Portofolio;
  tidak ada klaim model diagnosis siap pakai.

**Risiko/batas:** data hanya satu sesi dengan tiga pemasangan; hasil mungkin
tidak cukup untuk menjawab pertanyaan kasus. Menunjukkan keterbatasan tersebut
dengan bukti adalah keluaran Sprint yang sah.

> Dokumen ini adalah teks persiapan. Papan Tim belum diubah karena tidak ada
> sesi/konektor Papan Tim yang tersambung pada lingkungan kerja ini.
