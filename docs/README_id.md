# Catatan (Bahasa Indonesia)

Repo ini menguji apakah embedding dari model fondasi sinyal fisiologis yang terbuka (PaPaGei-S)
lebih baik dari fitur HRV dan EDA klasik untuk deteksi stres dari sensor pergelangan tangan
(Empatica E4), dengan evaluasi per subjek (LOSO), kontrol posisi jendela, dan uji lintas dataset.

## Cara menjalankan

1. Buka [notebook Colab](https://colab.research.google.com/github/RusdiansyahAlief19/wrist-stress-foundation-benchmark/blob/main/notebooks/01_wesad_colab.ipynb).
2. Jalankan sel berurutan. Hasil tiap langkah tersimpan ke Google Drive (`MyDrive/stress-research`).
3. Kalau sesi Colab terputus, jalankan lagi sel 0, 1, 2 lalu sel yang terputus. Run yang sudah
   selesai dilewati otomatis (checkpoint).

## Aturan

- Protokol evaluasi dikunci di `PROTOCOL.md` (tag `protocol-v1`). Perubahan setelahnya dicatat
  sebagai deviasi.
- Data mentah tidak diunggah ke repo. Skrip unduh memeriksa checksum SHA-256.
- Semua angka di naskah diambil dari file di `results/` (lihat `src/make_tables.py`).
