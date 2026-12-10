# Dashboard Streamlit: Hasil 5 Skenario TCGA-LUAD EGFR

Menampilkan hasil notebook `TCGA_LUAD_5_Skenario_Pengujian_v3.ipynb` (Swin-T / DenseNet201 + ABMIL / CLAM-SB).

Sidebar: **Home** · **Skenario 1–5** · **Kesimpulan** · **Slide Gagal Uji** · **Prediksi (3 Backbone)**

## Struktur
```
app.py                          aplikasi utama
extra_pages.py                  halaman analisis slide gagal uji & prediksi 3 model
requirements.txt
data/
  Hasil_5_Skenario_v3.xlsx      <- WAJIB: salin dari Drive (Hasil_Skenario_v3)
  test_predictions_v3.csv       prediksi per slide pada 40 WSI uji (3 model × 3 seed)
  features_summary.csv          jumlah patch per WSI (dari results/feature_extraction)
  cv_folds_mutant_priority.csv  pembagian fold
  patch_counts_per_slide.csv
assets/
  macenko_samples/              contoh patch sebelum/sesudah Macenko (dibuat oleh tools/)
  figures/                      OPSIONAL: gambar PNG asli dari Drive (folder figures)
tools/make_macenko_samples.py   pembuat contoh Macenko
```

## Menjalankan
```bash
pip install -r requirements.txt
# 1. salin Hasil_5_Skenario_v3.xlsx ke data/
# 2. (opsional) salin isi folder Drive "figures" ke assets/figures/
# 3. (opsional) buat contoh Macenko untuk Home:
python tools/make_macenko_samples.py --base "G:/My Drive/TCGA-LUAD-WSI" --n-slides 2 --k 4
#   (Colab: mount Drive, --base /content/drive/MyDrive/TCGA-LUAD-WSI, lalu unduh assets/macenko_samples)
streamlit run app.py
```
Jika file Excel belum ada, aplikasi menyediakan tombol unggah di sidebar.

## Catatan
- Semua angka dibaca dari sheet Excel (Konfigurasi, CV_komposisi_fold, S1_*, S2_*, S3_*, S4_efisiensi, S5_*, AUROC_train_val_oof_uji, Kualitatif), tidak ada angka yang ditulis manual di kode.
- Untuk Streamlit Community Cloud: commit `data/` dan `assets/` ke repo (tanpa file `.svs`, `.h5`, `.pt`).
