# Klasifikasi Penyakit Daun Tanaman Famili Poaceae
## Pruning Terstruktur Berbasis Skoring Multi-Kriteria pada MobileNetV2

**Nurul Umayah Hafilda** | Universitas Hasanuddin | 2026

---

## Struktur Proyek

```
Pra Penelitian 2/
├── src/                                            # Modul Python (library)
│   ├── __init__.py
│   ├── config.py                                   # Konfigurasi terpusat
│   ├── dataset.py                                  # Loading, praproses, split, DataLoader
│   ├── model.py                                    # MobileNetV2, training, evaluasi, load/save checkpoint
│   ├── pruning.py                                  # Skor L1, GM-Ekspansi, entropi, bobot per rasio, I(c), pruning terstruktur
│   └── visualize.py                                # Confusion matrix, grafik, tabel
├── scripts/                                        # Skrip eksekusi (jalankan dari root proyek)
│   ├── 01_prepare_dataset.py                       # Persiapan dan split dataset 70/15/15 stratified
│   ├── 02_train_baseline.py                        # Training baseline MobileNetV2
│   ├── 03_ablation_study.py                        # Ablation 3 kriteria tunggal x 7 rasio (bobot dari akurasi test -- lihat catatan di "Urutan Menjalankan")
│   ├── 04_pruning_multicriteria.py                 # Pruning multi-kriteria 7 rasio (--load_weights atau --w1/--w2/--w3 manual)
│   ├── 05_generate_report.py                       # Cetak tabel + grafik dari outputs/tabel_hasil_lengkap.json
│   ├── 06_deploy_flask.py                          # Web deployment Flask (antarmuka prediksi)
│   ├── 07_recompute_weights_val.py                 # Hitung ulang w1/w2/w3 dari akurasi VALIDASI (koreksi kebocoran data di 03)
│   ├── 08_compare_channel_selection.py             # Korelasi Spearman I(c) vs kriteria tunggal, bobot lama vs baru, semua rasio
│   ├── 10_smoke_test_entropy.py                    # Uji langsung compute_entropy_scores() (determinisme, jumlah sampel, dsb.)
│   ├── 11_ablation_entropy_traincal.py             # Ablation entropi ulang dengan kalibrasi TRAIN (koreksi kebocoran data)
│   ├── 12_multicriteria_valweights.py              # Pruning multi-kriteria ulang, 7 rasio, memakai bobot val-derived
│   ├── 13_remeasure_inference.py                   # Pengukuran ulang waktu inferensi presisi (1 thread, 300 run, median+std)
│   ├── 14_eval_multicriteria_valweights_on_val.py  # Evaluasi 7 checkpoint valweights pada subset val
│   ├── 15_multiseed_validation.py                  # Validasi multi-seed (42/123/2024): baseline, rasio 20%, rasio 60%
│   ├── 16_multiseed_remaining_ratios.py            # Validasi multi-seed rasio sisanya: 10/30/40/50/70% (seed 123, 2024)
│   ├── 17_generate_final_table.py                  # Evaluasi ulang 29 checkpoint, satu protokol seragam -> tabel_hasil_lengkap.json
│   ├── 18_prepare_demo_images.py                   # Susun citra demonstrasi (top-3 benar/kelas + daftar salah prediksi)
│   └── test_system.py                              # Pengujian otomatis 7 tahap (dependensi s/d endpoint Flask)
├── dataset/                                         # TIDAK disertakan di repositori -- lihat "Sumber Dataset"
├── dataset_split/                                   # TIDAK disertakan di repositori -- lihat "Sumber Dataset"
├── checkpoints/                                     # TIDAK disertakan di repositori -- lihat "Sumber Dataset"
├── logs/                                            # Catatan proses training per epoch
├── outputs/                                         # Tabel, grafik, hasil JSON -- lihat outputs/README_OUTPUTS.md
├── requirements-core.txt                            # Paket inti (versi eksperimen)
├── requirements.txt                                 # pip freeze lengkap venv/
├── CLAUDE.md
└── README.md
```

## Sumber Dataset

`dataset/`, `dataset_split/`, dan `checkpoints/` sengaja **tidak disertakan** di repositori ini karena ukurannya (lihat CLAUDE.md Bagian 11). Dataset disusun dari tiga sumber publik, masing-masing menyumbang tiga dari sembilan kelas, lalu diseimbangkan ke 129 citra per kelas:

- **Padi** (Brown_Spot_Rice, Healthy_Rice, Leaf_Blast_Rice) -- Hasan (2023), DOI [10.17632/hx6f852hw4.2](https://doi.org/10.17632/hx6f852hw4.2)
- **Jagung** (Common_Rust_Corn, Gray_Leaf_Spot_Corn, Healthy_Corn) -- Ahmad (2025), DOI [10.17632/vy629dngm8.1](https://doi.org/10.17632/vy629dngm8.1)
- **Tebu** (Healthy_Sugarcane, Mosaic_Sugarcane, Rust_Sugarcane) -- Daphal dan Koli (2022), DOI [10.17632/9424skmnrk.1](https://doi.org/10.17632/9424skmnrk.1)

Total 1.161 citra (129 x 9 kelas), dibagi 70/15/15 stratified dengan seed 42 (lihat `scripts/01_prepare_dataset.py`).

## Hasil Utama

**Formula I(c) aktif sejak 26 Agustus 2026:** L1-norm kernel depthwise + GM-Ekspansi (jarak filter ekspansi 1x1) + entropi aktivasi, digabung dengan Weighted Sum Model. Bobot `w_k(r)` diturunkan per rasio dari akurasi VALIDASI ablasi kriteria tunggal, atau bobot seragam 1/3 sebagai pembanding. Implementasinya ada di `src/pruning.py` (`compute_l1_scores`, `compute_gm_expansion_scores`, `compute_entropy_scores`, `compute_per_ratio_weights`, `compute_importance_scores`). Formula lama (S_BN, bobot konstan) diarsipkan di CLAUDE.md Bagian 2a.

**Evaluasi utama: cross validation 5 fold** pada 1.135 citra unik (26 duplikat SHA-256 dibuang), 227 citra uji per fold. Pembanding: kontrol rasio 0% (fine-tune tanpa pemangkasan, total epoch setara 60). Rata-rata ± simpangan baku sampel (ddof=1) lintas fold:

| | L1 | GM-Ekspansi | Entropi | Bobot seragam | Bobot per rasio |
|---|---|---|---|---|---|
| Rata-rata akurasi 10-70% | 90,35 | 90,95 | 90,23 | 91,32 | 91,19 |
| Kemiringan (pp per persen) | −0,1702 | −0,1819 | −0,1441 | −0,1432 | −0,1627 |
| Penurunan terburuk dari kontrol (pp) | 11,98 | 12,42 | 9,16 | 8,37 | 8,46 |

Skor gabungan (kedua skema bobot) tidak pernah menjadi yang terburuk pada rata-rata fold di rasio 10-70%. Per sel fold x rasio, bobot per rasio terburuk di 3 dari 35 sel. Bobot per rasio dan bobot seragam setara di ketujuh rasio (selisih di dalam simpangan baku gabungan, tidak ada yang mencapai 2 pp). Hold-out 5 seed (175 citra uji) dipakai sebagai protokol kedua (`outputs/agregat_lima_seed.json`).

**Titik operasi: rasio 40%** (rasio terbesar yang berturut-turut masih dalam 2 pp dari kontrol, skrip 79):

| | Kontrol 0% | Bobot per rasio 40% |
|---|---|---|
| Akurasi uji CV 5 fold | 93,66 ± 1,69 | 92,95 ± 2,27 |
| Akurasi uji hold-out 5 seed | 95,77 ± 0,65 | 95,54 ± 1,10 |
| Jumlah parameter | 2.235.401 | 1.513.575 (turun 32,29%) |
| MACs konvolusi + linear | 299,51 M | 196,61 M (turun 34,35%) |
| Waktu inferensi CPU, median 900 run satu thread | 31,03 ms | 21,21 ms (turun 31,6%) |

Selisih akurasi di bawah 2 pp tidak diklaim sebagai peningkatan atau penurunan (Aturan 5, CLAUDE.md Bagian 4). MACs dihitung untuk konvolusi dan linear saja, tanpa suku batch normalization yang ditambahkan thop (26,71 M untuk baseline), karena BN dilebur ke konvolusi saat inferensi. Satu MAC kira-kira dua FLOP. Waktu inferensi dari `scripts/65_ukur_ulang_inferensi.py` (satu sesi terkendali). Sumber angka: `outputs/cv/agregat_cv.json`, `outputs/cv_seragam/agregat_cv_seragam.json`, `outputs/tesis/angka_bab4.json`. Berkas mana yang sah dikutip dan mana yang arsip dijelaskan di `outputs/README_OUTPUTS.md`.

## Cara Memulai

### 1. Setup Environment
```bash
cd "D:\S2 UMAYAH\TESIS\Pra Penelitian 2"
python -m venv venv
venv\Scripts\activate
pip install -r requirements-core.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
`requirements-core.txt` berisi paket inti dengan versi yang dipakai di seluruh eksperimen. `requirements.txt` adalah `pip freeze` lengkap `venv/` (termasuk paket pengembangan dan executorch).

### 2. Edit Config
Buka `src/config.py`, ubah `ROOT_DIR` sesuai path di laptop kamu.

### 3. Siapkan Dataset
Letakkan gambar ke 9 subfolder di `dataset/` (lihat "Sumber Dataset" di atas untuk sumber dan DOI):
- `Leaf_Blast_Rice/`, `Brown_Spot_Rice/`, `Healthy_Rice/`
- `Rust_Sugarcane/`, `Mosaic_Sugarcane/`, `Healthy_Sugarcane/`
- `Common_Rust_Corn/`, `Gray_Leaf_Spot_Corn/`, `Healthy_Corn/`

### 4. Jalankan Skrip
Lihat "Urutan Menjalankan" di bawah.

## Urutan Menjalankan

Alur utama dijalankan berurutan:
```bash
venv/Scripts/python.exe scripts/01_prepare_dataset.py
venv/Scripts/python.exe scripts/02_train_baseline.py
venv/Scripts/python.exe scripts/03_ablation_study.py
venv/Scripts/python.exe scripts/07_recompute_weights_val.py
venv/Scripts/python.exe scripts/04_pruning_multicriteria.py --load_weights
venv/Scripts/python.exe scripts/05_generate_report.py
venv/Scripts/python.exe scripts/06_deploy_flask.py
```

Skrip 07 kini bagian dari alur utama: bobot w1/w2/w3 harus diturunkan dari akurasi VALIDASI, bukan test (CLAUDE.md butir 4.1), sebelum dipakai untuk pruning multi-kriteria -- `04_pruning_multicriteria.py --load_weights` membaca keluaran skrip 07 (`outputs/ablation_val_results.json`), bukan keluaran mentah skrip 03. Skrip 08, 10 sampai 18 tetap **di luar** alur utama. Skrip 11 dan 12 adalah **koreksi metodologis lanjutan** (kalibrasi entropi dari val menjadi train, lalu pruning ulang dengan bobot val-derived -- lihat CLAUDE.md Bagian 9). Skrip 08, 10, 13 sampai 18 adalah **analisis lanjutan** (korelasi seleksi channel, smoke test, pengukuran ulang waktu inferensi, validasi multi-seed, tabel hasil akhir, dan penyiapan citra demonstrasi). Skrip 03/04/07/12 dan `outputs/tabel_hasil_lengkap.json` sekarang mengimplementasikan formula I(c) versi **awal/arsip** (S_BN, bobot konstan) -- lihat CLAUDE.md Bagian 2a.

**Formula I(c) aktif (26 Agustus 2026 dan seterusnya)** dijalankan lewat rantai skrip terpisah, DI LUAR alur 01-07 di atas:
```bash
venv/Scripts/python.exe scripts/43_ablation_gm_expansion.py    # ablation kriteria GM-Ekspansi tunggal, 7 rasio
venv/Scripts/python.exe scripts/44_multicriteria_per_rasio.py  # I(c) final, bobot w_k(r) per rasio
```
(`scripts/archive/42_ablation_gm.py` adalah varian GM dari bobot DEPTHWISE yang TIDAK diadopsi -- bukan bagian rantai ini, lihat `outputs/README_OUTPUTS.md` bagian `archive/lain/`.) Skrip 43 mensyaratkan skrip 01/02/07 sudah dijalankan lebih dulu (butuh `checkpoints/baseline_9class.pth` dan `outputs/ablation_val_results.json`). Skrip 44 mensyaratkan skrip 43 sudah selesai (butuh `outputs/ablation_gm_expansion.json`). Hasil: `outputs/multicriteria_per_rasio.json` -- lihat CLAUDE.md Bagian 2 untuk formula lengkap.

**Validasi multi-seed formula aktif SUDAH dijalankan** (bukan lagi pekerjaan terbuka): `scripts/45_multiseed_per_rasio.py` dan `46_multiseed_remaining5.py` (3 seed, ketujuh rasio + baseline -- hasil `outputs/multiseed_per_rasio_results.json`), `scripts/48_multiseed_single_criteria.py` (3 seed x 3 kriteria tunggal x 7 rasio -- hasil `outputs/multiseed_single_criteria_results.json`). Lihat CLAUDE.md Bagian 8 butir 9-10 untuk temuan lengkap, termasuk pencabutan klaim "rasio 20% melampaui baseline".

**Skrip 47, 49 sampai 54** adalah analisis pendukung tambahan untuk Bab IV (grafik kurva kompresi, tabel parameter/FLOPs per block, visualisasi peta fitur, daftar channel dipangkas, ablasi L1-ekspansi, sensitivitas bobot) -- tidak perlu dijalankan untuk mereproduksi I(c)/checkpoint hasil akhir, hanya untuk melengkapi laporan. Rincian tiap berkas keluarannya ada di `outputs/README_OUTPUTS.md`.

Skrip 22-41 (aset demo Android, eksplorasi kriteria redundansi lain yang TIDAK diadopsi) tidak perlu dijalankan untuk mereproduksi hasil akhir.

## Daftar Skrip

Nomor skrip mengikuti **urutan waktu pembuatan**, bukan urutan pemakaian. Nomor yang tidak terlihat di `scripts/` ada di `scripts/archive/` (eksperimen yang tidak dipakai untuk hasil final). Nomor **09, 35, dan 39 tidak pernah ada** (tidak ada jejak di folder maupun riwayat git), dan **68 dipakai dua kali** (dua skrip yang tidak saling bergantung). Nomor sengaja tidak diganti karena sudah dirujuk di CLAUDE.md, log, dan field `sumber` di JSON hasil.

Kolom "Final" menandai skrip yang angkanya dipakai di paper atau tesis.

| Kelompok | Skrip | Isi | Final |
|---|---|---|---|
| Persiapan | 01, 02 | Split 70/15/15 seed 42, baseline MobileNetV2 30 epoch (`baseline_9class.pth`) | ya |
| | 28 | Audit EXIF citra `dataset_split/` | |
| | test_system | Uji otomatis 75 komponen sebelum eksperimen | |
| Formula lama (S_BN, bobot konstan, CLAUDE.md 2a) | 03, 07, 11 | Ablasi L1 dan Entropi seed 42 dan evaluasi validasinya. **Masih prasyarat formula aktif**: akurasi validasi L1/Entropi di `ablation_val_results.json` adalah dasar bobot per rasio | ya (validasi) |
| | 04, 05, 10, 12, 17 | Pruning, laporan, dan tabel formula lama | |
| Formula aktif | 43 | Ablasi GM-Ekspansi seed 42, 7 rasio (validasi untuk bobot) | ya |
| | 44 | I(c) dengan bobot per rasio dari validasi (`multicriteria_per_rasio.json`) | ya (bobot) |
| Multi-seed 3 seed | 45, 46 | Formula aktif, seed 42/123/2024 | ya (seed 123/2024) |
| | 48 | Kriteria tunggal L1/GM/Entropi, seed 123/2024 | ya (seed 123/2024) |
| | 67 | Kontrol rasio 0% (fine-tune tanpa pruning) | ya |
| | 68_ablasi_bobot_seragam | Bobot seragam 1/3 | ya |
| | 66 | Pembanding Val-selected dan metrik kurva | |
| Hold-out 5 seed (Tabel II paper) | 69 | Seed 7/99 semua metode, seed 42 di-reset | ya |
| | 70 | Agregat 5 seed (`agregat_lima_seed.json`) | ya |
| | 71, 68_confusion_kontrol_rasio0 | Confusion matrix (Tabel IV, kontrol) | ya |
| | 72 | Dampak 6 citra uji duplikat pada hold-out | ya |
| Cross validation 5 fold (tesis) | 73 | Training 150 run per fold (`outputs/cv/manifest_cv.json`) | ya |
| | 74 | Agregat CV, H1/H2 sesuai rencana terkunci (`outputs/cv/agregat_cv.json`) | ya |
| Analisis pendukung Bab IV | 47, 49-54, 56 | Kurva kompresi, parameter per blok, peta fitur, MACs/FLOPs, channel dipangkas, ablasi L1-ekspansi, sensitivitas bobot | ya |
| | 65 | Waktu inferensi resmi, satu sesi terkendali (`inferensi_ulang_satu_sesi.json`) | ya |
| Eksplorasi rasio adaptif (tidak diadopsi) | 57-61 | Rasio pemangkasan per layer, tanpa training | |
| | 62, 63 | Inventarisasi akurasi test dan confusion matrix 3 seed | |
| Paper | 64 | Gambar dan tabel LaTeX paper (`--lima-seed` untuk Fig. accuracy) | ya |
| Cross validation 5 fold (lanjutan) | 75, 76 | Uji H1/H2 versi Tabel 11 proposal (CV dan hold-out) | ya |
| | 81, 82 | Bobot seragam di CV (35 run) dan agregasinya | ya |
| Dokumen tesis | 77, 79 | Gambar CV, tabel duplikat, angka Bab IV (efisiensi, titik operasi) | ya |
| | 78, 80, tesis_docx_util | Bab III, Bab IV, dan Bab V (.docx) dari JSON | ya |
| Paper | 83-85 | Angka, gambar, dan draf Word/PDF paper ICERA (ditunda) | |
| | 86, 87 | Angka tambahan dan draf naskah jurnal SN Computer Science | ya |
| Uji | 88 | Uji regresi fungsi formula aktif di `src/pruning.py` | |
| Deployment | 06 | Flask demo (default rasio 40%, panel efisiensi dari angka resmi) | |
| | 18-27, 55 | Ekspor ExecuTorch (20/40/60%), aset Android, citra demo sidang | |
| Arsip (`scripts/archive/`) | 08, 13-16 | Analisis dan multi-seed formula lama | |
| | 29-34 | Eksplorasi bobot dan alokasi kalibrasi entropi | |
| | 36-38, 40-42 | Eksplorasi kriteria redundansi sebelum GM-Ekspansi dipilih | |
| | 64_..._sebelum_* | Cadangan skrip 64 sebelum revisi label | |

## Opsi Command Line

### 01_prepare_dataset.py
```bash
python scripts/01_prepare_dataset.py --max_per_class 400     # Batasi per kelas
python scripts/01_prepare_dataset.py --force_resplit          # Split ulang
```

### 02_train_baseline.py
```bash
python scripts/02_train_baseline.py --epochs 50 --lr 0.0005
python scripts/02_train_baseline.py --resume                  # Lanjutkan training
```

### 03_ablation_study.py
```bash
python scripts/03_ablation_study.py --ratio 0.3               # Satu rasio
python scripts/03_ablation_study.py --all_ratios               # Semua rasio
python scripts/03_ablation_study.py --epochs 5                 # Epoch ablation
```

### 04_pruning_multicriteria.py
```bash
python scripts/04_pruning_multicriteria.py --load_weights      # Bobot dari ablation
python scripts/04_pruning_multicriteria.py --ratios 0.2 0.3 0.4  # Rasio tertentu
python scripts/04_pruning_multicriteria.py --w1 0.35 --w2 0.34 --w3 0.31  # Bobot manual
```

### 06_deploy_flask.py
```bash
python scripts/06_deploy_flask.py --port 8080
python scripts/06_deploy_flask.py --host 127.0.0.1 --debug
```
