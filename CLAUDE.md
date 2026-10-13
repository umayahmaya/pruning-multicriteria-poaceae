# Konteks Proyek Penelitian Tesis

Dokumen ini dibaca otomatis oleh Claude Code pada setiap sesi baru. Isinya adalah konteks penelitian, aturan metodologis yang tidak boleh dilanggar, dan konvensi kerja pada repositori ini.

---

## 1. Identitas Penelitian

**Peneliti:** Nurul Umayah Hafilda (Maya)
**Program:** S2 Teknik Informatika, Universitas Hasanuddin
**Pembimbing:** Prof. Zahir

**Judul tesis:**
Model Klasifikasi Penyakit Daun Tanaman Famili Poaceae Menggunakan Pruning Terstruktur Berbasis Skoring Multi-Kriteria pada MobileNetV2

**Kontribusi metodologis utama:**
Fungsi skoring kepentingan channel berbasis multi-kriteria (L1-norm, jarak antar-channel conv ekspansi/GM, entropi Shannon) untuk pruning terstruktur pada MobileNetV2, bobot per-kriteria diadaptasi dari Weighted Sum Model (Fishburn, 1967) dan sejak 26 Agustus 2026 diturunkan secara adaptif per rasio pemangkasan dari akurasi validasi (lihat Bagian 2).

---

## 2. Metodologi Inti

**Status (10 September 2026):** bagian ini mendeskripsikan formula yang AKTIF dipakai sebagai kontribusi metodologis tesis sejak 26 Agustus 2026. Formula sebelumnya (dipakai sampai awal Agustus 2026, menghasilkan `outputs/tabel_hasil_lengkap.json`) diarsipkan di Bagian 2a untuk ketertelusuran, bukan dihapus.

### Fungsi skoring

```
I(c) = w_L1(r) * S_L1(c) + w_GM(r) * S_GM(c) + w_Ent(r) * S_H(c)
```

Ketiga komponen dinormalisasi min-max per layer sebelum digabungkan, sehingga `I(c)` berada pada rentang [0, 1] sebagai convex combination. Skor mentah S_L1/S_GM/S_H sendiri TIDAK bergantung rasio pemangkasan `r` -- dihitung sekali dari `checkpoints/baseline_9class.pth` dan dipakai ulang untuk ketujuh rasio. Yang bergantung `r` hanyalah bobot `w_k(r)` (lihat subbagian berikut) dan rasio pemangkasan itu sendiri.

| Simbol | Kriteria | Sumber nilai | Sifat |
|---|---|---|---|
| S_L1 | L1-norm bobot filter | Bobot depthwise conv 3x3 | Data-free |
| S_GM | Skor GM-Ekspansi: `sum_{j != c} \|\|W_c - W_j\|\|_2` (jumlah jarak Euclidean berpasangan ke seluruh channel lain di layer yang sama; kecil = redundan = dipangkas) | Bobot conv ekspansi 1x1 (sebelum depthwise) | Data-free |
| S_H | Entropi Shannon feature map | Output feature map, 256 bin | Butuh data kalibrasi |

**Catatan versi:** kriteria kedua semula S_BN (skala gamma batch norm setelah depthwise), diganti S_GM-Ekspansi pada 26 Agustus 2026 (`scripts/43_ablation_gm_expansion.py`), setelah eksplorasi lanjutan pertengahan Agustus 2026 (skrip `22` sampai `43`, belum di-commit ke git) membandingkan beberapa varian kriteria berbasis redundansi channel -- termasuk GM dari bobot depthwise (`src/archive/gm_scores.py`, `scripts/archive/42_ablation_gm.py`), GM/kosinus dari conv ekspansi terhadap median geometrik (`scripts/archive/36_skor_redundansi.py`), korelasi antar-lapisan, dan skema alokasi anggaran kalibrasi entropi. S_GM-Ekspansi (jarak berpasangan dari bobot conv ekspansi) yang akhirnya diadopsi.

### Bobot: per-rasio, diturunkan dari akurasi validasi ablation kriteria tunggal

Sejak 26 Agustus 2026 (`scripts/44_multicriteria_per_rasio.py`), bobot TIDAK LAGI konstan di seluruh rasio (beda dari versi awal, Bagian 2a). Untuk tiap rasio pemangkasan `r`, bobot diturunkan dari selisih akurasi VALIDASI ketiga ablation kriteria tunggal (L1, GM-Ekspansi, Entropi) pada rasio `r` yang sama:

```
d_k(r) = Acc_k(r) - min(Acc_L1(r), Acc_GM(r), Acc_Ent(r)) + 0.01
w_k(r) = d_k(r) / (d_L1(r) + d_GM(r) + d_Ent(r))
```

(selisih akurasi terhadap kriteria terlemah pada rasio itu, plus 0,01 supaya kriteria terlemah tetap mendapat bobot kecil positif -- bukan nol). Konsisten dengan Aturan 1 (Bagian 4): akurasi validasi dipakai untuk keputusan bobot, akurasi test HANYA untuk pelaporan akhir dan TIDAK PERNAH dipakai memilih apa pun (dicatat eksplisit di `outputs/multicriteria_per_rasio.json`).

Sumber akurasi ablation kriteria tunggal: L1 dan Entropi dari `outputs/ablation_val_results.json` (tidak berubah dari versi awal), GM-Ekspansi dari `outputs/ablation_gm_expansion.json`.

| Rasio | w_L1 | w_GM | w_Ent |
|---|---|---|---|
| 10% | 0,333 | 0,333 | 0,333 |
| 20% | 0,280 | 0,280 | 0,441 |
| 30% | 0,455 | 0,333 | 0,212 |
| 40% | 0,544 | 0,333 | 0,122 |
| 50% | 0,466 | 0,466 | 0,069 |
| 60% | 0,170 | 0,562 | 0,268 |
| 70% | 0,086 | 0,383 | 0,531 |

Hasil lengkap per rasio (bobot, akurasi val/test, params, ukuran model, FLOPs, waktu inferensi): `outputs/multicriteria_per_rasio.json`.

### 2a. Formula versi awal (diarsipkan, bukan lagi metodologi resmi)

Dipakai sampai awal Agustus 2026, menghasilkan `outputs/tabel_hasil_lengkap.json` (checkpoint `multicriteria_*_valweights.pth`). Skrip yang mengimplementasikannya (`03`, `04`, `07`, `12`) TIDAK dihapus dan tetap reproducible, tapi jangan dianggap sebagai hasil akhir tesis tanpa instruksi eksplisit.

```
I(c) = w1 * S_L1(c) + w2 * S_BN(c) + w3 * S_H(c)   (bobot KONSTAN di semua rasio)
```

S_BN = skala gamma batch norm pada layer BN setelah depthwise conv, data-free.

```
w1 = 0.3361   (L1-norm)      -- setelah koreksi val, lihat Bagian 8 butir 1
w2 = 0.3320   (BN gamma)
w3 = 0.3320   (Entropi)
```

Bobot sebelum koreksi (keliru, diturunkan dari akurasi TEST): w1=0,3401 / w2=0,3259 / w3=0,3340.

### Lokasi pemangkasan

Pruning hanya diterapkan pada **channel intermediate di dalam inverted residual block**, yaitu hasil expansion conv 1x1 yang diteruskan ke depthwise conv 3x3 lalu ke projection conv 1x1.

Jumlah channel input dan output block **tidak pernah diubah**. Konsekuensinya, koneksi residual tetap valid dan tidak ada dependency yang merambat antar block.

Ketika satu channel intermediate dipangkas, tiga hal harus dihapus bersamaan:
1. Baris bobot pada expansion conv
2. Parameter BN terkait (gamma, beta, running_mean, running_var)
3. Grup depthwise dan kolom input pada projection conv

---

## 3. Dataset

Sembilan kelas dari tiga tanaman famili Poaceae, digabung dalam satu model.

**Urutan alfabetis kelas:**
1. Brown_Spot_Rice
2. Common_Rust_Corn
3. Gray_Leaf_Spot_Corn
4. Healthy_Corn
5. Healthy_Rice
6. Healthy_Sugarcane
7. Leaf_Blast_Rice
8. Mosaic_Sugarcane
9. Rust_Sugarcane

**Komposisi:** 129 gambar per kelas, total 1.161 gambar
**Split:** 70 / 15 / 15 stratified, seed = 42
**Jumlah gambar uji:** sekitar 174, sehingga satu gambar setara 0,57 persen akurasi

**Sumber dataset:**
- Padi: Hasan (2023), DOI 10.17632/hx6f852hw4.2
- Tebu: Daphal dan Koli (2022), DOI 10.17632/9424skmnrk.1
- Jagung: Ahmad (2025), DOI 10.17632/vy629dngm8.1

---

## 4. Aturan Metodologis yang Tidak Boleh Dilanggar

Aturan berikut bersifat mengikat. Jika menemukan kode yang melanggar salah satunya, laporkan sebelum mengubah apa pun.

1. **Bobot ablation harus diturunkan dari akurasi data validasi, bukan data uji.** Menurunkan bobot dari data uji lalu mengevaluasi pada data uji yang sama adalah kebocoran data dan penalaran melingkar.

2. **Gambar kalibrasi entropi harus berasal dari data latih.** Tidak boleh dari data validasi maupun data uji.

3. **Jumlah gambar kalibrasi harus proporsional per kelas.** Untuk konfigurasi sembilan kelas, gunakan sekitar 25 gambar per kelas.

4. **Total epoch baseline dan model hasil pruning harus setara** agar perbandingan adil.

5. **Klaim akurasi harus mempertimbangkan resolusi 0,57 persen per gambar.** Selisih di bawah 2 persen tidak boleh diklaim sebagai peningkatan tanpa pengujian multi-seed.

6. **Pruning harus terstruktur, bukan unstructured.** Dimensi tensor harus benar-benar mengecil karena klaim penelitian mencakup FLOPs dan waktu inferensi, bukan hanya ukuran file.

7. **Setiap sitasi wajib disertai DOI yang sudah diverifikasi.** Dilarang menyebut paper, jurnal, atau penulis tanpa DOI yang bisa ditelusuri.

---

## 5. Metode yang Sudah Dibuang dari Metodologi Final

Jangan menyarankan atau menambahkan kembali metode berikut tanpa instruksi eksplisit.

- **Knowledge distillation.** Sudah diuji pada rasio 30, 40, dan 50 persen. Hasilnya konsisten menurunkan akurasi. Hasil negatif ini didokumentasikan sebagai temuan, bukan kegagalan.
- **Quantization INT8.** Dihapus dari metodologi final atas instruksi pembimbing. Data eksperimen lama disimpan sebagai arsip saja. Bisa kembali hanya jika target deployment berubah ke ESP32.

---

## 6. Struktur Repositori

Lokasi proyek: `D:\S2 UMAYAH\TESIS\Pra Penelitian 2`

```
Pra Penelitian 2/
  src/                    modul inti (config, dataset, model, pruning, visualize)
  scripts/                skrip eksekusi bernomor 01 sampai 06 dan test_system
  dataset/                data mentah sembilan kelas sebelum dipecah
  dataset_split/          hasil split 70/15/15 stratified, seed 42
  checkpoints/            file .pth hasil training
  outputs/                tabel, grafik, confusion matrix, laporan
  logs/                   catatan proses training per epoch
  venv/                   virtual environment
  CLAUDE.md               dokumen ini
  README.md
  requirements.txt
  .gitignore
```

Catatan penting soal lokasi file:
- Skrip bernomor berada di dalam `scripts/`, bukan di root. Jalankan dari root proyek agar path relatif tetap benar.
- `dataset/` berisi data mentah, sedangkan `dataset_split/` berisi hasil pembagian. Jangan tertukar. Gambar kalibrasi entropi harus diambil dari bagian train pada `dataset_split/`.
- Hasil eksperimen disimpan di `outputs/`, bukan `results/`.

**Lingkungan:** Python dengan virtual environment di `venv/` (PyTorch 2.13.0+cpu), laptop Windows tanpa GPU. **Seluruh training dan evaluasi di proyek ini, termasuk skrip 03, 11, 43, 44, 45, 46, 48, dan kontrol rasio 0% (skrip 67), dijalankan di CPU AMD Ryzen 3 5300U yang sama.** Tidak pernah ada training di Google Colab atau GPU (dikonfirmasi penulis 2026-10-02). Skrip baru yang melatih model wajib memakai `torch.device("cpu")` supaya setara dengan hasil yang sudah ada.
**Deployment:** Flask untuk antarmuka web.
**Repositori:** lihat Bagian 11 untuk konvensi remote Git yang berlaku saat ini.

---

## 7. Konvensi Kerja

- Semua perubahan konfigurasi masuk lewat `src/config.py`, jangan menulis nilai konstanta langsung di skrip.
- **Jangan mengubah file di `src/` atau `checkpoints/` selagi ada proses training berjalan di terminal.** Training pada CPU memakan waktu sangat lama dan tidak boleh terganggu.
- Jangan menghapus atau menimpa file di `checkpoints/` tanpa konfirmasi.
- Setiap eksperimen harus reproducible, jadi seed tetap 42 kecuali sedang menjalankan uji multi-seed.
- Jangan menghapus isi `dataset_split/` tanpa konfirmasi, karena pembagian data harus konsisten di seluruh eksperimen.
- Dokumen akhir memakai python-docx, bukan pandoc, karena pandoc merusak format tabel.
- **Naskah LaTeX paper (aturan sejak 2026-10-02):**
  - Setiap blok `figure`/`figure*`/`table`/`table*` diletakkan di dekat subbab yang PERTAMA kali merujuknya (`\ref`), tepat sebelum subbab itu atau di dalamnya, supaya nomor gambar dan tabel urut sesuai kemunculan rujukan di teks. Setelah memindah atau menambah float, cek urutan `\label` terhadap urutan `\ref` pertama.
  - SELALU edit dari versi terbaru, yaitu `outputs/figures_paper/icghit2027_pruning.tex`. Sebelum mengganti file itu dengan salinan dari luar (Downloads, Claude chat, Overleaf), bandingkan dulu dengan `diff`. Bila salinan luar lebih lama atau kehilangan revisi, JANGAN timpa, terapkan saja perubahan yang dimaksud ke versi terbaru. (2026-10-02: `Downloads/icghit2027_pruning.tex` ternyata versi 28 September, sehingga tidak dipakai.)
  - Sebelum perubahan besar, simpan cadangan `icghit2027_pruning_sebelum_<alasan>.tex` di folder yang sama.
- **Gaya bahasa naskah paper DAN tesis (aturan sejak 2026-10-04, atas permintaan pembimbing):** jangan pakai kata "aware" (termasuk "ratio-aware") dan jangan pakai gaya bahasa khas AI. Gunakan "per-ratio weights" di paper dan "bobot per rasio" di tesis. Tulis dengan kalimat pendek dan kata kerja biasa ("combine", bukan "fuse"/"fusion"). Hindari kata seperti hedge, leverage, robust, seamless, crucial, notably, furthermore, moreover, delve, pivotal, comprehensive, highlight, underscore, showcase, landscape, realm, harness, novel, remarkable, essentially. Tanpa em-dash dan titik koma. Label metode usulan di Tabel II dan legenda Fig. accuracy: "Per-ratio weights (ours)", pembandingnya "Uniform weights".
- Format dokumen tesis: B5 ukuran 17,60 x 25,00 cm, Arial 10pt, spasi 1,15, margin 2,25 cm.
- **Skala fraksi vs persen -- hindari penskalaan ganda.** Rasio pemangkasan dan batas cap di seluruh skrip eksplorasi rasio adaptif (`scripts/57` sampai `60`) disimpan sebagai FRAKSI (0-1, mis. `RASIO_LOKAL_DIUJI = [0.10, ..., 0.70]`), BUKAN persen (0-100). Bug penskalaan ganda (membagi ulang dengan 100 nilai yang SUDAH berupa fraksi, sehingga batas 60% terbaca jadi 0,6%) terjadi DUA KALI berturut-turut -- `scripts/59_validasi_dan_pengaman_rasio_adaptif.py` dan `scripts/60_perbandingan_seragam_vs_adaptif.py` (keduanya ditemukan lewat hasil yang jelas tidak masuk akal -- rasio tercapai <1% padahal target 20-50%, atau total channel dipangkas 29 padahal seharusnya ratusan -- dan diperbaiki di tempat, 2026-09-29). Akar penyebab kedua kejadian sama: nama variabel yang mengandung kata "persen" padahal isinya sudah fraksi (mis. `batas_per_layer_persen`, `batas_c[b] / 100`), sehingga pembagian dengan 100 terlihat benar secara sintaks tapi salah secara semantik. Untuk skrip adaptif berikutnya: (1) beri nama variabel eksplisit sesuai skala sebenarnya (`_fraksi` untuk 0-1, `_persen` HANYA kalau memang 0-100, jangan dicampur), (2) cetak nilai ANTARA (mis. `maks_pangkas_per_layer`) secara manual dan periksa masuk akal SEBELUM dipakai di loop simulasi/training besar, jangan menunggu hasil akhir untuk ketahuan salah.

---

## 8. Pekerjaan yang Masih Terbuka

1. ~~Verifikasi apakah bobot ablation diturunkan dari akurasi validasi atau akurasi uji, perbaiki jika perlu.~~ **SELESAI.** Bobot lama (`outputs/archive/bn_gamma/ablation_results.json`) ternyata diturunkan dari akurasi test. Diperbaiki lewat `07_recompute_weights_val.py`, yang menghasilkan `optimal_weights_val` dari akurasi val di `outputs/ablation_val_results.json`. Dipakai oleh `12_multicriteria_valweights.py` dan kini juga oleh `04_pruning_multicriteria.py --load_weights`.
2. ~~Sesuaikan jumlah gambar kalibrasi entropi untuk konfigurasi sembilan kelas.~~ **SELESAI.** `compute_entropy_scores()` di `src/pruning.py` diperbaiki: 20 citra/kelas (180 total untuk 9 kelas), diambil dari train split (bukan val), deterministik, transform evaluasi tanpa augmentasi. Diverifikasi lewat `10_smoke_test_entropy.py`, dipakai ulang untuk ablation entropi di `11_ablation_entropy_traincal.py`.
3. ~~Hitung korelasi peringkat (Spearman atau Kendall tau) antara I(c) dan tiap kriteria tunggal, serta persentase channel yang berbeda pilihannya pada rasio 30 persen.~~ **SELESAI.** Dihitung di `scripts/archive/08_compare_channel_selection.py`, diperluas ke seluruh 7 rasio (bukan hanya 30%). Hasil di `outputs/archive/bn_gamma/channel_selection_comparison.json`.
4. **SELESAI (2026-10-04) untuk formula aktif.** Ablasi bobot seragam (1/3, 1/3, 1/3) dijalankan lewat `scripts/68_ablasi_bobot_seragam.py` di rasio 20-70%, seed 42/123/2024 (18 run, 12,85 jam, CPU yang sama, protokol identik skrip 45/46). Rasio 10% tidak dijalankan karena bobot per-rasio di 10% sudah 1/3 sehingga mask-nya identik. Hasil: `outputs/ablasi_bobot_seragam.json`, checkpoint `checkpoints/ablasi_seragam_{20..70}pct_seed{42,123,2024}.pth`. Jumlah parameter identik dengan model resmi di keenam rasio.

   | Rasio | Seragam (test, mean ± std ddof=1) | Per-rasio resmi | Selisih (resmi − seragam) |
   |---|---|---|---|
   | 10% | 95,43 ± 0,57 (identik) | 95,43 ± 0,57 | 0,00 pp |
   | 20% | 94,29 ± 0,99 | 96,19 ± 1,19 | +1,90 pp |
   | 30% | 95,43 ± 1,98 | 96,38 ± 0,33 | +0,95 pp |
   | 40% | 95,81 ± 0,87 | 96,19 ± 0,33 | +0,38 pp |
   | 50% | 94,29 ± 0,99 | 92,76 ± 1,75 | −1,52 pp |
   | 60% | 88,95 ± 1,75 | 89,33 ± 0,66 | +0,38 pp |
   | 70% | 86,10 ± 1,44 | 88,76 ± 0,33 | +2,67 pp |

   Ringkasan 10-70% (seragam vs resmi, definisi sama dengan skrip 66): mean 92,90 vs 93,58, worst drop vs kontrol 96,00 adalah 9,90 vs 7,24 pp, slope −0,1422 vs −0,1333, R² 0,65 vs 0,75, rata-rata std 20-70% 1,34 vs 0,76. Bobot per-rasio lebih tinggi di 5 dari 6 rasio, lebih rendah di 50%. Hanya selisih 70% yang melebihi ambang 2 pp Aturan 5. Bobot seragam tidak pernah terburuk di antara L1/GM/Entropi/seragam/resmi di rasio mana pun. Masuk paper 2026-10-04 (kolom "Uniform weights" Tabel II, paragraf di V-B, kontribusi 2, abstrak, Limitations).

   **Catatan penomoran:** ada DUA skrip berawalan 68, yaitu `scripts/68_ablasi_bobot_seragam.py` (ablasi ini) dan `scripts/68_confusion_kontrol_rasio0.py` (confusion kontrol, butir 5). Keduanya tidak saling bergantung. Nama sengaja tidak diganti karena sudah dirujuk di dokumen ini dan di log.

   Catatan lama (formula versi awal, Bagian 2a): eksperimen kontrol dengan bobot rata sepertiga sebagai pembanding tidak dijalankan terpisah. Bobot hasil ablation (w1=0,3361, w2=0,3320, w3=0,3320) sudah sangat dekat dengan sepertiga. Uji sensitivitas bobot di `scripts/archive/08_compare_channel_selection.py` (perbandingan bobot lama vs baru, selisih hingga ~0,006 per bobot) menunjukkan perubahan bobot sebesar itu hanya mengubah 0,14 sampai 0,39 persen pilihan channel dengan Spearman 0,9999 di seluruh 7 rasio (lihat `outputs/archive/bn_gamma/channel_selection_comparison.json`), sehingga eksperimen kontrol bobot rata sepertiga terpisah diperkirakan tidak akan memberi informasi baru.
5. ~~Verifikasi kesetaraan total epoch antara baseline dan model hasil pruning.~~ **SELESAI SUNGGUHAN (2026-10-02)** -- status "SELESAI" sebelumnya KELIRU. Dulu hanya dicek bahwa `BASELINE_EPOCHS` dan `FINETUNE_EPOCHS` sama-sama 30, padahal total epoch tidak setara: baseline lama (`outputs/multiseed_results.json`, `scripts/archive/15_multiseed_validation.py:122-131`) dilatih 30 epoch dari ImageNet (LR 1e-3) secara independen per seed, sedangkan model pruned (skrip 45/46/48) memuat `baseline_9class.pth` (seed 42, 30 epoch) lalu di-fine-tune 30 epoch lagi (LR 1e-4), total 60 epoch, dan ketiga seed berangkat dari checkpoint yang sama. Aturan 4 baru benar-benar terpenuhi lewat **kontrol rasio 0%** (`scripts/67_baseline_kontrol_rasio0.py`): `baseline_9class.pth` di-fine-tune 30 epoch tanpa pruning dengan protokol identik model pruned, di CPU yang sama. Kini semua model berangkat dari checkpoint yang sama, menerima total 60 epoch, dan seed hanya memvariasikan fine-tuning.

   **Hasil kontrol rasio 0%** (`outputs/baseline_kontrol_rasio0.json`, test 175 citra):
   | Seed | Val | Test |
   |---|---|---|
   | 42 | 94,83% | 95,43% |
   | 123 | 94,83% | 96,00% |
   | 2024 | 94,25% | 96,57% |
   | **Mean ± std (ddof=1)** | | **96,00 ± 0,57** |

   Kontrol ini menjadi acuan baseline UTAMA di paper dan tesis sejak 2026-10-02 (baris 0% Tabel II, titik 0% dan garis putus-putus Fig. 1, Worst drop). Baseline lama (95,43 ± 0,99, ddof=1) hanya disebut sebagai referensi.

   **Pembaruan 2026-10-08:** kontrol ditambah seed 7 dan 99 (skrip 69 tahap B: 96,00% dan 94,86%). Acuan di naskah sekarang **95,77 ± 0,65 (5 seed, ddof=1)**, lihat butir 16. Tabel 3 seed di atas tetap sebagai catatan historis.

   **Pembaruan 2026-10-08 (pemangkasan ke 6 halaman):** baseline lama 95,43 ± 0,99 (3 run independen dari ImageNet, 30 epoch, tanpa tahap kedua) **sudah TIDAK disebut lagi di paper**. Kalimat rujukannya di Subbab IV-B dihapus atas permintaan penulis. Angka itu tetap ada di `outputs/multiseed_results.json` dan field `worst_drop_vs_baseline_lama` skrip 66, dan boleh dipakai di tesis sebagai referensi bila perlu.

   **Confusion kontrol** (`scripts/68_confusion_kontrol_rasio0.py`, `outputs/confusion_kontrol_rasio0.json`, protokol identik skrip 63): rata-rata 3 seed 7,00 error total, 1,00 lintas tanaman, pasangan tersering Leaf_Blast_Rice -> Brown_Spot_Rice (2,33). Baseline lama: 8,00 / 1,00.

   **Worst drop terhadap kontrol 96,00** (`scripts/66_baseline_seleksi_validasi.py`, `outputs/val_selected_baseline.json`, field `worst_drop_vs_baseline`; nilai terhadap baseline lama di `worst_drop_vs_baseline_lama`): Multi 7,24 pp, Entropi 10,86, Val-selected 10,86, GM 11,43, L1 13,52. Mean acc. 10-70%, slope, dan R2 tidak berubah karena tidak bergantung baseline.
6. ~~Pertimbangkan pengujian tiga seed pada konfigurasi optimal untuk melaporkan rata-rata dan simpangan baku.~~ **SELESAI.** Dijalankan di `scripts/archive/15_multiseed_validation.py` (baseline, rasio 20%, rasio 60%; seed 42/123/2024) dan `scripts/archive/16_multiseed_remaining_ratios.py` (rasio 10/30/40/50/70%; seed 123/2024, seed 42 dipakai ulang dari `12_multicriteria_valweights.py`). Hasil di `outputs/multiseed_results.json`, `outputs/archive/bobot_tunggal/multiseed_remaining_results.json`, dan `outputs/archive/bobot_tunggal/multiseed_seed{42,123,2024}.json`.
7. ~~(Prioritas sedang, ditemukan 2026-08-03) Alur utama 01→06 di README.md tidak mandiri tanpa menjalankan skrip 07 dulu, karena 04_pruning_multicriteria.py --load_weights mensyaratkan outputs/ablation_val_results.json yang hanya dihasilkan skrip 07.~~ **SELESAI (2026-08-03).** README.md Bagian "Urutan Menjalankan" diperbarui: skrip 07 dimasukkan ke alur utama di antara 03 dan 04 (urutan menjadi 01, 02, 03, 07, 04, 05, 06), dengan penjelasan bahwa 07 wajib dijalankan karena bobot harus diturunkan dari akurasi validasi sebelum pruning. Skrip 08, 10 sampai 18 tetap didokumentasikan sebagai koreksi metodologis lanjutan (11, 12) dan analisis lanjutan (sisanya), di luar alur utama.
8. ~~(ditemukan 2026-08-04) executorch.runtime.Runtime gagal dimuat di venv/ untuk uji ekspor ExecuTorch, sehingga kesamaan prediksi dan selisih logit belum terverifikasi.~~ **SELESAI (2026-08-04).** `19_test_executorch_export.py` (di `venv/`) memverifikasi poin 1 (ekspor berhasil) dan poin 2 (ukuran berkas) untuk baseline/rasio 20%/rasio 60% -- 8,734 MB, 7,338 MB, 4,537 MB. `20_test_executorch_runtime.py` (di `venv_mobile/`) melengkapi poin 3 dan 4: untuk ketiga model, 20/20 prediksi PyTorch vs ExecuTorch identik, selisih logit maksimum di orde 1e-05 (noise floating-point). Hasil di `outputs/archive/lain/executorch_runtime_test.json`.

   Akar masalah: executorch 1.3.1 (versi terbaru di PyPI) memiliki modul native `_portable_lib` yang gagal dimuat di Windows untuk SEMUA kombinasi torch yang dicoba (torch 2.13.0+cpu yang terpasang di `venv/`, torch 2.13.0 default PyPI, torch nightly 2.14.0.dev) -- kemungkinan cacat pada wheel Windows rilis itu sendiri, bukan soal versi torch. executorch 1.0.1 dengan torch 2.9.1+cpu (versi yang secara eksplisit ia syaratkan) terbukti berfungsi.

   `venv_mobile/` (gitignored, tidak di-commit) adalah lingkungan Python 3.11 terpisah khusus untuk ini. `venv/` (lingkungan penelitian utama) TIDAK diubah lagi untuk mengejar kecocokan versi torch dengan executorch (tidak dipasangi torch nightly dsb.) -- satu-satunya perubahan di `venv/` adalah instalasi `executorch==1.3.1` itu sendiri (untuk `19_test_executorch_export.py`), yang sebagai efek samping menurunkan `scikit-learn` dari 1.9.0 ke 1.7.1 (dependensi transitif `torchao`). Hanya `train_test_split` dan `sklearn.metrics` yang dipakai di proyek ini, API yang stabil di kedua versi. `test_system.py` dijalankan ulang setelah instalasi dan tetap lulus 75 dari 75. `requirements.txt` diperbarui lewat `pip freeze` untuk mencerminkan kondisi `venv/` yang sekarang.

   Cara reproduksi `venv_mobile/`:
   ```
   py -3.11 -m venv venv_mobile
   venv_mobile/Scripts/python.exe -m pip install "executorch==1.0.1"
   venv_mobile/Scripts/python.exe -m pip install "torchvision==0.24.1"
   ```
   (torch 2.9.1+cpu terpasang otomatis sebagai dependensi executorch==1.0.1). `flatc` (kompilator FlatBuffers, dibutuhkan saat serialisasi .pte) di-resolve otomatis lewat env var `FLATC_EXECUTABLE` di dalam `20_test_executorch_runtime.py` sendiri karena `venv_mobile/Scripts` tidak selalu ada di PATH -- tidak perlu setup manual tambahan.

9. **SELESAI (2026-08-26), didokumentasikan di sini 2026-09-10, diperbarui 2026-09-11 setelah validasi multi-seed 20%/60%, DIKOREKSI 2026-09-24 setelah ditemukan cakupan sebenarnya sudah lengkap 7 rasio.** Kriteria kedua I(c) diganti dari S_BN ke S_GM-Ekspansi dan skema bobot diganti dari konstan ke per-rasio -- lihat Bagian 2 (formula aktif) dan Bagian 2a (formula lama, diarsipkan). Hasil seed 42 (tarikan tunggal, RNG sekuensial -- lihat Bagian 9 keterbatasan metodologis): `outputs/multicriteria_per_rasio.json`. Hasil validasi 3 seed (42/123/2024): `outputs/multiseed_per_rasio_results.json`, dihasilkan `scripts/45_multiseed_per_rasio.py` (rasio 20%/60%, 3,15 jam) + `scripts/46_multiseed_remaining5.py` (rasio 10/30/40/50/70%, 11,58 jam) -- **total 14,73 jam, KEDUANYA SUDAH SELESAI, mencakup ketujuh rasio + baseline**, bukan cuma 3 titik seperti sempat tertulis di versi entri ini sebelum 2026-09-24 (kesalahan dokumentasi murni -- file hasilnya sendiri sudah berisi ketujuh rasio sejak sebelum tanggal itu, ke-10 checkpoint seed123/seed2024 untuk rasio 10/30/40/50/70% terverifikasi ada di `checkpoints/`, CLAUDE.md-nya saja yang tidak diperbarui).

   **Tabel lengkap 3-seed vs baseline (95,43%, std sampel 0,99 pp, dipakai ulang dari `scripts/archive/15_multiseed_validation.py` -- baseline tidak bergantung formula I(c)), Aturan 5 ambang 2 pp.** Kolom Std memakai ddof=1 (simpangan baku sampel) sesuai keputusan 2026-09-30 (butir 13). Nilai ddof=0 lama dalam kurung.

   | Rasio | Mean 3-seed | Std (ddof=1) | Selisih vs baseline | Ambang 2 pp |
   |---|---|---|---|---|
   | 10% | 95,43% | 0,57 pp (0,47) | -0,00 pp | dalam ambang (setara) |
   | 20% | 96,19% | 1,19 pp (0,97) | +0,76 pp | dalam ambang (setara) |
   | 30% | 96,38% | 0,33 pp (0,27) | +0,95 pp | dalam ambang (setara) |
   | 40% | 96,19% | 0,33 pp (0,27) | +0,76 pp | dalam ambang (setara) |
   | 50% | 92,76% | 1,75 pp (1,43) | -2,67 pp | **MELEBIHI (turun)** |
   | 60% | 89,33% | 0,66 pp (0,54) | -6,10 pp | **MELEBIHI (turun)** |
   | 70% | 88,76% | 0,33 pp (0,27) | -6,67 pp | **MELEBIHI (turun)** |

   **Klaim "rasio 20% melampaui baseline" DICABUT** (per-seed 20%: 97,14% / 94,86% / 96,57% -- angka 97,14% seed 42 saja TIDAK representatif sendirian, sudah dicabut sejak versi entri sebelumnya, tetap berlaku).

   **Rasio 60% menunjukkan penurunan ~6,1 pp yang konsisten di ketiga seed** (per-seed: 89,71% / 88,57% / 89,71%), bukan artefak seed tunggal -- sudah didokumentasikan sejak versi entri sebelumnya, tetap berlaku.

   **Temuan (tersurfaces 2026-09-24 karena koreksi cakupan di atas): rasio 50% JUGA melebihi ambang 2 pp (-2,67 pp), bukan cuma 60% dan 70%.** Per-seed 50%: 90,86% / 93,14% / 94,29% (std tertinggi dari ketujuh rasio, 1,43 pp -- lihat Bagian 8 butir 10 soal kenapa std ini tidak diwariskan dari kriteria tunggal manapun).

   **KEPUTUSAN (2026-09-28, penulis tesis):** letak "jurang performa" (performance cliff) yang mendasari H2 resmi dinarasikan **mulai dari rasio 50%** (bukan lagi "antara 50% dan 60%"). Akurasi setara baseline (dalam ambang Aturan 5) sampai 40%, lalu turun konsisten dan melebihi ambang mulai 50% -- ini yang dipakai di draft paper (Section 5.1/6 Discussion) dan menjadi rujukan resmi untuk penulisan tesis selanjutnya.

   **Catatan metodologis penting: nilai seed-42 "resmi" di `multicriteria_per_rasio.json` (dipakai di README.md, tabel-tabel lain) BERBEDA dari nilai seed-42 di validasi multi-seed ini untuk rasio 10/30/40/50/70%**, karena kelima rasio itu di-retrain FRESH dengan seed di-reset eksplisit untuk validasi multi-seed (`catatan` per-seed di JSON: "DILATIH ULANG FRESH, BUKAN dipakai ulang"), sedangkan nilai "resmi" berasal dari tarikan sekuensial `44_multicriteria_per_rasio.py` (RNG bergantung rasio sebelumnya -- keterbatasan metodologis Bagian 9). Selisihnya bervariasi per rasio: 10% identik (94,86% vs 94,86%), 70% hampir identik (88,00% vs 88,57%), tapi 30% berbeda 0,57 pp, 40% berbeda 1,71 pp, dan **50% berbeda 3,43 pp** (94,29% resmi vs 90,86% retrain fresh) -- ilustrasi konkret seberapa besar dampak keterbatasan RNG-sekuensial yang sudah lama didokumentasikan di Bagian 9, baru sekarang terkuantifikasi angkanya.

   **Item lama di bagian "masih terbuka", status diperbarui:**
   - ~~Seluruh pekerjaan eksplorasi 10-26 Agustus 2026 ... belum pernah di-commit ke git~~ **SELESAI (2026-09-10).** Di-commit ke `main` (`6a6aad8`, `14b5d01`, `0b0a1a1`) dan dipublikasikan ke `publish` (`ddd9bd2`).
   - ~~README.md ... belum menyebut skrip 43/44 sama sekali~~ **SELESAI (2026-09-10).** Bagian "Hasil Utama" dan "Urutan Menjalankan" README.md diperbarui untuk mencakup formula aktif dan rantai skrip 42-44.
   - ~~`outputs/archive/bn_gamma/channel_selection_comparison.json` (Bagian 8 butir 3) dan uji sensitivitas bobot terkait masih hanya membandingkan bobot konstan lama vs lebih lama~~ **SELESAI (2026-09-24).** Dihitung ulang untuk formula aktif lewat `scripts/54_perbandingan_seleksi_channel.py`. Hasil: `outputs/channel_selection_comparison_per_rasio.json`. Data mentah saja, tanpa interpretasi -- keputusan penafsiran diserahkan ke pembimbing/penulis tesis:

     **A. Sensitivitas bobot** (bobot ablation per-rasio vs bobot rata 1/3-1/3-1/3, korelasi Spearman I(c) dan persentase channel yang beda status pangkas/pertahankan):
     | Rasio | w_L1/w_GM/w_Ent | Channel beda | Persentase | Spearman rho |
     |---|---|---|---|---|
     | 10% | 0,333/0,333/0,333 | 0 | 0,00% | 1,0000 |
     | 20% | 0,280/0,280/0,441 | 240 | 3,38% | 0,9792 |
     | 30% | 0,455/0,333/0,212 | 536 | 7,55% | 0,9495 |
     | 40% | 0,544/0,333/0,122 | 1506 | 21,20% | 0,8424 |
     | 50% | 0,466/0,466/0,069 | 2106 | 29,65% | 0,7849 |
     | 60% | 0,170/0,562/0,268 | 848 | 11,94% | 0,9018 |
     | 70% | 0,086/0,383/0,531 | 724 | 10,19% | 0,9144 |

     **B. Multi-kriteria (bobot per-rasio) vs kriteria tunggal** (persentase channel berbeda dan Spearman rho, per rasio -- berbeda dari skrip 08 lama karena bobot bukan konstan lagi sehingga korelasi ikut berubah per rasio, bukan satu nilai untuk semua rasio):
     | Rasio | vs L1 | vs GM-Ekspansi | vs Entropi |
     |---|---|---|---|
     | 10% | 12,02% (854), rho=0,528 | 15,15% (1076), rho=0,403 | 7,57% (538), rho=0,747 |
     | 20% | 24,32% (1728), rho=0,437 | 29,62% (2104), rho=0,297 | 9,23% (656), rho=0,861 |
     | 30% | 26,94% (1914), rho=0,715 | 35,05% (2490), rho=0,422 | 21,42% (1522), rho=0,546 |
     | 40% | 22,52% (1600), rho=0,825 | 39,56% (2810), rho=0,414 | 34,52% (2452), rho=0,351 |
     | 50% | 26,80% (1904), rho=0,691 | 29,42% (2090), rho=0,632 | 44,96% (3194), rho=0,223 |
     | 60% | 43,86% (3116), rho=0,288 | 33,36% (2370), rho=0,724 | 23,09% (1640), rho=0,576 |
     | 70% | 38,85% (2760), rho=0,194 | 41,69% (2962), rho=0,372 | 7,49% (532), rho=0,893 |

10. **SELESAI (2026-09-14, dicatat 2026-09-12).** Validasi multi-seed untuk KETIGA kriteria tunggal (L1, GM-Ekspansi, Entropi) di SELURUH 7 rasio, seed 123 dan 2024 (42 run: 21 pasang kriteria x rasio x 2 seed baru; seed 42 dipakai ulang dari checkpoint yang sudah ada). Cakupan diperluas dari rencana awal ("kriteria terbaik per rasio" saja) karena ditemukan seri antar kriteria pada seed 42 di 3 rasio (20%: GM=Ent; 40%: L1=GM; 70%: GM=Ent), sehingga "terbaik per rasio" tidak selalu tunggal. Skrip: `48_multiseed_single_criteria.py` (31,25 jam komputasi). Hasil: `outputs/multiseed_single_criteria_results.json`.

    **H1 diuji ulang dengan std GABUNGAN kedua sisi** (`sqrt(std_multi^2 + std_terbaik^2)`, kriteria terbaik per rasio ditentukan dari rata-rata 3 seed, bukan seed 42 tunggal seperti pengujian awal) -- ini **mengoreksi** pengujian H1 sepihak sebelumnya:
    - **Di dalam rentang wajar:** 10%, 20%, 50% (revisi dari verdict awal yang sempat menyatakan 50% "di luar rentang, multi lebih rendah" -- itu memakai std kriteria tunggal yang belum ada saat itu).
    - **Di luar rentang, multi LEBIH TINGGI:** 40% (rasio 2,47x), 70% (2,86x), dan 30% (batas tipis -- L1 dan GM seri pada rata-rata 3 seed di rasio ini, verdict berbeda tergantung kriteria seri mana yang dipakai sebagai pembanding).
    - **Di luar rentang, multi LEBIH RENDAH:** 60% (rasio 3,01x) -- **satu-satunya titik lemah H1 yang solid**, tidak berubah oleh koreksi pengujian.

    **PENJELASAN (investigasi 2026-09-28, atas permintaan penulis tesis sebelum submit paper):** akar masalahnya adalah celah generalisasi validasi-ke-test kriteria Entropi yang jauh lebih besar di rasio 60% dibanding rasio lain. Gap (akurasi test 3-seed dikurangi rerata akurasi validasi seed 123/2024) per rasio untuk Entropi: 10%=+0,51pp, 20%=+3,09pp, 30%=+0,32pp, 40%=+0,05pp, 50%=+3,22pp, **60%=+6,65pp (jauh terbesar)**, 70%=+1,81pp. Di rasio 60% spesifik, GM-Ekspansi menang di validasi seed 42 (87,93%, dasar bobot w_GM=0,562 per Aturan 1) tapi TERENDAH di antara ketiga kriteria pada akurasi test 3-seed (86,67%); Entropi sebaliknya kalah di validasi (86,21%, dasar bobot w_Ent=0,268) tapi TERTINGGI di test (92,57%). Karena bobot memang wajib diturunkan dari validasi (bukan test, demi menghindari kebocoran data), pembalikan peringkat validasi-vs-test yang tepat terjadi di rasio 60% ini membuat kombinasi bobot condong ke kriteria yang justru kurang general (GM) dan meremehkan kriteria yang justru paling general (Entropi) -- **bukan cacat pada metode kombinasi WSM itu sendiri**, melainkan fenomena val/test-shift spesifik-kriteria dan spesifik-rasio yang kebetulan terjadi persis di 60%. Sumber data: `outputs/multiseed_single_criteria_results.json` (field `val_accuracy` per seed 123/2024), `outputs/ablation_val_results.json`, `outputs/ablation_gm_expansion.json`.

    **Anomali non-monoton per kriteria tunggal** (dicurigai dari `kurva_kompresi_akurasi_per_rasio.png`, sudah diaudit tidak ada bug pemangkasan di sesi sebelumnya -- checkpoint hash unik, jumlah channel per block turun monoton, kelima tensor konsisten di setiap block untuk ketiga rasio yang diuji):
    - L1 bentuk-V di 10-20-30% (95,43 -> 93,90 -> 95,81): bertahan setelah rata-rata 3 seed, amplitudo mengecil dari seed 42 tunggal, dip di 20% ~1,4-1,6x gabungan std -- nyata meski tidak ekstrem.
    - L1 "flat" di 30-40-50% pada seed 42 (semuanya 95,43%): terbukti kebetulan seed tunggal -- rata-rata 3 seed menurun mulus (95,81 -> 94,86 -> 94,29), sesuai ekspektasi monoton wajar.
    - Entropi lonjakan di 60% (89,71 -> 92,57): **terkonfirmasi kuat**, rata-rata 3 seed identik dengan seed 42, ~2,75x gabungan std -- reproducible, bukan keberuntungan seed tunggal.
    - Simpangan baku Multi-Kriteria tertinggi di rasio 50% (1,43 pp, Bagian 8 butir 9) **tidak diwariskan** dari L1 atau GM manapun -- std tertinggi masing-masing kriteria tunggal ada di rasio BERBEDA (L1 tertinggi di 30%=0,97pp; GM tertinggi di 20%=1,40pp; Entropi tertinggi di 70%=1,23pp) -- kemungkinan muncul dari kombinasi bobot w_L1≈w_GM≈0,47 (hampir seimbang) khusus di rasio 50% itu, bukan warisan ketidakstabilan satu kriteria.

11. **[BUG - PERBAIKI SEBELUM SIDANG HASIL]. SELESAI (2026-09-24).** Aplikasi Android dan server Flask demo sempat masih mengirim/memuat model dari formula LAMA (valweights / checkpoint default lama), bukan formula aktif (GM-Ekspansi + bobot per rasio). Ditemukan saat reorganisasi `outputs/` pada 2026-09-12, diperbaiki 2026-09-24 setelah audit kebersihan skrip (Bagian 8 butir 9 sub-item dan butir 12 diselesaikan lebih dulu, lalu `test_system.py` 75/75 PASS dan `py_compile` bersih di seluruh `src/`+`scripts/` sebagai gerbang sebelum bug ini disentuh, sesuai urutan kerja yang diminta).

    **Perbaikan:**
    - `scripts/06_deploy_flask.py`: `MODEL_CHOICES` kini memuat `multicriteria_per_rasio_{10-70}pct_30ep.pth` (8 model: baseline + ketujuh rasio -- sebelumnya cuma 6 disebut di docstring padahal 8 di-load, sekalian diperbaiki). Panel Efisiensi Model membaca `outputs/multicriteria_per_rasio.json` untuk rasio 10-70% (fungsi baru `load_per_rasio_table()`), baseline tetap dari `tabel_hasil_lengkap.json` (formula-independent, tidak perlu diganti). Label "FLOPs" di panel diganti "MACs (thop)" mengikuti temuan butir 12. Diverifikasi lewat permintaan HTTP nyata ke `/predict` (baseline, rasio 20%, rasio 70%) -- bukan cuma baca kode.
    - `scripts/55_export_verify_pte_per_rasio.py` (skrip BARU, pola identik `scripts/20_test_executorch_runtime.py` yang TIDAK diubah): ekspor + verifikasi `.pte` untuk `multicriteria_per_rasio_{20,60}pct_30ep.pth`. Hasil: 20/20 prediksi PyTorch vs ExecuTorch identik, selisih logit maksimum ~1e-05 (kedua rasio) -- `outputs/executorch_runtime_test_per_rasio.json`.
    - `scripts/21_export_android_assets.py`: `PTE_FILENAMES`/`REFERENCE_CHECKPOINT` diarahkan ke checkpoint formula aktif dan `.pte` hasil skrip 55. `android_assets/` diregenerasi; dua `.pte` formula lama yang jadi basi dihapus (gitignored, tidak pernah ter-track git).
    - `scripts/24_uji_banding_android.py`, `25_siapkan_demo_proporsional.py`, `26_banding_demo_sidang.py`, `27_diagnosa_resize.py` (rantai persiapan demo sidang Android, ditemukan ikut memakai checkpoint formula lama saat audit ini, di luar dua file yang awalnya dilaporkan): `CHECKPOINT_NAME` diarahkan ke `multicriteria_per_rasio_20pct_30ep.pth`. `demo_sidang/` diregenerasi ulang (akurasi acuan berubah dari 96,00% jadi 97,14% karena checkpoint beda, komposisi 8 citra ikut berubah -- satu berkas basi dari seleksi lama dihapus); integritas salinan diverifikasi ulang lewat skrip 26 (8/8 status prediksi cocok).
    - `scripts/18_prepare_demo_images.py` (`DEFAULT_CHECKPOINT`, menghasilkan `outputs/citra_demo.json`): **ditemukan terlewat** dari sapuan pertama (2026-09-24, saat audit ulang lebih teliti) karena outputnya murni referensi manual (tidak dibaca skrip lain, jadi tidak muncul di jejak pemanggilan seperti Flask/Android). Diperbaiki dan diregenerasi -- akurasi acuan berubah dari 96,00% jadi 97,14% (checkpoint formula aktif).
    - **Project Android Studio (`D:\Tesis_Android\DeteksiDaunPoaceae`, di luar repositori Python ini) SUDAH diperbaiki (2026-09-24)**, bukan lagi di luar jangkauan: `Klasifikasi.kt` (alur produksi) dan `PreprocessTest.kt` (harness verifikasi) diarahkan ke `multicriteria_per_rasio_20pct_30ep.pte`; `app/src/main/assets/` diisi ulang dengan aset formula aktif (kedua `.pte`, `reference_*`, `labels.txt`, dst.), `.pte` lama dihapus. `gradlew compileDebugKotlin` -- BUILD SUCCESSFUL. `HASIL_VERIFIKASI.md` di project itu TIDAK diubah (tetap sah sebagai catatan historis run 2026-08-04 dengan checkpoint lama), tapi PERLU dijalankan ulang manual (lewat emulator/device) untuk angka verifikasi yang mencerminkan checkpoint aktif -- prediksi end-to-end di device sungguhan TIDAK bisa diverifikasi dari sesi ini.

    Rincian lengkap: `outputs/README_OUTPUTS.md` bagian "Perhatian -- SUDAH DISELARASKAN".

12. **[TEMUAN -- WAJIB DIPERHATIKAN SAAT MENULIS PAPER/TESIS, bukan bug kode].** Seluruh angka "flops" di proyek ini, sejak awal, sebenarnya adalah MACs (multiply-accumulate), bukan FLOPs. Ditemukan saat menyusun `scripts/51_hitung_flops.py` (2026-09-24 -- lihat juga item ini di riwayat kerja sebelumnya).

    **Akar masalah:** `measure_flops()` di `src/model.py` memanggil `thop.profile()` dan menyimpan nilai kembaliannya langsung sebagai `flops` (`src/model.py:99-101,315-316`). Nilai kembalian `thop.profile()` adalah MACs, BUKAN FLOPs -- diverifikasi lewat pembacaan source code thop (`calculate_conv2d_flops()` tidak mengalikan 2) dan lewat perhitungan MAC manual via forward hook (`Cout*Hout*Wout*(Cin/groups)*Kh*Kw` per Conv2d) yang cocok dengan angka thop hingga selisih 0,26% (angka thop sendiri memasukkan BatchNorm2d ke total, manual hook murni conv+linear). FLOPs sebenarnya = 2 x MACs (satu perkalian + satu penjumlahan per MAC), konvensi umum di literatur (termasuk Sandler et al. 2018 yang dirujuk di Bagian 10).

    **`measure_flops()` di `src/model.py` SENGAJA TIDAK diubah** -- konsisten dengan konvensi proyek ini untuk tidak mengubah kode inti yang sudah dipakai banyak skrip lama (`03,04,05,06,07,11,12,17` dan lain-lain, semuanya memanggil `evaluate_model()` yang memanggil `measure_flops()`). Akibatnya, **setiap angka "flops" pada SETIAP file berikut adalah MACs, bukan FLOPs**: `outputs/tabel_hasil_lengkap.json`, `outputs/ablation_val_results.json`, `outputs/multicriteria_per_rasio.json`, `outputs/ablation_gm_expansion.json`, `outputs/ablation_l1_expansion.json` -- berlaku surut untuk seluruh riwayat eksperimen proyek ini, bukan cuma file yang disebut di sini.

    **DIBERSIHKAN (2026-09-24)** lewat `scripts/56_tambah_flops_sebenarnya.py`: kelima file JSON di atas kini masing-masing punya field baru `flops_true_2x_macs` (= 2 x field `flops` asli) di setiap entri yang sebelumnya punya `flops`, ditambahkan secara ADITIF -- field `flops` asli TIDAK diubah/dihapus (supaya kode yang sudah membaca field itu, mis. `load_efficiency_metrics()` di `06_deploy_flask.py`, tidak terdampak), plus catatan `_catatan_macs_vs_flops` di level atas tiap file. Jadi sekarang kalau mau kutip FLOPs sebenarnya, tinggal ambil `flops_true_2x_macs` dari file manapun di atas -- tidak perlu hitung manual x2 lagi atau cuma mengandalkan `tabel_flops_per_rasio.csv`.

    **Angka FLOPs sebenarnya (2 x MACs) sudah dihitung untuk baseline dan ketujuh rasio formula aktif**, lewat `scripts/51_hitung_flops.py`, hasil di `outputs/tabel_flops_per_rasio.csv`:

    | Rasio | MACs (M) | FLOPs sebenarnya (M) | Hemat MACs/FLOPs (%, sama) | Hemat params (%) |
    |---|---|---|---|---|
    | 0% (baseline) | 326,22 | 652,44 | 0,00 | 0,00 |
    | 10% | 298,77 | 597,53 | 8,42 | 8,05 |
    | 20% | 270,84 | 541,67 | 16,98 | 16,13 |
    | 30% | 242,94 | 485,88 | 25,53 | 24,21 |
    | 40% | 215,01 | 430,02 | 34,09 | 32,29 |
    | 50% | 186,46 | 372,92 | 42,84 | 40,42 |
    | 60% | 159,01 | 318,02 | 51,26 | 48,46 |
    | 70% | 131,08 | 262,16 | 59,82 | 56,54 |

    Karena FLOPs = 2 x MACs adalah faktor pengali KONSTAN, seluruh persentase penghematan (kolom "hemat") TIDAK berubah oleh koreksi ini -- hanya angka ABSOLUT (MFLOPs/MMACs) yang berbeda 2x lipat. **Penting untuk penulisan paper/tesis:** kutip angka absolut beban komputasi dari `outputs/tabel_flops_per_rasio.csv` (kolom `flops_M` untuk FLOPs sebenarnya, atau `macs_M` jika memilih melaporkan sebagai MACs -- keduanya sekarang berlabel benar), JANGAN dari kolom `flops` pada file JSON lama di atas tanpa mengoreksinya lebih dulu (kalikan 2 jika ingin FLOPs, atau ganti label jadi MACs jika ingin memakai angka aslinya apa adanya). Data disajikan apa adanya di sini tanpa rekomendasi mana yang dipilih -- itu keputusan penulisan, bukan keputusan teknis.

    **Pembaruan 2026-09-30 (paper ICGHIT):** paper memakai MACs konvolusi + linear SAJA (baseline 299,51 M, 40% = 196,61 M, 70% = 118,98 M), bukan angka thop di tabel atas yang ikut menghitung BN (326,22 M, selisih 26,71 M). Alasannya BN dilebur ke konvolusi saat inferensi. Angka thop hanya disebut di catatan kaki paper. Tesis wajib memakai definisi yang sama dengan paper.

13. **KEPUTUSAN (2026-09-30, penulis tesis): simpangan baku antar-seed memakai ddof=1 (simpangan baku SAMPEL), bukan ddof=0.** Berlaku untuk paper DAN tesis. Semua std n=3 lama (ddof=0) dikali sqrt(3/2) = 1,2247 untuk mendapat nilai baru. Konsekuensinya, semua RASIO berbasis std di butir 10 (2,47x, 2,86x, 3,01x, 2,75x, 1,4-1,6x) yang dihitung dengan ddof=0 menjadi dibagi 1,2247 (mis. 3,01x menjadi 2,46x, 2,75x menjadi 2,25x) -- belum dihitung ulang satu per satu, verifikasi dulu sebelum dikutip.
    - `scripts/64_generate_paper_figures_tables.py` kini memakai konstanta `DDOF_STD = 1`. Gambar 1 (band std), fig2, fig3, dan `outputs/figures_paper/tabel_latex.tex` sudah diregenerasi.
    - Nilai baru: baseline 0,99 pp. Std terbesar tetap Multi-kriteria 50% = 1,75 pp. Std tertinggi per kriteria tunggal: L1 30% = 1,19, GM 20% = 1,71, Entropi 70% = 1,51.
    - File JSON multi-seed (`std_accuracy` di `multiseed_*.json`) TIDAK diubah dan masih ddof=0. Hitung ulang dari `per_seed` bila butuh angka sampel.

14. **SELESAI (2026-09-30).** Waktu inferensi CPU diukur ulang untuk kedelapan checkpoint formula aktif dalam SATU sesi lewat `scripts/65_ukur_ulang_inferensi.py`. Protokolnya 3 putaran berselang-seling (urutan dibalik tiap putaran), 30 warm-up + 300 run per putaran, 1 thread, batch 1, 224x224, AMD Ryzen 3 5300U, PyTorch 2.13.0+cpu. Hasil: `outputs/inferensi_ulang_satu_sesi.json`. Lompatan lama 31,20 -> 21,42 ms (20% -> 30%) terbukti artefak pengukuran lintas sesi. Angka ini MENGGANTIKAN `inference_ms` di `multicriteria_per_rasio.json` untuk paper dan tesis.

    | Rasio | Median (ms) | IQR (ms) | Turun vs baseline |
    |---|---|---|---|
    | 0% | 31,03 | 4,72 | -- |
    | 10% | 29,05 | 4,81 | 6,4% |
    | 20% | 26,04 | 2,48 | 16,1% |
    | 30% | 23,58 | 1,83 | 24,0% |
    | 40% | 21,21 | 2,02 | 31,6% |
    | 50% | 18,46 | 1,81 | 40,5% |
    | 60% | 16,69 | 1,60 | 46,2% |
    | 70% | 14,62 | 1,35 | 52,9% |

15. **Paper ICGHIT 2027 -- status 2026-09-30.** Naskah: `outputs/figures_paper/icghit2027_pruning.tex` (bukan file di folder Temp zip Overleaf). Deadline submission 6 November 2026.
    - **Judul paper (sejak 2026-10-04):** "Multi-Criteria Channel Scoring with Per-Ratio Weights for Structured Pruning of MobileNetV2 in Poaceae Leaf Disease Classification". Judul lama: "Reliable Multi-Criteria Channel Scoring for Structured Pruning of MobileNetV2 in Poaceae Leaf Disease Classification". Judul paper BERBEDA dari judul tesis di Bagian 1, yang tidak diubah.
    - SELESAI: sumber dataset + sitasi (DOI dicek ke DataCite, ketiganya CC BY 4.0. DataCite hanya mencantumkan S. Daphal untuk dataset tebu, bukan "Daphal dan Koli"), StepLR/batch/augmentasi, model CPU + versi PyTorch, ukur ulang waktu inferensi (butir 14), ddof=1 (butir 13), verifikasi klaim WHC (arXiv 2302.08185) dan CHWP (PMC10917793), gambar peta fitur bahasa Inggris (`scripts/50_visualisasi_peta_fitur.py --paper`, citra dari split VALIDASI, bukan test).
    - BELUM: kompilasi dan cek batas 6 halaman (laptop belum punya LaTeX, dicek penulis lewat Overleaf).
    - **2026-10-08: versi 5 seed sempat 7 halaman.** Dipangkas atas permintaan penulis (cadangan `icghit2027_pruning_sebelum_pangkas_7hal.tex`, sekitar 92 kata, tanpa mengubah angka): kalimat baseline lama 95,43 di IV-B, kalimat "Fig. 3 shows one of these images" dan "same pattern on all four images" di V-D (rujukan Fig. 3 dipindah ke akhir kalimat sebelumnya supaya gambar tetap dirujuk, karena itu satu-satunya rujukannya), kalimat biaya DualPrune di Related Work, klausa "so the scoring adapts..." di abstrak, klausa urutan model dibalik di IV-B, kalimat "gains below two test images" dan rujukan Fig. 2 kedua di V-B. Perlu dicek ulang di Overleaf apakah sudah 6 halaman.
    - SELESAI sejak 2026-10-04/05: email pembimbing (amil@unhas.ac.id) dan Acknowledgment terisi, preamble disamakan dengan template IEEE 6/27/2024 yang identik dengan template resmi ICGHIT (opsi a4paper, makro \TODO dan pgfplots dihapus), hasil Tabel II/IV dan Fig. accuracy memakai 5 seed (2026-10-08, butir 16).
    - Tesis: per 2026-09-30 belum ada dokumen Word bab hasil. Dokumen di `../BERKAS PROPOSAL/` dan `../Draft Tesis/` hanya proposal tanpa angka waktu inferensi atau std, jadi tidak diubah. Saat menulis bab hasil, pakai angka butir 13 dan 14.
    - Remote aktif untuk publikasi: `publish` (lihat Bagian 11). Jangan push tanpa diminta.

16. **KEPUTUSAN (2026-10-05, penulis tesis): seluruh hasil test Tabel II dinaikkan dari 3 seed menjadi 5 seed.** Seed tambahan adalah **7 dan 99**, DITETAPKAN 2026-10-05 SEBELUM training apa pun dimulai (tidak dipilih setelah melihat hasil). Seed lengkap: 42, 123, 2024, 7, 99. Tujuannya menjawab "apakah hasil stabil atau kebetulan dari satu kali training" (variasi seed hanya mengubah fine-tuning, pembagian data dan 175 citra uji tetap sama). Metode TIDAK berubah: tujuh set bobot per rasio dari ablasi validasi seed 42 (Bagian 2) dipakai ulang apa adanya, TIDAK dihitung ulang.
    - Cakupan (urutan, tidak bersamaan): A. formula aktif 7 rasio x seed 7/99 (14 run) + seed 42 di rasio 20% dan 60% dilatih ulang dengan seed di-reset (2 run, karena nilai lamanya dari run berurutan skrip 44), B. kontrol rasio 0% x seed 7/99 (2 run), C. bobot seragam 20-70% x seed 7/99 (12 run), D. kriteria tunggal L1/GM-Ekspansi/Entropi 7 rasio x seed 7/99 (42 run). Total 70-72 run, perkiraan 52-54 jam CPU.
    - Checkpoint dan JSON lama TIDAK ditimpa. Angka di naskah dan PPT TIDAK diubah sampai hasil 5 seed dilaporkan dan disetujui penulis.
    - Pekerjaan skrip 57-68 di-commit lebih dulu (`5a55a63`, 2026-10-05, belum di-push).
    - **Verifikasi bobot (Langkah 1, disetujui penulis 2026-10-05):** ketujuh set bobot di `outputs/multicriteria_per_rasio.json` (`bobot_per_rasio`) identik dengan bobot di hasil seed 42, `multiseed_per_rasio_results.json` (20%/60%), log skrip 46, Tabel I naskah, dan tabel Bagian 2. Label "w2(BN)" di `src/pruning.py:309` hanya nama lama, isinya skor GM-Ekspansi. Label itu diperbaiki SETELAH semua training tahap A-E selesai, bukan selama training.
    - **KEPUTUSAN tahap E (2026-10-05, penulis tesis): seed 42 ketiga kriteria tunggal dilatih ulang** (L1, GM-Ekspansi, Entropi x 7 rasio = 21 run, semua atau tidak sama sekali), dengan `set_seed(42)` di awal SETIAP run, protokol identik skrip 48. Alasan: konsistensi protokol dan reproduksibilitas seed 42. Seed 42 lama berasal dari run berurutan (skrip 03 untuk L1, 11 untuk Entropi, 43 untuk GM, `set_seed()` sekali di awal skrip), sedangkan formula aktif, bobot seragam, dan kontrol memakai seed 42 yang di-reset per run. Checkpoint dan JSON baru, TIDAK menimpa `ablation_l1_*`, `ablation_gmexp_*`, `ablation_entropy_*_traincal` maupun `tabel_hasil_lengkap.json`. Bobot per rasio dan validasi ablasi seed 42 lama (dasar bobot, Tabel I) TETAP, tidak dihitung ulang dari run latih ulang. Urutan: A dan B, lalu C, D, E. Total 91-93 run, sekitar 68-70 jam CPU.
    - **KEPUTUSAN Val-selected untuk agregasi 5 seed (2026-10-05, penulis tesis):**
      1. Dasar PEMILIHAN kriteria per rasio TETAP akurasi validasi seed 42 lama (`outputs/ablation_val_results.json` untuk L1 dan Entropi, `outputs/ablation_gm_expansion.json` untuk GM, dari run berurutan skrip 03/11/43 yang dievaluasi skrip 07), seperti skrip 66. TIDAK diganti dengan validasi tahap E. Alasan: validasi itu adalah dasar bobot per rasio dan Tabel I. Pembanding Val-selected harus memilih dari informasi yang sama dengan yang dipakai metode usulan, dan bobot memang tidak dihitung ulang.
      2. Nilai TEST seed 42 untuk Val-selected dan ketiga kolom kriteria tunggal DIGANTI dengan hasil tahap E (seed 42 di-reset). Lima nilai test yang dipakai: 42 (baru, tahap E), 123, 2024, 7, 99. Alasan: konsistensi protokol, semua nilai test berasal dari run dengan seed di-reset di awal run.
      Implikasi yang sama untuk formula aktif: nilai test seed 42 di 20% dan 60% memakai hasil latih ulang tahap A (seed di-reset), bukan run berurutan skrip 44.
    - **Skrip:** `scripts/69_multiseed_lima_seed.py` (tahap A-E berurutan dalam satu proses, hasil `outputs/multiseed_lima_seed_results.json`, log `logs/69_multiseed_lima_seed.log`). Uji pra-run 2026-10-05: 1 epoch jalur formula aktif, kontrol, entropi, dan seragam lolos. Run formula aktif 70% seed 7 yang dijalankan dua kali identik bit per bit (314 tensor, riwayat, akurasi val/test). Skrip menahan Modern Standby selama berjalan (SetThreadExecutionState, karena uji menunjukkan standby menghentikan training) dan menulis checkpoint/JSON secara atomik (file .tmp lalu ganti nama).
    - **Agregasi 5 seed:** `scripts/70_agregat_lima_seed.py` -> `outputs/agregat_lima_seed.json`. Hanya membaca JSON, dan menolak menulis kalau ada run yang belum ada atau tahap E belum 21/21. Isinya: akurasi test per seed, mean, std ddof=1, min/maks, CI95 mean (distribusi t), jumlah benar per seed, peringkat per rasio (L1/GM/Entropi/seragam/formula aktif, seperti Tabel II), metrik kurva (mean 10-70%, worst drop terhadap kontrol 0% 5 seed, slope, R2, rata-rata std), selisih BERPASANGAN per seed formula aktif terhadap tiap pembanding (atas persetujuan penulis 2026-10-07), selisih tidak berpasangan terhadap kontrol, dan sumber setiap nilai. Pasangan per seed sah karena pada rasio yang sama ukuran layer hasil pruning identik untuk semua metode, sehingga `apply_pruning` (yang membuat layer baru dengan inisialisasi acak) memakai RNG dalam jumlah sama dan seed yang sama memberi urutan data dan augmentasi yang sama. Kontrol 0% tidak berpasangan karena tidak melewati `apply_pruning`. Uji t berpasangan disertakan sebagai informasi saja: n=5, tanpa koreksi perbandingan berganda, dan Wilcoxon tidak dipakai karena p minimum pada n=5 adalah 0,0625. Uji pra-run dengan data tiruan cocok dengan Tabel II (3 seed lama) dan pemilihan Val-selected skrip 66.
    - **HASIL 5 SEED (selesai 2026-10-08 11.14, 93/93 run, 66,9 jam, tanpa error; agregat `outputs/agregat_lima_seed.json`).** Laptop sempat tidur sekali karena baterai kritis (2026-10-06 22.28-22.56, proses bertahan, hasil tidak terpengaruh). Label "w2(BN)" di `src/pruning.py` diperbaiki setelah training selesai (test_system 75/75). Test mean ± std ddof=1:

      | Rasio | L1 | GM | Entropi | Seragam | Per-rasio (usulan) | Val-selected |
      |---|---|---|---|---|---|---|
      | 0% kontrol | 95,77 ± 0,65 | | | | | |
      | 10% | 95,09 ± 0,96 | 95,09 ± 0,65 | 94,74 ± 0,75 | 95,09 ± 0,65 | 95,09 ± 0,65 | 94,97 ± 0,50 |
      | 20% | 94,29 ± 0,57 | 94,40 ± 0,94 | 95,66 ± 1,32 | 94,74 ± 1,24 | 96,34 ± 0,96 | 95,66 ± 1,32 |
      | 30% | 95,31 ± 1,24 | 94,86 ± 1,46 | 93,60 ± 0,75 | 94,97 ± 1,53 | 95,77 ± 1,49 | 95,31 ± 1,24 |
      | 40% | 94,63 ± 0,87 | 93,37 ± 0,87 | 90,29 ± 1,94 | 95,54 ± 0,75 | 95,54 ± 1,10 | 94,63 ± 0,87 |
      | 50% | 93,60 ± 0,75 | 91,43 ± 0,90 | 90,86 ± 1,62 | 93,60 ± 1,24 | 92,91 ± 1,32 | 92,51 ± 0,71 |
      | 60% | 87,20 ± 0,51 | 86,51 ± 0,31 | 91,89 ± 1,10 | 88,69 ± 1,30 | 89,14 ± 0,57 | 86,51 ± 0,31 |
      | 70% | 80,46 ± 3,17 | 83,66 ± 2,04 | 85,26 ± 1,24 | 85,83 ± 1,48 | 88,23 ± 0,77 | 85,26 ± 1,24 |
      | Slope | −0,2135 | −0,1910 | −0,1384 | −0,1473 | −0,1351 | −0,1794 |
      | R² | 0,67 | 0,84 | 0,74 | 0,70 | 0,77 | 0,78 |
      | Mean 10-70% | 91,51 | 91,33 | 91,76 | 92,64 | 93,29 | 92,12 |
      | Worst drop vs kontrol | 15,31 | 12,11 | 10,51 | 9,94 | 7,54 | 10,51 |

      **Naskah SUDAH diperbarui ke 5 seed (2026-10-08, atas perintah penulis "lakukan semua yang belum dikerjakan"; cadangan `icghit2027_pruning_sebelum_lima_seed.tex`):** Tabel II (semua sel dan ringkasan), abstrak, kontribusi 2 dan 3, protokol (lima seed, seed di-reset tiap run), keempat paragraf V-B, caption Tabel II dan Fig. accuracy, Limitations, Conclusion, Tabel IV, dan V-E. Fig. accuracy dibuat ulang dengan `scripts/64_generate_paper_figures_tables.py --lima-seed` (hanya fig1, cadangan `fig1_accuracy_vs_ratio_sebelum_lima_seed.*`). Tabel IV dari `scripts/71_confusion_lima_seed.py` -> `outputs/confusion_lima_seed.json` (checkpoint sama dengan agregat, akurasi tiap forward pass dicocokkan dengan JSON): kontrol 7,40 error / 0,80 lintas tanaman, Entropi 20% 7,60/1,00, per-rasio 20% 6,40/0,60, L1 30% 8,20/1,60, per-rasio 30% 7,40/0,20. Pasangan tersering di semua konfigurasi tetap Leaf_Blast_Rice -> Brown_Spot_Rice. Waktu inferensi (Tabel III) tetap dari skrip 65.
      Fakta yang berubah dari versi 3 seed (sudah dikoreksi di naskah): per-rasio lebih tinggi dari seragam di 4 dari 6 rasio (bukan 5), seri di 40%, lebih rendah di 50% (0,69 pp, bukan 1,52); std terbesar kini L1 70% (3,17 pp); kontrol 95,77 ± 0,65 (bukan 96,00 ± 0,57); per-rasio 40% 95,54 (bukan 96,19); keunggulan slope per-rasio atas Entropi kini tipis (−0,1351 vs −0,1384). Yang tetap: per-rasio tidak pernah terburuk di rasio mana pun, slope paling landai, mean 10-70% tertinggi, worst drop terkecil, terbaik atau seri terbaik di 10/20/30/40/70%.
    - **ATURAN waktu inferensi (2026-10-05, penulis tesis):** waktu inferensi yang tercetak di log run tahap A-E (dan run training mana pun) TIDAK BOLEH dipakai di paper atau tesis. Angka inferensi tetap dari skrip 65 (`outputs/inferensi_ulang_satu_sesi.json`, satu sesi terkendali, Bagian 8 butir 14), atau diukur ulang dengan protokol yang sama setelah semua training selesai. Skrip 69 tidak menyimpan inference_ms di JSON. Bila JSON agregat memuat kolom inferensi, kolom itu wajib bertanda "diagnostik, bukan angka yang dilaporkan". Latar belakang: laptop masuk Modern Standby dua kali selama uji 1 epoch (14.57-15.32). Catatan fakta: angka 30,40 ms pada uji kontrol sebenarnya sesuai model tanpa pruning (skrip 65: 31,03 ms) dan diukur setelah laptop bangun. Alasan aturan ini adalah pengukuran di dalam run training tidak terkendali, bukan karena angka itu terbukti menyimpang.
    - **PENGATURAN DAYA SEMENTARA (2026-10-05 15.59, atas persetujuan penulis):** untuk menekan panas selama training tahap A-E, boost CPU dimatikan lewat `powercfg` (max processor state skema Balanced dari 100% menjadi 99%, AC dan DC). Hasil: suhu zona termal turun dari sekitar 86 °C ke sekitar 56 °C, performa CPU sekitar 96% dari dasar (sebelumnya 144% dengan boost). Akurasi TIDAK terpengaruh (run deterministik, jumlah thread tetap 4), hanya waktu training yang lebih lama. **WAJIB dikembalikan ke 100% setelah training selesai dan SEBELUM mengukur ulang waktu inferensi** (skrip 65 dulu mengukur dengan boost aktif):
      ```
      powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100
      powercfg /setdcvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100
      powercfg /setactive SCHEME_CURRENT
      ```
      **SUDAH DIKEMBALIKAN ke 100% (AC dan DC) pada 2026-10-05 sekitar 19.05, atas permintaan penulis**, saat training masih berjalan (run 3-4 tahap A). Run 1-2 dan sebagian run 3/4 berjalan tanpa boost, sisanya dengan boost. Akurasi tidak terpengaruh, hanya durasi run. Suhu zona termal naik lagi ke sekitar 84 °C.

17. **CROSS VALIDATION (keputusan penulis dan pembimbing, 2026-10-13). STATUS: rancangan, BELUM ada skrip dan BELUM ada training.** Pembimbing meminta hold-out multi-seed DAN cross validation. Hold-out 5 seed (butir 16) sudah lengkap dan tetap menjadi dasar paper ICGHIT. **Hasil CV TIDAK masuk paper ICGHIT** (selesai sekitar 6 minggu lagi, melewati 6 November), tapi masuk tesis dan versi jurnal. Paper cukup ditambah satu kalimat di Limitations bahwa evaluasi memakai hold-out stratified tunggal dengan 5 seed tanpa cross validation.
    - Desain: stratified 5-fold atas 1.161 citra yang SAMA dengan `dataset_split/` (bukan 4.891 citra di `dataset/`). Tiap fold: 1 fold uji (232-233 citra, 25-26 per kelas), validasi 174 citra stratified dari sisa (19-20 per kelas, sama dengan hold-out supaya bobot sebanding), latih 754-755. Seed 42 saja per fold, di-reset tiap run. Cakupan tanpa bobot seragam: per fold baseline dari ImageNet, kontrol 0%, L1/GM/Entropi x 7 rasio, per-rasio x 7 rasio = 30 run, total 150 run, perkiraan 102 jam (11 sesi x 10 jam, 2 sesi per minggu, sekitar 6 minggu). Urutan: semua metode fold 1 dulu, lalu fold 2, dst.
    - Per fold WAJIB diulang: training baseline dari ImageNet (`baseline_9class.pth` TIDAK boleh dipakai, karena melihat citra yang menjadi data uji fold lain), skor L1/GM-Ekspansi/Entropi dari baseline fold (kalibrasi entropi dari data latih fold), ablasi kriteria tunggal, penurunan bobot per rasio dari validasi fold (`hitung_bobot_per_rasio` skrip 44 dengan akurasi validasi fold, BUKAN membaca `ablation_val_results.json`), pemilihan Val-selected dari validasi fold, kontrol 0%.
    - **TEMUAN 2026-10-13: duplikat isi identik di 1.161 citra.** SHA-256 menunjukkan 25 grup citra identik byte per byte dengan nama berbeda (1.135 isi unik). Tidak ada yang lintas kelas. **6 dari 175 citra uji hold-out punya kembaran identik di latih/val** (Gray_Leaf_Spot_Corn DSC_0576, DSC_1390, image_65; Leaf_Blast_Rice (16), (172); Mosaic_Sugarcane (408)), dan 3 dari 174 citra validasi punya kembaran di latih. Log: `logs/cv_rancangan_duplikat.log`. Dampak ke hasil hold-out dan paper BELUM diputuskan penulis. CV wajib mengelompokkan kembaran identik ke fold yang sama (pembagian per grup SHA-256, per kelas). Kemiripan non-identik (mis. frame berurutan) belum diperiksa.
    - **KEPUTUSAN penulis 2026-10-13 (menggantikan saran pengelompokan):** CV memakai **1.135 citra unik**, duplikat identik DIBUANG (satu citra per grup SHA-256 dipertahankan, 26 dibuang). Alasan: pengelompokan kembaran harus dijaga di dua tingkat (fold, lalu latih-validasi) dan rawan bug, sedangkan membuang duplikat menjamin nol kebocoran. Jumlah per kelas setelah dibuang: Brown_Spot_Rice 128, Common_Rust_Corn 129, Gray_Leaf_Spot_Corn 125, Healthy_Corn 129, Healthy_Rice 127, Healthy_Sugarcane 125, Leaf_Blast_Rice 124, Mosaic_Sugarcane 122, Rust_Sugarcane 126 (konfirmasi ulang dengan skrip saat dataset_cv dibuat). `dataset_cv/` berupa SALINAN PENUH (bukan hardlink). `.gitignore` sudah diperbaiki 2026-10-13: `dataset_cv/` dan `checkpoints/cv/` diabaikan, `outputs/cv/*.json` tetap di-commit. Jadwal: 10 sesi kerja sekitar 10,5 jam (setiap fold tepat 2 sesi) ditambah cadangan 2 sesi, anggaran 32 jam per minggu.
    - **Opsi (b) dampak duplikat pada hold-out (SELESAI 2026-10-13):** `scripts/72_dampak_duplikat_holdout.py` -> `outputs/dampak_duplikat_holdout.json` (evaluasi saja, 175 vs 169 citra uji, 175 checkpoint, akurasi 175 cocok persis dengan agregat). Hasil: **peringkat 5 metode Tabel II TIDAK berubah di rasio mana pun**, H1 tetap (per-rasio tidak pernah terburuk, baik di antara 4 kriteria maupun 5 metode), H2 tetap (slope per-rasio −0,1399 tetap paling landai, Entropi −0,1433). Selisih mean terbesar −0,58 pp (GM 70%), per seed terbesar −0,67 pp (GM 70% seed 42). Kontrol 95,77 -> 95,62. Hampir semua metode turun 0,13-0,58 pp, kecuali L1 60% (+0,14) dan 70% (+0,49). Naskah dan Limitations BELUM diubah, menunggu keputusan penulis.
    - **Skrip CV `scripts/73_cv_lima_fold.py` (ditulis 2026-10-13, BELUM ada training sesi nyata).** Uji kering lolos semua: snapshot hold-out 1.468 berkas (`outputs/cv/snapshot_holdout.json`), `dataset_cv/` 3,8 GB salinan penuh (734 latih / 174 val / 227 uji per fold, tidak ada citra di >1 bagian, nol kembaran SHA-256 lintas bagian, setiap citra jadi uji tepat sekali), pembagian di `outputs/cv/pembagian_fold.json`. Uji alur di folder scratch (sudah dihapus, manifest asli belum ada): baseline 2 epoch, lewati unit selesai, run dimatikan paksa lalu diulang dari awal, sisa .tmp dihapus, checkpoint yatim dipindah ke `_yatim/` lalu diulang (hasil identik), SHA berubah -> berhenti, jalur kriteria tunggal (kalibrasi entropi dari `dataset_cv/fold1/train`) dan per-rasio (bobot dari validasi fold, cocok rumus manual). Hold-out UTUH sebelum dan sesudah semua uji. Log `logs/73_cv_*`. Konfirmasi salinan penuh (bukan hardlink): seluruh 5.675 file `dataset_cv/` punya st_nlink=1 dan file-id berbeda dari sumber di `dataset_split/` (`logs/73_cv_cek_hardlink.log`). Nomor skrip 73 (bukan 72) karena 72 dipakai skrip dampak duplikat.
    - Larangan: CV tidak boleh memanggil `create_split_folders()`, `balance_dataset()`, atau `quick_load()` (default-nya `dataset_split/`), dan tidak boleh menulis ke `dataset_split/`, `checkpoints/*.pth` hold-out, atau JSON hold-out. Folder CV terpisah.

---

## 9. Keterbatasan Metodologis yang Diketahui

Skrip 03, 12, dan skrip ablation lain memanggil `set_seed()` sekali di awal lalu menjalankan loop rasio secara berurutan, sehingga keadaan RNG saat fine-tuning setiap rasio bergantung pada rasio-rasio sebelumnya. Akibatnya angka pada tabel hasil utama merupakan tarikan tunggal yang tidak dapat direplikasi silang-skrip. Skrip 15 mereset seed di setiap run sehingga reproducible. Ketidakpastian akibat hal ini dikuantifikasi melalui validasi multi-seed dengan simpangan baku 0,81 sampai 1,40 poin persentase (ddof=0, setara 0,99 sampai 1,71 dengan ddof=1 yang dipakai sejak 2026-09-30, lihat Bagian 8 butir 13).

---

## 10. Referensi Terverifikasi

Hanya gunakan referensi berikut. Untuk referensi baru, DOI wajib diverifikasi terlebih dahulu.

**Fondasi arsitektur dan pruning:**
- Sandler et al. (2018), MobileNetV2, DOI 10.1109/CVPR.2018.00474
- Liu et al. (2017), Network Slimming, DOI 10.1109/ICCV.2017.298
- Fang et al. (2023), DepGraph, DOI 10.1109/CVPR52729.2023.01544

**Literatur pendukung (2022 sampai 2026):**
- Chen et al. (2022), DOI 10.3389/fpls.2022.1023515
- Hu et al. (2022), DOI 10.1080/09540091.2022.2111405
- Qi, Wang, dan Tang (2022), DOI 10.1007/s11063-022-10863-0
- Cheng et al. (2023), DOI 10.1007/s40747-023-01022-6
- Liu et al. (2023), DOI 10.1016/j.neucom.2023.126297
- Lu et al. (2024), DOI 10.1609/aaai.v38i4.28184
- He dan Xiao (2024), DOI 10.1109/TPAMI.2023.3334614
- Cheng, Zhang, dan Shi (2024), DOI 10.1109/TPAMI.2024.3447085
- Mukherjee et al. (2025), DOI 10.1016/j.engappai.2024.109639

**Metodologis:**
- Peffers et al. (2007), Design Science Research, DOI 10.2753/MIS0742-1222240302
- OECD Frascati Manual (2015), DOI 10.1787/9789264239012-en

**Catatan:** Jurnal terbitan MDPI tidak digunakan dalam penelitian ini sesuai ketentuan kampus.

---

## 11. Konvensi Repositori Git

Repositori ini memakai dua remote Git dengan peran berbeda.

- **`publish`** (`https://github.com/umayahmaya/pruning-multicriteria-poaceae.git`) adalah tujuan push untuk seterusnya. Ini remote yang aktif dipakai.
- **`origin`** (`https://github.com/umayahmaya/pruning-multicriteria.git`) tidak dipakai lagi. Riwayat commit lokalnya memuat sekitar 2,9 GB dataset mentah dan checkpoint model (`.pth`) yang sempat ter-commit lalu dihapus di commit berikutnya, sehingga tetap terbawa di riwayat dan melampaui batas 2 GB per push GitHub. Riwayatnya tidak ditulis ulang, remote ini hanya ditinggalkan.

Riwayat commit lengkap (termasuk seluruh proses perbaikan metodologi) tetap tersimpan apa adanya di branch `main` lokal sebagai catatan pribadi, dan tidak direplikasi ke remote mana pun. Branch `publish` hanya berisi satu commit snapshot kode terbaru, tanpa riwayat, tanpa dataset, dan tanpa checkpoint.

Alur kerja untuk memublikasikan perubahan:

```bash
# 1. Kerja seperti biasa di branch main, commit seperti biasa
git checkout main
# ... edit, commit ...

# 2. Saat siap memublikasikan, salin isi pohon kerja terbaru ke branch publish
git checkout publish
git checkout main -- .
git commit -m "snapshot: ..."

# 3. Push snapshot terbaru sebagai main di remote publish
git push publish publish:main

# 4. Kembali ke main untuk melanjutkan kerja
git checkout main
```
