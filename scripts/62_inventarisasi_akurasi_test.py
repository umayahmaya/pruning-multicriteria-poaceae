"""
62_inventarisasi_akurasi_test.py
TAHAP A SAJA (per instruksi eksplisit: laporkan lalu BERHENTI, tunggu arahan
sebelum lanjut). TIDAK ADA training, TIDAK ADA forward pass evaluasi baru --
murni memeriksa checkpoint yang sudah ada di checkpoints/ dan menelusuri
outputs/*.json yang sudah ada untuk tahu APAKAH akurasi TEST (bukan cuma
validasi) sudah pernah dihitung dan tersimpan untuk tiap kombinasi
(kriteria, rasio, seed).

Pertanyaan pembimbing yang melatarbelakangi audit ini:
  1. Apakah multi-kriteria mengungguli baseline dan kriteria tunggal pada
     akurasi data TEST?
  2. Apakah kesalahan klasifikasi berkurang dengan multi-kriteria?

Metode verifikasi val-vs-test TANPA membuka checkpoint (murni dari angka
akurasi yang tersimpan): dataset_split/test = 175 citra, dataset_split/val
= 174 citra (CLAUDE.md Bagian 3). Untuk akurasi x yang tersimpan, x*175
bulat SEMPURNA hampir pasti berarti TEST, x*174 bulat sempurna hampir pasti
VALIDASI -- dipakai sebagai pemeriksaan silang otomatis di skrip ini,
bukan diasumsikan dari nama file semata.

Skrip ini TIDAK memanggil load_checkpoint(), TIDAK memanggil
evaluate_model(), TIDAK mengimpor apa pun dari src/model.py atau
src/pruning.py yang butuh PyTorch -- murni scan filesystem + baca JSON.

Jalankan:
    venv/Scripts/python.exe -u scripts/62_inventarisasi_akurasi_test.py > logs/62_inventarisasi_akurasi_test.log 2>&1
"""

import sys
import os
import re
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG

CHECKPOINT_DIR = CFG.CHECKPOINT_DIR
OUTPUT_DIR = CFG.OUTPUT_DIR
OUTPUT_CSV = OUTPUT_DIR / "inventarisasi_akurasi_test.csv"

N_TEST = 175
N_VAL = 174
RATIOS = [10, 20, 30, 40, 50, 60, 70]


def cetak_markdown(headers, rows):
    baris_fmt = [[str(c) for c in row] for row in rows]
    lebar = [max(len(str(headers[i])), max((len(r[i]) for r in baris_fmt), default=0)) for i in range(len(headers))]
    def fmt_row(cells):
        return "| " + " | ".join(str(c).ljust(lebar[i]) for i, c in enumerate(cells)) + " |"
    print(fmt_row(headers))
    print("| " + " | ".join("-" * lebar[i] for i in range(len(headers))) + " |")
    for r in baris_fmt:
        print(fmt_row(r))


def klasifikasi_split(accuracy):
    """Dari nilai akurasi (fraksi 0-1) tersimpan, tebak apakah dihitung dari
    174 citra (val) atau 175 citra (test) berdasarkan mana yang mendekati
    bilangan bulat -- pemeriksaan matematis, bukan asumsi dari nama field."""
    if accuracy is None:
        return "?"
    x_test = accuracy * N_TEST
    x_val = accuracy * N_VAL
    dekat_test = abs(x_test - round(x_test)) < 1e-6
    dekat_val = abs(x_val - round(x_val)) < 1e-6
    if dekat_test and not dekat_val:
        return f"TEST ({round(x_test)}/{N_TEST})"
    if dekat_val and not dekat_test:
        return f"VAL ({round(x_val)}/{N_VAL})"
    if dekat_test and dekat_val:
        return f"AMBIGU (cocok keduanya: {round(x_test)}/{N_TEST} & {round(x_val)}/{N_VAL})"
    return f"TIDAK JELAS (bukan pecahan bulat dari {N_TEST} atau {N_VAL})"


def muat_json(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    baris_csv = []

    # ================================================================
    # 1. Scan checkpoint files per kategori
    # ================================================================
    semua_file = sorted(os.listdir(CHECKPOINT_DIR))

    pola = {
        "baseline": re.compile(r"^baseline_(?:9class|30ep_seed(\d+))\.pth$"),
        "L1": re.compile(r"^ablation_l1_(\d+)pct_30ep(?:_seed(\d+))?\.pth$"),
        "GM-Ekspansi": re.compile(r"^ablation_gmexp_(\d+)pct_30ep(?:_seed(\d+))?\.pth$"),
        "Entropi": re.compile(r"^ablation_entropy_(\d+)pct_30ep_traincal(?:_seed(\d+))?\.pth$"),
        "Multi-kriteria (resmi/sekuensial)": re.compile(r"^multicriteria_per_rasio_(\d+)pct_30ep(?:_seed(\d+))?\.pth$"),
        "Multi-kriteria SERAGAM (skrip 60)": re.compile(r"^perbandingan_seragam_(\d+)pct_seed(\d+)_30ep\.pth$"),
        "Multi-kriteria ADAPTIF (skrip 60)": re.compile(r"^perbandingan_adaptif_(\d+)pct_seed(\d+)_30ep\.pth$"),
    }

    checkpoint_ditemukan = {kategori: [] for kategori in pola}
    for fname in semua_file:
        for kategori, rgx in pola.items():
            m = rgx.match(fname)
            if m:
                if kategori == "baseline":
                    seed = m.group(1) if m.group(1) else "42(default, baseline_9class.pth)"
                    checkpoint_ditemukan[kategori].append({"file": fname, "rasio": 0, "seed": seed})
                else:
                    rasio = int(m.group(1))
                    seed = m.group(2) if m.group(2) else "42(default, tanpa akhiran seed)"
                    checkpoint_ditemukan[kategori].append({"file": fname, "rasio": rasio, "seed": seed})
                break

    print(f"\n{'=' * 100}")
    print("BAGIAN 1 -- CHECKPOINT YANG TERSEDIA PER KATEGORI")
    print(f"{'=' * 100}")
    for kategori, daftar in checkpoint_ditemukan.items():
        rasio_set = sorted(set(d["rasio"] for d in daftar))
        seed_set = sorted(set(d["seed"] for d in daftar), key=str)
        print(f"\n[{kategori}] {len(daftar)} checkpoint ditemukan")
        print(f"  Rasio  : {rasio_set}")
        print(f"  Seed   : {seed_set}")

    # ================================================================
    # 2. Muat seluruh file JSON kandidat sumber akurasi test/val
    # ================================================================
    j_multiseed_baseline = muat_json(OUTPUT_DIR / "multiseed_results.json")
    j_multiseed_single = muat_json(OUTPUT_DIR / "multiseed_single_criteria_results.json")
    j_multiseed_multi = muat_json(OUTPUT_DIR / "multiseed_per_rasio_results.json")
    j_multicriteria_per_rasio = muat_json(OUTPUT_DIR / "multicriteria_per_rasio.json")
    j_ablation_gm_expansion = muat_json(OUTPUT_DIR / "ablation_gm_expansion.json")
    j_ablation_val = muat_json(OUTPUT_DIR / "ablation_val_results.json")
    j_tabel_hasil_lengkap = muat_json(OUTPUT_DIR / "tabel_hasil_lengkap.json")
    j_perbandingan = muat_json(OUTPUT_DIR / "perbandingan_seragam_vs_adaptif.json")

    # ================================================================
    # 3. BASELINE -- akurasi test sudah ada di mana?
    # ================================================================
    print(f"\n{'=' * 100}")
    print("BAGIAN 2 -- AKURASI TEST SUDAH TERSIMPAN ATAU BELUM? (per checkpoint)")
    print(f"{'=' * 100}")

    print("\n--- BASELINE ---")
    headers = ["checkpoint", "seed", "akurasi_tersimpan", "klasifikasi_split", "sumber_file"]
    rows = []
    if j_tabel_hasil_lengkap:
        acc = j_tabel_hasil_lengkap["results"]["baseline"]["accuracy"]
        rows.append(["baseline_9class.pth", "42", f"{acc:.4f}", klasifikasi_split(acc), "tabel_hasil_lengkap.json:results.baseline.accuracy"])
        baris_csv.append({"kategori": "baseline", "rasio": 0, "seed": "42", "checkpoint": "baseline_9class.pth",
                           "akurasi": acc, "split": klasifikasi_split(acc), "sumber": "tabel_hasil_lengkap.json"})
    if j_multiseed_baseline:
        for seed, v in j_multiseed_baseline["configs"]["baseline"]["per_seed"].items():
            acc = v["accuracy"]
            rows.append([v["checkpoint"], seed, f"{acc:.4f}", klasifikasi_split(acc), "multiseed_results.json:configs.baseline.per_seed"])
            baris_csv.append({"kategori": "baseline", "rasio": 0, "seed": seed, "checkpoint": v["checkpoint"],
                               "akurasi": acc, "split": klasifikasi_split(acc), "sumber": "multiseed_results.json"})
    cetak_markdown(headers, rows)

    # ================================================================
    # 4. KRITERIA TUNGGAL (L1, GM-Ekspansi, Entropi) per rasio, per seed
    # ================================================================
    for nama_kriteria, kunci_json in [("l1", "L1"), ("gm", "GM-Ekspansi"), ("entropy", "Entropi")]:
        print(f"\n--- KRITERIA TUNGGAL: {kunci_json} ---")
        headers = ["rasio", "seed", "akurasi_test_3seed_json", "split", "akurasi_val_1seed_json", "split_val",
                   "checkpoint_ada?"]
        rows = []
        ckpt_by_rasio_seed = {(d["rasio"], str(d["seed"]).split("(")[0]) for d in checkpoint_ditemukan[kunci_json]}
        for rasio in RATIOS:
            rasio_key = f"{rasio}%"
            akurasi_val_1seed = None
            if j_ablation_val and nama_kriteria in j_ablation_val.get("ablation_val_results", {}).get(rasio_key, {}):
                akurasi_val_1seed = j_ablation_val["ablation_val_results"][rasio_key][nama_kriteria]["accuracy"]
            elif nama_kriteria == "gm" and j_ablation_gm_expansion:
                akurasi_val_1seed = j_ablation_gm_expansion["results"][rasio_key]["validasi"]["accuracy"]

            for seed in ["42", "123", "2024"]:
                akurasi_test = None
                if j_multiseed_single:
                    try:
                        akurasi_test = j_multiseed_single["kriteria"][nama_kriteria][rasio_key]["per_seed"][seed]["accuracy"]
                    except KeyError:
                        pass
                ada_ckpt = (rasio, seed) in ckpt_by_rasio_seed
                rows.append([rasio_key, seed,
                             f"{akurasi_test:.4f}" if akurasi_test is not None else "TIDAK ADA",
                             klasifikasi_split(akurasi_test) if akurasi_test is not None else "-",
                             f"{akurasi_val_1seed:.4f}" if (seed == "42" and akurasi_val_1seed is not None) else "-",
                             klasifikasi_split(akurasi_val_1seed) if (seed == "42" and akurasi_val_1seed is not None) else "-",
                             "YA" if ada_ckpt else "TIDAK"])
                baris_csv.append({"kategori": kunci_json, "rasio": rasio, "seed": seed,
                                   "checkpoint": "ada" if ada_ckpt else "TIDAK ADA",
                                   "akurasi": akurasi_test, "split": klasifikasi_split(akurasi_test) if akurasi_test else "-",
                                   "sumber": "multiseed_single_criteria_results.json" if akurasi_test is not None else "-"})
        cetak_markdown(headers, rows)

    # ================================================================
    # 5. MULTI-KRITERIA per rasio, per seed (TIGA sumber independen)
    # ================================================================
    print(f"\n--- MULTI-KRITERIA PER-RASIO (formula aktif) ---")
    print("Catatan: ada TIGA sumber checkpoint/pengukuran independen untuk multi-kriteria yang perlu dibedakan:")
    print("  (a) 'resmi/sekuensial' -- outputs/multicriteria_per_rasio.json, seed 42 saja, tarikan sekuensial")
    print("      (RNG bergantung rasio sebelumnya -- keterbatasan CLAUDE.md Bagian 9)")
    print("  (b) outputs/multiseed_per_rasio_results.json -- seed 42/123/2024, seed 42 untuk rasio 20%/60% PAKAI")
    print("      ULANG checkpoint (a), tapi utk rasio 10/30/40/50/70% di-retrain FRESH (seed 42 BEDA dari (a))")
    print("  (c) scripts/60 'SERAGAM' -- seed 42/43/44, formula identik (a)/(b) tapi seed set BEDA LAGI, rasio 10-50% saja")

    headers = ["rasio", "seed", "sumber", "akurasi_test", "split"]
    rows = []
    for rasio in RATIOS:
        rasio_key = f"{rasio}%"
        if j_multicriteria_per_rasio and rasio_key in j_multicriteria_per_rasio["results"]:
            acc = j_multicriteria_per_rasio["results"][rasio_key]["test"]["accuracy"]
            rows.append([rasio_key, "42", "(a) resmi/sekuensial", f"{acc:.4f}", klasifikasi_split(acc)])
            baris_csv.append({"kategori": "Multi-kriteria(a)", "rasio": rasio, "seed": "42", "checkpoint": "ada",
                               "akurasi": acc, "split": klasifikasi_split(acc), "sumber": "multicriteria_per_rasio.json"})
        if j_multiseed_multi:
            key = f"multicriteria_per_rasio_{rasio}pct"
            if key in j_multiseed_multi["configs"]:
                for seed, v in j_multiseed_multi["configs"][key]["per_seed"].items():
                    acc = v["accuracy"]
                    rows.append([rasio_key, seed, "(b) multiseed 42/123/2024", f"{acc:.4f}", klasifikasi_split(acc)])
                    baris_csv.append({"kategori": "Multi-kriteria(b)", "rasio": rasio, "seed": seed, "checkpoint": "ada",
                                       "akurasi": acc, "split": klasifikasi_split(acc), "sumber": "multiseed_per_rasio_results.json"})
        if j_perbandingan and rasio_key in j_perbandingan.get("per_rasio", {}):
            acc = j_perbandingan["per_rasio"][rasio_key]["seragam"]["test_accuracy_%"]["mean"] / 100
            std = j_perbandingan["per_rasio"][rasio_key]["seragam"]["test_accuracy_%"]["std"]
            rows.append([rasio_key, "42/43/44 (rata2)", "(c) skrip 60 SERAGAM", f"{acc:.4f} (std={std:.2f}pp)", klasifikasi_split(acc)])
            baris_csv.append({"kategori": "Multi-kriteria(c)", "rasio": rasio, "seed": "42/43/44",
                               "checkpoint": "ada", "akurasi": acc, "split": klasifikasi_split(acc),
                               "sumber": "perbandingan_seragam_vs_adaptif.json"})
    cetak_markdown(headers, rows)

    # ================================================================
    # Ringkasan untuk menjawab dua pertanyaan pembimbing
    # ================================================================
    print(f"\n{'=' * 100}")
    print("RINGKASAN -- APA YANG SUDAH BISA DIJAWAB TANPA TRAINING/EVALUASI BARU")
    print(f"{'=' * 100}")
    print("""
Pertanyaan 1 (multi-kriteria vs baseline & kriteria tunggal, akurasi TEST):
  - Baseline: akurasi TEST 3-seed (42/123/2024) SUDAH ADA -- outputs/multiseed_results.json.
  - L1, GM-Ekspansi, Entropi (kriteria tunggal): akurasi TEST 3-seed (42/123/2024), SELURUH 7 rasio,
    SUDAH ADA -- outputs/multiseed_single_criteria_results.json (dihasilkan scripts/48, CLAUDE.md
    Bagian 8 butir 10). Ini BERBEDA dari outputs/ablation_val_results.json dan
    outputs/ablation_gm_expansion.json (yang memang akurasi VALIDASI, dipakai HANYA untuk menurunkan
    bobot per Aturan 1) -- kedua hal ini SUMBER BERBEDA, jangan tertukar.
  - Multi-kriteria: akurasi TEST 3-seed SUDAH ADA di DUA sumber independen (multiseed_per_rasio_results.json
    seed 42/123/2024, DAN scripts/60 SERAGAM seed 42/43/44 untuk rasio 10-50%).
  >> KESIMPULAN BAGIAN INI: seluruh angka untuk menjawab Pertanyaan 1 SUDAH TERSEDIA, tidak perlu
     training atau evaluasi baru sama sekali -- tinggal disusun jadi satu tabel perbandingan.

Pertanyaan 2 (apakah kesalahan klasifikasi berkurang):
  - Seluruh file di atas HANYA menyimpan akurasi/F1 agregat (dan checkpoint/f1_score), TIDAK ada
    confusion matrix atau daftar citra yang salah diprediksi per konfigurasi yang tersimpan secara
    eksplisit untuk perbandingan 3-seed ini.
  - Akurasi agregat SECARA TIDAK LANGSUNG memberi jumlah kesalahan (mis. akurasi 96% pada 175 citra =
    7 kesalahan), tapi TIDAK memberi tahu APAKAH kesalahannya kelas yang sama, atau berkurang/berpindah
    polanya antar konfigurasi.
  >> KESIMPULAN BAGIAN INI: Pertanyaan 2 BELUM bisa dijawab detail dari data yang tersimpan saat ini.
     Untuk menjawabnya perlu memuat checkpoint yang SUDAH ADA (tidak perlu training ulang) dan
     menjalankan forward pass di test set untuk mengambil confusion matrix / daftar prediksi salah --
     ini murni evaluasi, BUKAN training, tapi BELUM dijalankan di skrip ini sesuai instruksi
     ("Laporkan hasil Tahap A dulu dan BERHENTI").
""")

    # ----- Simpan CSV -----
    fieldnames = ["kategori", "rasio", "seed", "checkpoint", "akurasi", "split", "sumber"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(baris_csv)
    print(f"[INFO] Tabel disimpan: {OUTPUT_CSV} ({len(baris_csv)} baris)")
    print("\n[BERHENTI SESUAI INSTRUKSI] Tahap A selesai. Menunggu arahan sebelum lanjut ke tahap berikutnya.")


if __name__ == "__main__":
    main()
