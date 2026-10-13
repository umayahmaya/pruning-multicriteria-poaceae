"""
63_perbandingan_akurasi_dan_confusion_matrix.py
Lanjutan skrip 62 (inventarisasi). TIDAK ADA training di skrip ini.

BAGIAN 1 -- tabel perbandingan akurasi TEST (murni baca outputs/*.json yang
sudah ada, tidak ada komputasi model): Baseline, L1, GM-Ekspansi, Entropi,
Multi-kriteria, ketujuh rasio, mean+-std 3 seed. SEED YANG DIPAKAI KONSISTEN
42/123/2024 di SEMUA metode (multi-kriteria HANYA dari
outputs/multiseed_per_rasio_results.json, BUKAN scripts/60 SERAGAM yang
seednya 42/43/44 -- sesuai instruksi eksplisit, supaya tidak mencampur dua
seed set berbeda dalam satu tabel).

BAGIAN 2 -- confusion matrix: MEMUAT checkpoint yang SUDAH ADA (nama file
diambil LANGSUNG dari field "checkpoint" di JSON yang sama dipakai Bagian 1,
supaya checkpoint yang dievaluasi di sini DIJAMIN konsisten dengan angka
akurasi yang sudah dilaporkan -- bukan direkonstruksi ulang dari pola nama
file), jalankan forward pass di test set (175 citra). TIDAK ADA training,
TIDAK ADA fine-tuning, TIDAK memanggil train_model().

Jalankan:
    venv/Scripts/python.exe -u scripts/63_perbandingan_akurasi_dan_confusion_matrix.py > logs/63_perbandingan_akurasi_dan_confusion_matrix.log 2>&1
"""

import sys
import os
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from scipy import stats as scistats
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint

OUTPUT_DIR = CFG.OUTPUT_DIR
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
RATIOS = [10, 20, 30, 40, 50, 60, 70]
RATIOS_CM = [20, 30]
SEEDS = ["42", "123", "2024"]
N_TEST = 175
PP_PER_CITRA = 100 / N_TEST  # 0,5714... pp/citra

OUTPUT_CSV_AKURASI = OUTPUT_DIR / "perbandingan_akurasi_test_lengkap.csv"
OUTPUT_CSV_CM = OUTPUT_DIR / "confusion_matrix_perbandingan.csv"
OUTPUT_PNG_CM = OUTPUT_DIR / "confusion_matrix_perbandingan.png"


def cetak_markdown(headers, rows, presisi=None):
    presisi = presisi or {}
    baris_fmt = []
    for row in rows:
        sel = []
        for i, v in enumerate(row):
            if isinstance(v, float):
                sel.append(f"{v:.{presisi.get(i, 4)}f}")
            else:
                sel.append(str(v))
        baris_fmt.append(sel)
    lebar = [max(len(str(headers[i])), max((len(r[i]) for r in baris_fmt), default=0)) for i in range(len(headers))]
    def fmt_row(cells):
        return "| " + " | ".join(str(c).ljust(lebar[i]) for i, c in enumerate(cells)) + " |"
    print(fmt_row(headers))
    print("| " + " | ".join("-" * lebar[i] for i in range(len(headers))) + " |")
    for r in baris_fmt:
        print(fmt_row(r))


def muat_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ================================================================
# BAGIAN 1
# ================================================================

def bagian_1():
    print(f"\n{'=' * 100}")
    print("BAGIAN 1 -- TABEL PERBANDINGAN AKURASI TEST (mean +/- std, 3 seed KONSISTEN 42/123/2024)")
    print(f"{'=' * 100}")
    print("Sumber: outputs/multiseed_results.json (baseline), "
          "outputs/multiseed_single_criteria_results.json (L1/GM-Ekspansi/Entropi), "
          "outputs/multiseed_per_rasio_results.json (Multi-kriteria) -- SEED 42/123/2024 SAJA, "
          "scripts/60 SERAGAM (seed 42/43/44) TIDAK dipakai di tabel ini.")

    j_baseline = muat_json(OUTPUT_DIR / "multiseed_results.json")
    j_single = muat_json(OUTPUT_DIR / "multiseed_single_criteria_results.json")
    j_multi = muat_json(OUTPUT_DIR / "multiseed_per_rasio_results.json")

    baseline_accs = [v["accuracy"] * 100 for v in j_baseline["configs"]["baseline"]["per_seed"].values()]
    baseline_mean, baseline_std = float(np.mean(baseline_accs)), float(np.std(baseline_accs))

    data = {}  # (metode, rasio) -> {"mean":, "std":, "accs": [3 nilai]}
    data[("Baseline", 0)] = {"mean": baseline_mean, "std": baseline_std, "accs": baseline_accs}

    nama_kriteria_map = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi"}
    for kunci_json, nama in nama_kriteria_map.items():
        for r in RATIOS:
            rk = f"{r}%"
            accs = [v["accuracy"] * 100 for v in j_single["kriteria"][kunci_json][rk]["per_seed"].values()]
            data[(nama, r)] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "accs": accs}

    for r in RATIOS:
        key = f"multicriteria_per_rasio_{r}pct"
        accs = [v["accuracy"] * 100 for v in j_multi["configs"][key]["per_seed"].values()]
        data[("Multi-kriteria", r)] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "accs": accs}

    metode_pruning = ["L1", "GM-Ekspansi", "Entropi", "Multi-kriteria"]

    baris_csv = []
    print(f"\n--- Tabel Utama ---")
    headers = ["rasio_%", "metode", "acc_mean_%", "acc_std_pp", "n_seed",
               "selisih_vs_baseline_pp", "selisih_vs_baseline_citra",
               "selisih_vs_terbaik_lain_pp", "selisih_vs_terbaik_lain_citra", "kriteria_terbaik_lain",
               "peringkat_di_rasio_ini", "adalah_terburuk"]
    rows = []

    rows.append([0, "Baseline", baseline_mean, baseline_std, 3, 0.0, 0.0, "-", "-", "-", "-", "-"])
    baris_csv.append({"rasio_persen": 0, "metode": "Baseline", "acc_mean_persen": round(baseline_mean, 4),
                       "acc_std_pp": round(baseline_std, 4), "n_seed": 3, "selisih_vs_baseline_pp": 0.0,
                       "selisih_vs_baseline_citra": 0.0, "selisih_vs_terbaik_lain_pp": "",
                       "selisih_vs_terbaik_lain_citra": "", "kriteria_terbaik_lain": "",
                       "peringkat_di_rasio_ini": "", "adalah_terburuk": ""})

    multi_pernah_terburuk = False
    detail_terburuk = []

    for r in RATIOS:
        skor_di_rasio_ini = {m: data[(m, r)]["mean"] for m in metode_pruning}
        peringkat = {m: rank + 1 for rank, m in enumerate(sorted(skor_di_rasio_ini, key=lambda m: -skor_di_rasio_ini[m]))}

        for metode in metode_pruning:
            d = data[(metode, r)]
            selisih_baseline = d["mean"] - baseline_mean
            if metode == "Multi-kriteria":
                lain = {m: skor_di_rasio_ini[m] for m in metode_pruning if m != "Multi-kriteria"}
                terbaik_lain_nama = max(lain, key=lain.get)
                selisih_terbaik = d["mean"] - lain[terbaik_lain_nama]
                is_terburuk = peringkat[metode] == 4
                if is_terburuk:
                    multi_pernah_terburuk = True
                    detail_terburuk.append(r)
            else:
                terbaik_lain_nama, selisih_terbaik = "-", None

            rows.append([r, metode, d["mean"], d["std"], 3, selisih_baseline, selisih_baseline / PP_PER_CITRA,
                         f"{selisih_terbaik:+.4f}" if selisih_terbaik is not None else "-",
                         f"{selisih_terbaik/PP_PER_CITRA:+.2f}" if selisih_terbaik is not None else "-",
                         terbaik_lain_nama, peringkat[metode],
                         "YA" if (metode == "Multi-kriteria" and is_terburuk) else ("-" if metode != "Multi-kriteria" else "tidak")])
            baris_csv.append({"rasio_persen": r, "metode": metode, "acc_mean_persen": round(d["mean"], 4),
                               "acc_std_pp": round(d["std"], 4), "n_seed": 3,
                               "selisih_vs_baseline_pp": round(selisih_baseline, 4),
                               "selisih_vs_baseline_citra": round(selisih_baseline / PP_PER_CITRA, 4),
                               "selisih_vs_terbaik_lain_pp": round(selisih_terbaik, 4) if selisih_terbaik is not None else "",
                               "selisih_vs_terbaik_lain_citra": round(selisih_terbaik / PP_PER_CITRA, 4) if selisih_terbaik is not None else "",
                               "kriteria_terbaik_lain": terbaik_lain_nama,
                               "peringkat_di_rasio_ini": peringkat[metode],
                               "adalah_terburuk": ("YA" if (metode == "Multi-kriteria" and is_terburuk) else "")})
    cetak_markdown(headers, rows, presisi={2: 2, 3: 2, 5: 2, 6: 2})
    print(f"\n[FAKTA] 1 citra test setara {PP_PER_CITRA:.4f} poin persentase (175 citra total).")
    print(f"[FAKTA H1] Multi-kriteria menjadi TERBURUK (peringkat 4 dari 4) di rasio: "
          f"{detail_terburuk if multi_pernah_terburuk else '(tidak pernah)'}")

    # ----- Regresi linier akurasi vs rasio, per metode (H2) -----
    print(f"\n--- Regresi Linier Akurasi vs Rasio (uji H2: kemiringan paling landai?) ---")
    headers2 = ["metode", "slope_pp_per_1pp_rasio", "intercept", "r_squared", "p_value"]
    rows2 = []
    for metode in metode_pruning:
        xs = np.array(RATIOS, dtype=float)
        ys = np.array([data[(metode, r)]["mean"] for r in RATIOS])
        hasil_regresi = scistats.linregress(xs, ys)
        rows2.append([metode, hasil_regresi.slope, hasil_regresi.intercept, hasil_regresi.rvalue ** 2, hasil_regresi.pvalue])
        baris_csv.append({"rasio_persen": "", "metode": metode, "acc_mean_persen": "", "acc_std_pp": "", "n_seed": "",
                           "selisih_vs_baseline_pp": "", "selisih_vs_baseline_citra": "",
                           "selisih_vs_terbaik_lain_pp": "", "selisih_vs_terbaik_lain_citra": "",
                           "kriteria_terbaik_lain": "", "peringkat_di_rasio_ini": "",
                           "adalah_terburuk": f"REGRESI slope={hasil_regresi.slope:.4f} r2={hasil_regresi.rvalue**2:.4f} p={hasil_regresi.pvalue:.3e}"})
    cetak_markdown(headers2, rows2, presisi={1: 4, 2: 2, 3: 4, 4: 3})
    print("(slope = perubahan akurasi test dalam pp untuk tiap kenaikan 1 titik persentase rasio pemangkasan; "
          "makin mendekati 0 = makin landai)")

    with open(OUTPUT_CSV_AKURASI, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(baris_csv[0].keys()))
        writer.writeheader()
        writer.writerows(baris_csv)
    print(f"\n[INFO] Tabel disimpan: {OUTPUT_CSV_AKURASI} ({len(baris_csv)} baris)")

    return j_baseline, j_single, j_multi


# ================================================================
# BAGIAN 2
# ================================================================

def hitung_akurasi_dan_prediksi(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return np.array(all_preds), np.array(all_labels)


def bagian_2(j_baseline, j_single, j_multi):
    print(f"\n{'=' * 100}")
    print("BAGIAN 2 -- CONFUSION MATRIX (memuat checkpoint yang SUDAH ADA, forward pass saja, TIDAK ADA training)")
    print(f"{'=' * 100}")

    device = torch.device("cpu")
    dataloaders, _ = get_dataloaders(SPLIT_DIR)
    test_loader = dataloaders["test"]
    n_class = CFG.NUM_CLASSES
    kelas = CFG.CLASS_NAMES

    # ----- Kumpulkan daftar (metode, rasio, seed, checkpoint_filename) dari JSON yang SAMA dgn Bagian 1 -----
    tugas = []
    for seed, v in j_baseline["configs"]["baseline"]["per_seed"].items():
        tugas.append(("Baseline", 0, seed, v["checkpoint"]))

    nama_kriteria_map = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi"}
    for kunci_json, nama in nama_kriteria_map.items():
        for r in RATIOS_CM:
            rk = f"{r}%"
            for seed, v in j_single["kriteria"][kunci_json][rk]["per_seed"].items():
                tugas.append((nama, r, seed, v["checkpoint"]))

    for r in RATIOS_CM:
        key = f"multicriteria_per_rasio_{r}pct"
        for seed, v in j_multi["configs"][key]["per_seed"].items():
            tugas.append(("Multi-kriteria", r, seed, v["checkpoint"]))

    print(f"[INFO] Total checkpoint akan dievaluasi (forward pass saja): {len(tugas)}")

    prediksi_per_grup = {}  # (metode, rasio) -> list of (preds, labels) per seed
    for metode, rasio, seed, ckpt_name in tugas:
        ckpt_path = CFG.CHECKPOINT_DIR / ckpt_name
        if not ckpt_path.exists():
            print(f"[PERINGATAN] Checkpoint tidak ditemukan, dilewati: {ckpt_path}")
            continue
        model, _ = load_checkpoint(ckpt_path, device)
        preds, labels = hitung_akurasi_dan_prediksi(model, test_loader, device)
        acc = (preds == labels).mean() * 100
        print(f"[OK] {metode} rasio={rasio}% seed={seed} ckpt={ckpt_name} -- akurasi test={acc:.2f}%")
        prediksi_per_grup.setdefault((metode, rasio), []).append((preds, labels))

    # ----- Confusion matrix per grup, dirata-ratakan 3 seed -----
    cm_per_grup = {}
    ringkasan_per_grup = []
    baris_csv_cm = []

    for (metode, rasio), daftar in prediksi_per_grup.items():
        cms = []
        for preds, labels in daftar:
            cm = confusion_matrix(labels, preds, labels=list(range(n_class)))
            cms.append(cm)
        cm_rata2 = np.mean(cms, axis=0)  # bisa pecahan, "dirata-ratakan" literal
        cm_per_grup[(metode, rasio)] = cm_rata2

        per_class_total = cm_rata2.sum(axis=1)
        per_class_benar = np.diag(cm_rata2)
        per_class_acc = np.divide(per_class_benar, per_class_total, out=np.zeros(n_class), where=per_class_total > 0)
        per_class_error = per_class_total - per_class_benar

        kelas_paling_sering_salah_idx = int(np.argmax(per_class_error))
        cm_offdiag = cm_rata2.copy()
        np.fill_diagonal(cm_offdiag, 0)
        idx_pasangan = np.unravel_index(np.argmax(cm_offdiag), cm_offdiag.shape)
        pasangan_true, pasangan_pred = kelas[idx_pasangan[0]], kelas[idx_pasangan[1]]
        nilai_pasangan = cm_offdiag[idx_pasangan]

        n_within, n_cross = 0.0, 0.0
        for i in range(n_class):
            for j in range(n_class):
                if i == j:
                    continue
                if CFG.PLANT_MAP[kelas[i]] == CFG.PLANT_MAP[kelas[j]]:
                    n_within += cm_rata2[i, j]
                else:
                    n_cross += cm_rata2[i, j]

        ringkasan_per_grup.append({
            "metode": metode, "rasio": rasio,
            "kelas_paling_sering_salah": kelas[kelas_paling_sering_salah_idx],
            "jumlah_error_kelas_itu": float(per_class_error[kelas_paling_sering_salah_idx]),
            "pasangan_paling_sering_tertukar": f"{pasangan_true} -> {pasangan_pred}",
            "nilai_pasangan": float(nilai_pasangan),
            "total_error_within_family": float(n_within),
            "total_error_cross_family": float(n_cross),
            "total_error": float(n_within + n_cross),
        })

        for i in range(n_class):
            baris_csv_cm.append({
                "metode": metode, "rasio_persen": rasio, "true_class": kelas[i], "pred_class": kelas[i],
                "avg_count_3seed": round(float(cm_rata2[i, i]), 4), "per_class_acc_persen": round(float(per_class_acc[i]) * 100, 2),
                "per_class_error_count": round(float(per_class_error[i]), 4), "tipe": "diagonal",
            })
            for j in range(n_class):
                if i == j:
                    continue
                if cm_rata2[i, j] > 0:
                    tipe_pasangan = "within_family" if CFG.PLANT_MAP[kelas[i]] == CFG.PLANT_MAP[kelas[j]] else "cross_family"
                    baris_csv_cm.append({
                        "metode": metode, "rasio_persen": rasio, "true_class": kelas[i], "pred_class": kelas[j],
                        "avg_count_3seed": round(float(cm_rata2[i, j]), 4), "per_class_acc_persen": "",
                        "per_class_error_count": "", "tipe": tipe_pasangan,
                    })

    print(f"\n--- Ringkasan per grup (metode x rasio) ---")
    headers = ["metode", "rasio_%", "kelas_paling_sering_salah", "jumlah_error", "pasangan_paling_tertukar",
               "nilai_pasangan", "error_within_family", "error_cross_family", "total_error"]
    rows = []
    for r in ringkasan_per_grup:
        rows.append([r["metode"], r["rasio"], r["kelas_paling_sering_salah"], r["jumlah_error_kelas_itu"],
                     r["pasangan_paling_sering_tertukar"], r["nilai_pasangan"],
                     r["total_error_within_family"], r["total_error_cross_family"], r["total_error"]])
    cetak_markdown(headers, rows, presisi={3: 2, 5: 2, 6: 2, 7: 2, 8: 2})

    with open(OUTPUT_CSV_CM, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(baris_csv_cm[0].keys()))
        writer.writeheader()
        writer.writerows(baris_csv_cm)
    print(f"\n[INFO] Confusion matrix (detail penuh) disimpan: {OUTPUT_CSV_CM} ({len(baris_csv_cm)} baris)")

    # ----- Gambar: Baseline | Multi-kriteria 20% | Multi-kriteria 30% -----
    panel_list = [("Baseline", 0), ("Multi-kriteria", 20), ("Multi-kriteria", 30)]
    fig, axes = plt.subplots(1, len(panel_list), figsize=(6.5 * len(panel_list), 6))
    label_pendek = [k.replace("_", " ") for k in kelas]

    for ax, (metode, rasio) in zip(axes, panel_list):
        if (metode, rasio) not in cm_per_grup:
            ax.set_visible(False)
            continue
        cm = cm_per_grup[(metode, rasio)]
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        judul = f"{metode}" if rasio == 0 else f"{metode} {rasio}%"
        ax.set_title(f"{judul}\n(rata-rata 3 seed)", fontsize=11, fontweight="bold")
        ax.set_xticks(range(n_class))
        ax.set_yticks(range(n_class))
        ax.set_xticklabels(label_pendek, rotation=90, fontsize=7)
        ax.set_yticklabels(label_pendek, fontsize=7)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Kelas Asli")
        for i in range(n_class):
            for j in range(n_class):
                nilai = cm[i, j]
                if nilai > 0.01:
                    warna = "white" if nilai > cm.max() / 2 else "black"
                    ax.text(j, i, f"{nilai:.1f}", ha="center", va="center", fontsize=6, color=warna)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG_CM, dpi=200, bbox_inches="tight")
    print(f"[INFO] Gambar confusion matrix disimpan: {OUTPUT_PNG_CM} (dpi=200)")


def main():
    j_baseline, j_single, j_multi = bagian_1()
    bagian_2(j_baseline, j_single, j_multi)
    print(f"\n{'=' * 100}")
    print("[SELESAI] Data mentah saja -- TIDAK ada kesimpulan metode mana yang lebih baik.")
    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
