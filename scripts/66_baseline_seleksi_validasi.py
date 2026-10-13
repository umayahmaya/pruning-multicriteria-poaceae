"""
66_baseline_seleksi_validasi.py - Baseline "val-selected" dan metrik ringkas
untuk Tabel II paper ICGHIT 2027 (revisi pasca-review).

Definisi baseline val-selected:
    Di setiap rasio, pilih kriteria tunggal (L1 depthwise, GM-Ekspansi,
    Entropi) dengan akurasi VALIDASI seed 42 tertinggi -- angka yang sama
    yang dipakai menurunkan bobot w_k(r). Lalu laporkan akurasi TEST 3 seed
    (42/123/2024) kriteria itu. Akurasi test TIDAK dipakai untuk memilih.
    Bila beberapa kriteria seri di validasi (akurasi identik, mungkin terjadi
    karena 1 citra = 1/174), akurasi test per seed dirata-rata lintas kriteria
    yang seri, lalu mean dan std dihitung lintas seed.

Metrik ringkas (dari mean test 3 seed, rasio 10-70%):
    - mean_acc_10_70: rata-rata ketujuh mean akurasi test
    - worst_drop_vs_baseline: mean KONTROL RASIO 0% (skrip 67, acuan utama sejak
      2026-10-02) dikurangi mean akurasi terendah
    - worst_drop_vs_baseline_lama: idem terhadap baseline lama (3 run independen
      dari ImageNet, 30 epoch), disimpan sebagai referensi saja
    - slope dan R2: regresi linier mean akurasi vs rasio (sama dengan skrip 64)

Std memakai ddof=1 (simpangan baku sampel), keputusan 2026-09-30.
Tidak ada training. Hanya membaca JSON.

Sumber:
    outputs/ablation_val_results.json        (validasi L1 dan Entropi, seed 42)
    outputs/ablation_gm_expansion.json       (validasi GM-Ekspansi, seed 42)
    outputs/multiseed_single_criteria_results.json (test 3 seed kriteria tunggal)
    outputs/multiseed_per_rasio_results.json (test 3 seed multi-kriteria)
    outputs/multiseed_results.json           (test 3 seed baseline)

Hasil: outputs/val_selected_baseline.json
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats as scistats

from src.config import CFG

RATIOS = [10, 20, 30, 40, 50, 60, 70]
SEEDS = ["42", "123", "2024"]
DDOF_STD = 1
KRITERIA = ["l1", "gm", "entropy"]
OUTPUT_PATH = CFG.OUTPUT_DIR / "val_selected_baseline.json"


def muat(nama):
    with open(CFG.OUTPUT_DIR / nama, encoding="utf-8") as f:
        return json.load(f)


def ringkas(per_seed):
    a = np.array([per_seed[s] for s in SEEDS])
    return float(a.mean()), float(a.std(ddof=DDOF_STD))


def metrik_kurva(means, baseline_mean, baseline_lama_mean):
    ys = np.array([means[r] for r in RATIOS])
    reg = scistats.linregress(np.array(RATIOS, dtype=float), ys)
    return {
        "mean_acc_10_70": float(ys.mean()),
        "worst_drop_vs_baseline": float(baseline_mean - ys.min()),
        "worst_drop_vs_baseline_lama": float(baseline_lama_mean - ys.min()),
        "slope": float(reg.slope),
        "r2": float(reg.rvalue ** 2),
    }


def main():
    val_l1_ent = muat("ablation_val_results.json")["ablation_val_results"]
    val_gm = muat("ablation_gm_expansion.json")["results"]
    test_single = muat("multiseed_single_criteria_results.json")["kriteria"]
    test_multi = muat("multiseed_per_rasio_results.json")["configs"]
    test_base = muat("multiseed_results.json")["configs"]["baseline"]["per_seed"]

    base_per_seed = {s: test_base[s]["accuracy"] * 100 for s in SEEDS}
    lama_mean, lama_std = ringkas(base_per_seed)
    print(f"Baseline lama (referensi): {lama_mean:.2f} +- {lama_std:.2f} (ddof={DDOF_STD})")
    kontrol = muat("baseline_kontrol_rasio0.json")["per_seed"]
    kontrol_per_seed = {s: kontrol[s]["accuracy"] * 100 for s in SEEDS}
    base_mean, base_std = ringkas(kontrol_per_seed)
    print(f"Kontrol rasio 0% (acuan worst drop): {base_mean:.2f} +- {base_std:.2f} (ddof={DDOF_STD})")

    # Akurasi test per seed (persen) untuk semua metode
    test = {k: {} for k in KRITERIA + ["multi"]}
    for r in RATIOS:
        for k in KRITERIA:
            ps = test_single[k][f"{r}%"]["per_seed"]
            test[k][r] = {s: ps[s]["accuracy"] * 100 for s in SEEDS}
        ps = test_multi[f"multicriteria_per_rasio_{r}pct"]["per_seed"]
        test["multi"][r] = {s: ps[s]["accuracy"] * 100 for s in SEEDS}

    hasil_rasio = {}
    sel_means = {}
    print(f"\n{'Rasio':<6}{'Val L1':>8}{'Val GM':>8}{'Val Ent':>9}  {'Pemenang val':<18}{'Test val-sel':>15}{'Multi':>15}")
    for r in RATIOS:
        val = {
            "l1": val_l1_ent[f"{r}%"]["l1"]["accuracy"],
            "gm": val_gm[f"{r}%"]["validasi"]["accuracy"],
            "entropy": val_l1_ent[f"{r}%"]["entropy"]["accuracy"],
        }
        # Banding persis memakai jumlah citra benar (174 citra validasi) supaya
        # seri tidak gagal terdeteksi karena galat floating point
        benar = {k: round(v * 174) for k, v in val.items()}
        maks = max(benar.values())
        pemenang = [k for k in KRITERIA if benar[k] == maks]

        per_seed_sel = {s: float(np.mean([test[k][r][s] for k in pemenang])) for s in SEEDS}
        sel_mean, sel_std = ringkas(per_seed_sel)
        multi_mean, multi_std = ringkas(test["multi"][r])
        sel_means[r] = sel_mean

        hasil_rasio[f"{r}%"] = {
            "val_accuracy_seed42_persen": {k: v * 100 for k, v in val.items()},
            "val_benar_dari_174": benar,
            "pemenang_validasi": pemenang,
            "seri": len(pemenang) > 1,
            "test_per_seed_persen": per_seed_sel,
            "test_mean": sel_mean,
            "test_std_ddof1": sel_std,
            "multi_test_mean": multi_mean,
            "multi_test_std_ddof1": multi_std,
        }
        print(f"{r}%{'':<4}{val['l1']*100:8.2f}{val['gm']*100:8.2f}{val['entropy']*100:9.2f}  "
              f"{'+'.join(pemenang):<18}{sel_mean:9.2f}+-{sel_std:4.2f}{multi_mean:9.2f}+-{multi_std:4.2f}")

    # Metrik ringkas untuk semua kolom Tabel II
    metrik = {}
    for k in KRITERIA + ["multi"]:
        means = {r: ringkas(test[k][r])[0] for r in RATIOS}
        metrik[k] = metrik_kurva(means, base_mean, lama_mean)
    metrik["val_selected"] = metrik_kurva(sel_means, base_mean, lama_mean)

    print(f"\n{'Metode':<14}{'Mean10-70':>10}{'WorstDrop':>10}{'Slope':>10}{'R2':>7}")
    for k, m in metrik.items():
        print(f"{k:<14}{m['mean_acc_10_70']:10.2f}{m['worst_drop_vs_baseline']:10.2f}"
              f"{m['slope']:10.4f}{m['r2']:7.2f}")

    keluaran = {
        "definisi": ("Per rasio, kriteria tunggal dengan akurasi validasi seed 42 tertinggi "
                     "dipilih, lalu akurasi test 3 seed-nya dilaporkan. Seri di validasi: "
                     "akurasi test per seed dirata-rata lintas kriteria yang seri."),
        "ddof_std": DDOF_STD,
        "kontrol_rasio0": {"test_per_seed_persen": kontrol_per_seed, "test_mean": base_mean,
                           "test_std_ddof1": base_std,
                           "sumber": "outputs/baseline_kontrol_rasio0.json (skrip 67)"},
        "baseline_lama": {"test_per_seed_persen": base_per_seed, "test_mean": lama_mean,
                          "test_std_ddof1": lama_std},
        "per_rasio": hasil_rasio,
        "metrik_ringkas": metrik,
        "sumber": ["outputs/ablation_val_results.json", "outputs/ablation_gm_expansion.json",
                   "outputs/multiseed_single_criteria_results.json",
                   "outputs/multiseed_per_rasio_results.json", "outputs/multiseed_results.json"],
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
