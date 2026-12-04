"""
86_angka_paper_sncs.py - Angka tambahan untuk versi jurnal SN Computer Science (keputusan penulis
2026-11-30: conference ditunda, fokus SNCS). Tidak ada training, hanya membaca JSON.

Isi tambahan yang dipilih penulis: (1) hasil per fold CV, (2) tabel hold-out 5 seed lengkap,
(3) analisis bobot per rasio vs bobot seragam (CV dan hold-out, berpasangan per fold/seed).
Semua angka yang juga ada di paper ICERA dicocokkan dengan angka_icera.json (assert).

Jalankan:
    venv/Scripts/python.exe -u scripts/86_angka_paper_sncs.py > logs/86_angka_paper_sncs.log 2>&1
Hasil: outputs/figures_paper/angka_sncs.json, outputs/figures_paper/fig_sncs_cv_per_fold.{png,pdf}
"""

import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGR_CV = ROOT / "outputs" / "cv" / "agregat_cv.json"
AGR_SER = ROOT / "outputs" / "cv_seragam" / "agregat_cv_seragam.json"
AGR_HO = ROOT / "outputs" / "agregat_lima_seed.json"
PER_RASIO_HO = ROOT / "outputs" / "multicriteria_per_rasio.json"
ICERA = ROOT / "outputs" / "figures_paper" / "angka_icera.json"
OUT_DIR = ROOT / "outputs" / "figures_paper"
OUT = OUT_DIR / "angka_sncs.json"

FOLDS = ["fold1", "fold2", "fold3", "fold4", "fold5"]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
R = [f"{r}%" for r in RATIOS]
DDOF = 1
LIMA = ["l1", "gm", "entropy", "seragam", "per_rasio"]
EMPAT = ["l1", "gm", "entropy", "per_rasio"]


def terburuk(nilai, metode):
    """metode yang terburuk; seri dengan terburuk dihitung terburuk (aturan konservatif)"""
    mn = min(round(nilai[m], 6) for m in metode)
    return [m for m in metode if round(nilai[m], 6) == mn]


def main():
    cv = json.load(open(AGR_CV, encoding="utf-8"))
    ser = json.load(open(AGR_SER, encoding="utf-8"))
    ho = json.load(open(AGR_HO, encoding="utf-8"))
    ic = json.load(open(ICERA, encoding="utf-8"))

    # ---------- 1. akurasi per fold ----------
    acc = {m: {r: [cv["akurasi_per_fold"][m][r][f] for f in FOLDS] for r in R} for m in cv["akurasi_per_fold"]}
    acc["seragam"] = {r: list(ser["per_rasio"][r]["seragam_per_fold"]) for r in R}
    for r in R:  # urutan fold di agregat seragam harus sama dengan agregat CV
        assert np.allclose(ser["per_rasio"][r]["per_rasio_per_fold"], acc["per_rasio"][r]), r
    kontrol = [cv["kontrol_per_fold"][f] for f in FOLDS]
    for m in acc:  # rata-rata lintas fold harus sama dengan tabel paper ICERA
        for r in R:
            assert abs(np.mean(acc[m][r]) - ic["tabel_cv"][m][r]["mean"]) < 1e-9, (m, r)

    per_fold = {}
    sel_terburuk_4, sel_terburuk_seragam = [], []
    for i, f in enumerate(FOLDS):
        baris = {"kontrol": kontrol[i]}
        for m in acc:
            v = [acc[m][r][i] for r in R]
            baris[m] = {"mean_10_70": float(np.mean(v)), "terendah": float(min(v)),
                        "worst_drop": float(kontrol[i] - min(v))}
        n_terburuk = {m: 0 for m in LIMA}
        for r in R:
            nilai = {m: acc[m][r][i] for m in LIMA}
            for m in terburuk(nilai, LIMA):
                n_terburuk[m] += 1
            if "per_rasio" in terburuk({m: nilai[m] for m in EMPAT}, EMPAT):
                sel_terburuk_4.append(f"{f} {r}")
            if "seragam" in terburuk({m: nilai[m] for m in ["l1", "gm", "entropy", "seragam"]},
                                     ["l1", "gm", "entropy", "seragam"]):
                sel_terburuk_seragam.append(f"{f} {r}")
        baris["jumlah_rasio_terburuk_di_antara_5"] = n_terburuk
        per_fold[f] = baris

    # ---------- 2. hold-out lengkap ----------
    holdout = {"kontrol": {"mean": ho["kontrol_rasio0"]["mean"], "std": ho["kontrol_rasio0"]["std_ddof1"]}}
    for m in ["l1", "gm", "entropy", "seragam", "per_rasio", "val_selected"]:
        holdout[m] = {r: {"mean": ho["per_metode"][m][r]["mean"], "std": ho["per_metode"][m][r]["std_ddof1"]}
                      for r in R}
        holdout[m]["kurva"] = ho["metrik_kurva"][m]
    peringkat_ho = {}
    for r in R:
        nilai = {m: holdout[m][r]["mean"] for m in LIMA}
        peringkat_ho[r] = {"terbaik": [m for m in LIMA if round(nilai[m], 6) == round(max(nilai.values()), 6)],
                           "terburuk": terburuk(nilai, LIMA)}

    # ---------- 3. bobot per rasio vs seragam ----------
    banding = {}
    for r in R:
        s = ser["per_rasio"][r]
        h = ho["selisih_berpasangan_formula_aktif"]["seragam"][r]
        pr_h, un_h = holdout["per_rasio"][r], holdout["seragam"][r]
        banding[r] = {
            "cv": {"selisih": s["selisih_pp"], "batas_gabungan": s["batas_utama_pp"],
                   "batas_berpasangan": s["batas_pelengkap_pp"], "klasifikasi_gabungan": s["klasifikasi_utama"],
                   "klasifikasi_berpasangan": s["klasifikasi_pelengkap"],
                   "fold_pos_nol_neg": [s["fold_positif"], s["fold_nol"], s["fold_negatif"]]},
            "holdout": {"selisih": h["mean_selisih_pp"], "std_selisih": h["std_selisih_ddof1"],
                        "batas_gabungan": float(np.hypot(pr_h["std"], un_h["std"])),
                        "seed_pos_nol_neg": [h["n_positif"], h["n_nol"], h["n_negatif"]]},
        }
        assert abs(s["selisih_pp"] - (np.mean(acc["per_rasio"][r]) - np.mean(acc["seragam"][r]))) < 1e-9
        assert abs(h["mean_selisih_pp"] - (pr_h["mean"] - un_h["mean"])) < 1e-9

    # ---------- 4. kasus rasio 60% hold-out ----------
    bw = json.load(open(PER_RASIO_HO, encoding="utf-8"))["bobot_per_rasio"]["60%"]
    kasus60 = {
        "val_benar_dari_174": {k: round(bw[f"acc_{k}_val"] * 174) for k in ["l1", "gm", "entropi"]},
        "bobot": {k: bw[f"w_{k}"] for k in ["l1", "gm", "entropi"]},
        "test_mean_5seed": {m: holdout[m]["60%"]["mean"] for m in ["l1", "gm", "entropy", "per_rasio", "seragam"]},
    }

    # ---------- log ----------
    nama = {"l1": "L1", "gm": "GM", "entropy": "Entropy", "seragam": "Uniform", "per_rasio": "Per-ratio",
            "val_selected": "Val-sel."}
    print("=== Per fold: kontrol dan rata-rata 10-70% ===")
    print("fold   kontrol " + " ".join(f"{nama[m]:>9}" for m in ["l1", "gm", "entropy", "seragam", "per_rasio", "val_selected"]))
    for f in FOLDS:
        b = per_fold[f]
        print(f"{f}  {b['kontrol']:7.2f} " + " ".join(f"{b[m]['mean_10_70']:9.2f}" for m in
                                                   ["l1", "gm", "entropy", "seragam", "per_rasio", "val_selected"]))
    print("jumlah rasio terburuk (5 metode) per fold:")
    for f in FOLDS:
        print(f"  {f}: {per_fold[f]['jumlah_rasio_terburuk_di_antara_5']}")
    print(f"sel Per-rasio terburuk di antara 4 (dari 35): {len(sel_terburuk_4)} {sel_terburuk_4}")
    print(f"sel seragam terburuk di antara L1/GM/Ent/seragam (dari 35): {len(sel_terburuk_seragam)} {sel_terburuk_seragam}")
    print("\n=== Bobot per rasio dikurangi seragam ===")
    for r in R:
        c, h = banding[r]["cv"], banding[r]["holdout"]
        print(f"{r:>4} CV {c['selisih']:+.2f} (gab {c['batas_gabungan']:.2f}, pas {c['batas_berpasangan']:.2f}, "
              f"fold {c['fold_pos_nol_neg']}) | HO {h['selisih']:+.2f} (gab {h['batas_gabungan']:.2f}, "
              f"seed {h['seed_pos_nol_neg']})")
    print("\n=== Hold-out peringkat ===")
    for r in R:
        print(f"{r:>4} terbaik {peringkat_ho[r]['terbaik']} terburuk {peringkat_ho[r]['terburuk']}")
    print("\n=== Kasus 60% hold-out ===", json.dumps(kasus60))

    # ---------- gambar per fold ----------
    gaya = {"per_rasio": ("Per-ratio weights", "#2a78d6", "o"), "seragam": ("Uniform weights", "#8a5cc2", "v"),
            "l1": ("L1", "#eb6834", "s"), "gm": ("GM", "#1baf7a", "^"), "entropy": ("Entropy", "#eda100", "D")}
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4), dpi=300, sharex=True, sharey=True)
    for i, f in enumerate(FOLDS):
        ax = axs.flat[i]
        ax.axhline(kontrol[i], color="#8a8984", lw=0.9, ls=(0, (4, 3)), zorder=1)
        for m, (lab, col, mk) in gaya.items():
            ax.plot(RATIOS, [acc[m][r][i] for r in R], color=col, marker=mk, ms=3, lw=1.1,
                    zorder=4 if m == "per_rasio" else 3, label=lab)
        ax.set_title(f"Fold {i + 1} (control {kontrol[i]:.2f})", fontsize=8)
        ax.set_xticks(RATIOS)
        ax.set_ylim(74, 99)
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    leg = axs.flat[5]
    leg.axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#8a8984", lw=0.9, ls=(0, (4, 3))))
    l.append("Unpruned control")
    leg.legend(h, l, loc="center", frameon=False, fontsize=8)
    axs[0, 2].xaxis.set_tick_params(labelbottom=True)  # panel kanan bawah dipakai legenda
    for ax in list(axs[1, :2]) + [axs[0, 2]]:
        ax.set_xlabel("Pruning ratio (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Test accuracy (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig_sncs_cv_per_fold.{ext}", bbox_inches="tight")
    plt.close(fig)

    # gambar akurasi CV sama dengan paper ICERA (skrip 83), disalin dengan nama naskah SNCS (PDF vektor + PNG)
    import shutil
    for ext in ("png", "pdf"):
        shutil.copyfile(OUT_DIR / f"fig_icera_cv_accuracy.{ext}", OUT_DIR / f"fig_sncs_cv_accuracy.{ext}")

    keluaran = {"deskripsi": "Angka tambahan versi jurnal SN Computer Science. Fakta saja, tanpa training.",
                "dibuat": datetime.now().isoformat(timespec="seconds"), "ddof": DDOF,
                "akurasi_per_fold": acc, "kontrol_per_fold": dict(zip(FOLDS, kontrol)), "per_fold": per_fold,
                "sel_per_rasio_terburuk_di_antara_4": sel_terburuk_4,
                "sel_seragam_terburuk_di_antara_4": sel_terburuk_seragam,
                "holdout": holdout, "peringkat_holdout": peringkat_ho, "per_rasio_vs_seragam": banding,
                "kasus_60_holdout": kasus60,
                "per_kelas_unik": json.load(open(ROOT / "outputs" / "cv" / "pembagian_fold.json",
                                                 encoding="utf-8"))["per_kelas_unik"]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUT}")


if __name__ == "__main__":
    main()
