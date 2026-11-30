"""
79_angka_bab4.py - Menghitung angka Bab IV tesis yang belum ada di JSON lain.
Tidak ada training. Checkpoint hanya dibaca untuk menghitung struktur (parameter,
ukuran, MACs). Semua angka lain dibaca dari JSON hasil.

1. Efisiensi per rasio: jumlah parameter, ukuran model (parameter + buffer float32),
   MACs konvolusi + linear (forward hook, BN tidak dihitung, CLAUDE.md butir 12),
   dicocokkan dengan Tabel III paper. Waktu inferensi dari skrip 65.
   Checkpoint: baseline_9class.pth dan multicriteria_per_rasio_{r}pct_30ep.pth.
   Arsitektur pada rasio yang sama identik untuk semua metode (butir 16).
2. CV: precision, recall, F1 tertimbang dari confusion matrix test setiap unit,
   lalu mean dan std (ddof=1) lintas fold.
3. CV: analisis kesalahan (rata-rata kesalahan per fold, lintas komoditas, lintas
   kelompok patogen, pasangan tersering) per metode dan rasio, dari confusion matrix.
4. CV: selisih akurasi validasi dikurangi akurasi uji per metode.
5. Hold-out: selisih seed 42 lama (run berurutan) dan seed 42 di-reset untuk
   kriteria tunggal (ilustrasi variasi antar run).
6. Titik operasi: rasio terbesar dengan |mean skenario E - mean kontrol 0%| < 2 pp
   (Aturan 5), di CV dan hold-out.
7. Gambar hold-out 5 seed (titik per seed dan error bar std ddof=1), gaya skrip 77.

Jalankan:
    venv/Scripts/python.exe -u scripts/79_angka_bab4.py > logs/79_angka_bab4.log 2>&1
Hasil: outputs/tesis/angka_bab4.json, outputs/figures_tesis/gambar_holdout_akurasi_vs_rasio.{png,pdf}
"""

import os
import sys
import json
from pathlib import Path
from collections import Counter

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CFG
from src.model import load_checkpoint, count_parameters, get_model_size_mb

OUT = ROOT / "outputs" / "tesis" / "angka_bab4.json"
FIG = ROOT / "outputs" / "figures_tesis"
RATIOS = [10, 20, 30, 40, 50, 60, 70]
FOLDS = [1, 2, 3, 4, 5]
SEEDS = ["42", "123", "2024", "7", "99"]
EMPAT = ["l1", "gm", "entropy", "per_rasio"]
DDOF = 1
MACS_PAPER = {0: 299.51, 10: 274.09, 20: 248.26, 30: 222.44, 40: 196.61, 50: 170.23, 60: 144.81, 70: 118.98}
PATOGEN = {"Brown_Spot_Rice": "cendawan", "Common_Rust_Corn": "cendawan", "Gray_Leaf_Spot_Corn": "cendawan",
           "Healthy_Corn": "sehat", "Healthy_Rice": "sehat", "Healthy_Sugarcane": "sehat",
           "Leaf_Blast_Rice": "cendawan", "Mosaic_Sugarcane": "virus", "Rust_Sugarcane": "cendawan"}
KELAS = CFG.CLASS_NAMES


def j(path):
    return json.load(open(ROOT / path, encoding="utf-8"))


def macs_conv_linear(model):
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            total[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * kh * kw
        elif isinstance(m, nn.Linear):
            total[0] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224))
    for h in hs:
        h.remove()
    return total[0]


def efisiensi():
    inf = j("outputs/inferensi_ulang_satu_sesi.json")["hasil"]
    hasil = {}
    for r in [0] + RATIOS:
        nama = "baseline_9class.pth" if r == 0 else f"multicriteria_per_rasio_{r}pct_30ep.pth"
        model, _ = load_checkpoint(CFG.CHECKPOINT_DIR / nama, torch.device("cpu"))
        macs = macs_conv_linear(model) / 1e6
        assert abs(round(macs, 2) - MACS_PAPER[r]) < 0.006, (r, macs)
        hasil[r] = {"checkpoint": nama, "params": count_parameters(model), "ukuran_mb": get_model_size_mb(model),
                    "macs_M": macs, "inferensi_median_ms": inf[f"{r}%"]["median_ms"],
                    "inferensi_iqr_ms": inf[f"{r}%"]["iqr_ms"]}
    b = hasil[0]
    for r in hasil:
        h = hasil[r]
        h["hemat_params_persen"] = (1 - h["params"] / b["params"]) * 100
        h["hemat_macs_persen"] = (1 - h["macs_M"] / b["macs_M"]) * 100
        h["hemat_ukuran_persen"] = (1 - h["ukuran_mb"] / b["ukuran_mb"]) * 100
        h["hemat_inferensi_persen"] = (1 - h["inferensi_median_ms"] / b["inferensi_median_ms"]) * 100
    # arsitektur CV identik dengan hold-out pada rasio sama
    man = j("outputs/cv/manifest_cv.json")["unit"]
    for r in RATIOS:
        assert man[f"fold1/per_rasio/{r}"]["num_params"] == hasil[r]["params"]
    assert man["fold1/baseline/0"]["num_params"] == hasil[0]["params"]
    return {str(k): v for k, v in hasil.items()}


def metrik_cm(cm):
    cm = np.array(cm, dtype=float)
    dukung = cm.sum(1)
    tp = np.diag(cm)
    pred = cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, dukung, out=np.zeros_like(tp), where=dukung > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    w = dukung / dukung.sum()
    return {"accuracy": tp.sum() / cm.sum() * 100, "precision": (prec * w).sum() * 100,
            "recall": (rec * w).sum() * 100, "f1": (f1 * w).sum() * 100}


def kesalahan_cm(cm):
    cm = np.array(cm)
    total = lintas_tanaman = lintas_patogen = 0
    pasangan = Counter()
    for i in range(9):
        for k in range(9):
            if i != k and cm[i, k]:
                n = int(cm[i, k])
                total += n
                pasangan[f"{KELAS[i]} -> {KELAS[k]}"] += n
                lintas_tanaman += n * (CFG.PLANT_MAP[KELAS[i]] != CFG.PLANT_MAP[KELAS[k]])
                lintas_patogen += n * (PATOGEN[KELAS[i]] != PATOGEN[KELAS[k]])
    return total, lintas_tanaman, lintas_patogen, pasangan


def cv():
    man = j("outputs/cv/manifest_cv.json")["unit"]
    metrik, salah, gap = {}, {}, {}
    unit = [("kontrol", 0), ("baseline", 0)] + [(m, r) for m in EMPAT for r in RATIOS]
    pasangan_semua = Counter()
    for m, r in unit:
        rows = [metrik_cm(man[f"fold{f}/{m}/{r}"]["test"]["confusion_matrix"]) for f in FOLDS]
        for f, row in zip(FOLDS, rows):  # cek: akurasi dari confusion matrix == akurasi tercatat
            assert abs(row["accuracy"] - man[f"fold{f}/{m}/{r}"]["test"]["accuracy"] * 100) < 1e-9
        metrik[f"{m}/{r}"] = {k: {"mean": float(np.mean([x[k] for x in rows])),
                                  "std": float(np.std([x[k] for x in rows], ddof=DDOF))} for k in rows[0]}
        t = [kesalahan_cm(man[f"fold{f}/{m}/{r}"]["test"]["confusion_matrix"]) for f in FOLDS]
        pas = sum((x[3] for x in t), Counter())
        if m in EMPAT:
            pasangan_semua += pas
        salah[f"{m}/{r}"] = {"rata_kesalahan_per_fold": float(np.mean([x[0] for x in t])),
                             "rata_lintas_tanaman_per_fold": float(np.mean([x[1] for x in t])),
                             "rata_lintas_patogen_per_fold": float(np.mean([x[2] for x in t])),
                             "pasangan_tersering": pas.most_common(1)[0][0] if pas else None,
                             "jumlah_pasangan_tersering_5fold": pas.most_common(1)[0][1] if pas else 0}
        if m in EMPAT:
            gap[f"{m}/{r}"] = float(np.mean([(man[f"fold{f}/{m}/{r}"]["val"]["accuracy"]
                                              - man[f"fold{f}/{m}/{r}"]["test"]["accuracy"]) * 100 for f in FOLDS]))
    total_salah = sum(pasangan_semua.values())
    gap_metode = {m: float(np.mean([gap[f"{m}/{r}"] for r in RATIOS])) for m in EMPAT}
    gap_baseline = [(man[f"fold{f}/baseline/0"]["val"]["accuracy"] - man[f"fold{f}/baseline/0"]["test"]["accuracy"]) * 100
                    for f in FOLDS]
    per_fold = {m: {str(r): [man[f"fold{f}/{m}/{r}"]["test"]["accuracy"] * 100 for f in FOLDS] for r in RATIOS}
                for m in EMPAT}
    per_fold["kontrol"] = {"0": [man[f"fold{f}/kontrol/0"]["test"]["accuracy"] * 100 for f in FOLDS]}
    per_fold["baseline"] = {"0": [man[f"fold{f}/baseline/0"]["test"]["accuracy"] * 100 for f in FOLDS]}
    val_fold = {f"fold{f}": {m: {str(r): man[f"fold{f}/{m}/{r}"]["val"]["benar"] for r in RATIOS} for m in ("l1", "gm", "entropy")}
                for f in FOLDS}
    return {"metrik_klasifikasi": metrik, "kesalahan": salah,
            "pasangan_tersering_semua_model_pruning": [[k, v] for k, v in pasangan_semua.most_common(5)],
            "total_kesalahan_semua_model_pruning": total_salah,
            "gap_val_minus_test_per_metode_pp": gap_metode, "gap_val_minus_test_per_unit_pp": gap,
            "gap_val_minus_test_baseline_per_fold_pp": gap_baseline,
            "akurasi_test_per_fold": per_fold, "val_benar_per_fold_kriteria_tunggal": val_fold}


def holdout_variasi():
    lama = j("outputs/multiseed_single_criteria_results.json")["kriteria"]
    baru = j("outputs/multiseed_lima_seed_results.json")["runs"]
    out = {}
    for k in ("l1", "gm", "entropy"):
        out[k] = {str(r): (baru[k][f"{r}%"]["42"]["accuracy"] - lama[k][f"{r}%"]["per_seed"]["42"]["accuracy"]) * 100
                  for r in RATIOS}
    terbesar = max(((k, r, v) for k in out for r, v in out[k].items()), key=lambda x: abs(x[2]))
    return {"selisih_seed42_reset_minus_berurutan_pp": out, "terbesar": list(terbesar)}


def titik_operasi():
    agr_cv = j("outputs/cv/agregat_cv.json")
    k_cv = agr_cv["kontrol_rasio0"]["mean"] if "kontrol_rasio0" in agr_cv else None
    man = j("outputs/cv/manifest_cv.json")["unit"]
    kont = np.array([man[f"fold{f}/kontrol/0"]["test"]["accuracy"] * 100 for f in FOLDS])
    hasil = {}
    pr_cv = {r: np.array([man[f"fold{f}/per_rasio/{r}"]["test"]["accuracy"] * 100 for f in FOLDS]) for r in RATIOS}
    sel_cv = {r: float(pr_cv[r].mean() - kont.mean()) for r in RATIOS}
    agr = j("outputs/agregat_lima_seed.json")
    sel_ho = {r: agr["per_metode"]["per_rasio"][f"{r}%"]["mean"] - agr["kontrol_rasio0"]["mean"] for r in RATIOS}
    for nama, sel in (("cv", sel_cv), ("holdout", sel_ho)):
        dalam = [r for r in RATIOS if abs(sel[r]) < 2.0]
        # rasio terbesar sebelum selisih pertama kali mencapai 2 pp
        terbesar = None
        for r in RATIOS:
            if abs(sel[r]) < 2.0:
                terbesar = r
            else:
                break
        hasil[nama] = {"selisih_vs_kontrol_pp": {str(r): v for r, v in sel.items()}, "rasio_dalam_2pp": dalam,
                       "rasio_terbesar_berurutan_dalam_2pp": terbesar}
    hasil["cv"]["selisih_per_fold_pada_titik"] = [float(x) for x in (pr_cv[hasil["cv"]["rasio_terbesar_berurutan_dalam_2pp"]] - kont)]
    hasil["aturan"] = "rasio terbesar dengan |mean skenario E - mean kontrol 0%| < 2 pp di semua rasio sebelumnya (Aturan 5)"
    return hasil


def gambar_holdout():
    agr = j("outputs/agregat_lima_seed.json")
    pm = agr["per_metode"]
    gaya = {"per_rasio": ("Bobot per rasio (usulan)", "#2a78d6", "o", -1.6),
            "l1": ("L1", "#eb6834", "s", -0.8), "gm": ("GM-Ekspansi", "#1baf7a", "^", 0.0),
            "entropy": ("Entropi", "#eda100", "D", 0.8), "seragam": ("Bobot seragam", "#e87ba4", "v", 1.6)}
    plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(figsize=(5.4, 3.7), dpi=300)
    k = agr["kontrol_rasio0"]
    ax.axhspan(k["mean"] - k["std_ddof1"], k["mean"] + k["std_ddof1"], color="#8a8984", alpha=0.12, lw=0, zorder=0)
    ax.axhline(k["mean"], color="#8a8984", lw=1.2, ls=(0, (4, 3)), zorder=1,
               label=f"Kontrol 0% ({k['mean']:.2f} ± {k['std_ddof1']:.2f})".replace(".", ","))
    for m, (lab, warna, pen, geser) in gaya.items():
        per = np.array([[pm[m][f"{r}%"]["per_seed_persen"][s] for s in SEEDS] for r in RATIOS])
        xs = np.array(RATIOS) + geser
        for i, x in enumerate(xs):
            ax.scatter(np.full(5, x), per[i], s=6, color=warna, alpha=0.45, linewidths=0, zorder=2)
        ax.errorbar(xs, per.mean(1), yerr=per.std(1, ddof=DDOF), color=warna, lw=1.5, elinewidth=1.0, capsize=2.0,
                    marker=pen, markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                    zorder=4 if m == "per_rasio" else 3, label=lab)
    ax.set_xlabel("Rasio pemangkasan (%)")
    ax.set_ylabel("Akurasi uji (%)")
    ax.set_xticks(RATIOS)
    ax.set_xlim(5, 75)
    ax.set_ylim(75, 99)
    ax.set_yticks(np.arange(76, 99, 4))
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=7.4, handlelength=2.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"gambar_holdout_akurasi_vs_rasio.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    hasil = {"deskripsi": "Angka Bab IV tesis yang tidak ada di JSON lain (skrip 79). Lihat docstring.",
             "efisiensi": efisiensi(), "cv": cv(), "holdout_variasi_run": holdout_variasi(),
             "titik_operasi": titik_operasi()}
    gambar_holdout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    print("EFISIENSI (MACs konvolusi + linear cocok dengan Tabel III paper di semua rasio)")
    for r, h in hasil["efisiensi"].items():
        print(f"  {r:>2}%: params {h['params']:,} (-{h['hemat_params_persen']:.2f}%) | ukuran {h['ukuran_mb']:.2f} MB "
              f"(-{h['hemat_ukuran_persen']:.2f}%) | MACs {h['macs_M']:.2f} M (-{h['hemat_macs_persen']:.2f}%) | "
              f"inferensi {h['inferensi_median_ms']:.2f} ms (-{h['hemat_inferensi_persen']:.1f}%)")
    c = hasil["cv"]
    print("\nCV F1 tertimbang (mean) per metode per rasio")
    for m in EMPAT:
        print(f"  {m:<10} " + " ".join(f"{c['metrik_klasifikasi'][f'{m}/{r}']['f1']['mean']:.2f}" for r in RATIOS))
    print(f"  kontrol {c['metrik_klasifikasi']['kontrol/0']['f1']['mean']:.2f}")
    print("\nCV rata-rata kesalahan per fold (lintas tanaman) per metode per rasio")
    for m in EMPAT:
        print(f"  {m:<10} " + " ".join(f"{c['kesalahan'][f'{m}/{r}']['rata_kesalahan_per_fold']:.1f}"
                                      f"({c['kesalahan'][f'{m}/{r}']['rata_lintas_tanaman_per_fold']:.1f})" for r in RATIOS))
    print(f"  kontrol {c['kesalahan']['kontrol/0']}")
    print(f"  pasangan tersering semua model pruning CV: {c['pasangan_tersering_semua_model_pruning']} "
          f"dari {c['total_kesalahan_semua_model_pruning']} kesalahan")
    print(f"\nCV gap val - test (pp): {c['gap_val_minus_test_per_metode_pp']}, baseline per fold {c['gap_val_minus_test_baseline_per_fold_pp']}")
    print(f"\nHold-out seed 42 reset - berurutan terbesar: {hasil['holdout_variasi_run']['terbesar']}")
    print(f"\nTitik operasi: {json.dumps(hasil['titik_operasi'], ensure_ascii=False)}")
    print(f"\n[SELESAI] {OUT}")


if __name__ == "__main__":
    main()
