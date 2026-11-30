"""
83_angka_paper_icera.py - Angka dan gambar untuk paper ICERA 2027 (CV 5 fold sebagai
evaluasi utama, hold-out 5 seed sebagai pelengkap). Tidak ada training, hanya membaca JSON.

Keputusan penulis 2026-11-26: CV utama dan hold-out pelengkap. Judul menonjolkan
multi-kriteria. Hipotesis paper memakai dua kondisi seperti naskah ICGHIT (tidak pernah
terburuk, penurunan paling landai), dilaporkan apa adanya untuk CV dan hold-out.

Isi:
  1. Tabel akurasi uji CV (mean +/- std ddof=1, 5 fold, 227 citra per fold) untuk L1,
     GM-Ekspansi, Entropi, bobot seragam, bobot per rasio, Val-selected, dan kontrol 0%.
  2. Ringkasan kurva (slope, R2, mean 10-70%, worst drop) dengan definisi skrip 74.
     Untuk lima metode lama dihitung ulang lalu dicocokkan dengan agregat_cv.json (assert).
     Untuk bobot seragam angka ini DESKRIPTIF (tidak ada di rencana butir 19).
  3. Peringkat per rasio dari jumlah citra benar (seri dengan terburuk dihitung terburuk),
     di antara 4 metode (L1, GM, Entropi, Per-rasio) dan 5 metode (+ seragam).
  4. Bobot per rasio: rata-rata, min, maks lintas 5 fold.
  5. Analisis kesalahan dari confusion matrix uji CV (mean per fold).
  6. Ringkasan hold-out 5 seed (dibaca dari agregat_lima_seed.json).
  7. Gambar bahasa Inggris akurasi uji CV vs rasio.

Jalankan:
    venv/Scripts/python.exe -u scripts/83_angka_paper_icera.py > logs/83_angka_paper_icera.log 2>&1
Hasil: outputs/figures_paper/angka_icera.json, outputs/figures_paper/fig_icera_cv_accuracy.{png,pdf}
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
MAN = ROOT / "outputs" / "cv" / "manifest_cv.json"
MAN_SER = ROOT / "outputs" / "cv_seragam" / "manifest_cv_seragam.json"
AGR_CV = ROOT / "outputs" / "cv" / "agregat_cv.json"
AGR_SER = ROOT / "outputs" / "cv_seragam" / "agregat_cv_seragam.json"
AGR_HO = ROOT / "outputs" / "agregat_lima_seed.json"
OUT_DIR = ROOT / "outputs" / "figures_paper"
OUT = OUT_DIR / "angka_icera.json"

FOLDS = [1, 2, 3, 4, 5]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
N = 227
DDOF = 1
KELAS = ["Brown_Spot_Rice", "Common_Rust_Corn", "Gray_Leaf_Spot_Corn", "Healthy_Corn", "Healthy_Rice",
         "Healthy_Sugarcane", "Leaf_Blast_Rice", "Mosaic_Sugarcane", "Rust_Sugarcane"]
TANAMAN = {0: "rice", 4: "rice", 6: "rice", 1: "corn", 2: "corn", 3: "corn", 5: "cane", 7: "cane", 8: "cane"}
EMPAT = ["l1", "gm", "entropy", "per_rasio"]
LIMA = ["l1", "gm", "entropy", "seragam", "per_rasio"]


def kurva(mean_curve, kontrol_mean):
    x = np.array(RATIOS, dtype=float)
    y = np.asarray(mean_curve, dtype=float)
    slope, icpt = np.polyfit(x, y, 1)
    pred = slope * x + icpt
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"slope": float(slope), "r2": float(r2), "mean_10_70": float(y.mean()),
            "worst_drop_vs_kontrol": float(kontrol_mean - y.min())}


def main():
    man = json.load(open(MAN, encoding="utf-8"))["unit"]
    ser = json.load(open(MAN_SER, encoding="utf-8"))["unit"]
    agr = json.load(open(AGR_CV, encoding="utf-8"))
    agr_ser = json.load(open(AGR_SER, encoding="utf-8"))
    ho = json.load(open(AGR_HO, encoding="utf-8"))
    assert agr["status"] == "FINAL" and agr["unit_selesai"] == 150
    assert sum(1 for v in ser.values() if v.get("status") == "selesai") == 35
    assert not agr_ser["mode_uji"]

    def unit(f, m, r):
        u = (ser if m == "seragam" else man)[f"fold{f}/{m}/{r}"]
        assert u["test"]["total"] == N
        return u

    benar = {m: {r: np.array([unit(f, m, r)["test"]["benar"] for f in FOLDS]) for r in RATIOS} for m in LIMA}
    vs = {r: np.array([agr["akurasi_per_fold"]["val_selected"][f"{r}%"][f"fold{f}"] for f in FOLDS]) for r in RATIOS}
    kontrol = np.array([unit(f, "kontrol", 0)["test"]["benar"] for f in FOLDS]) / N * 100
    assert abs(kontrol.mean() - agr["kontrol"]["mean"]) < 1e-9

    tabel = {}
    for m in LIMA:
        tabel[m] = {f"{r}%": {"mean": float((benar[m][r] / N * 100).mean()),
                              "std": float((benar[m][r] / N * 100).std(ddof=DDOF))} for r in RATIOS}
    tabel["val_selected"] = {f"{r}%": {"mean": float(vs[r].mean()), "std": float(vs[r].std(ddof=DDOF))} for r in RATIOS}
    # cocokkan dengan agregat skrip 74 dan 82
    for m in ["l1", "gm", "entropy", "per_rasio", "val_selected"]:
        for r in RATIOS:
            ref = agr["mean_std_lintas_fold"][m][f"{r}%"]
            refm = ref["mean"] if "mean" in ref else ref["mean_pp"]
            assert abs(tabel[m][f"{r}%"]["mean"] - refm) < 1e-9, (m, r)
    for r in RATIOS:
        assert abs(tabel["seragam"][f"{r}%"]["mean"] - agr_ser["per_rasio"][f"{r}%"]["mean_seragam"]) < 1e-9

    ringkas = {}
    for m in LIMA + ["val_selected"]:
        ringkas[m] = kurva([tabel[m][f"{r}%"]["mean"] for r in RATIOS], kontrol.mean())
    for m in ["l1", "gm", "entropy", "per_rasio", "val_selected"]:
        ref = agr["kurva_rata_rata"][m]
        for k in ("slope", "r2", "mean_10_70", "worst_drop_vs_kontrol"):
            assert abs(ringkas[m][k] - ref[k]) < 1e-9, (m, k)

    def peringkat(metode):
        hasil = {}
        for r in RATIOS:
            tot = {m: int(benar[m][r].sum()) for m in metode}
            lo, hi = min(tot.values()), max(tot.values())
            hasil[f"{r}%"] = {"terburuk": [m for m in metode if tot[m] == lo],
                              "terbaik": [m for m in metode if tot[m] == hi], "total_benar": tot}
        return hasil

    p4, p5 = peringkat(EMPAT), peringkat(LIMA)
    pr_terburuk_4 = [r for r in p4 if "per_rasio" in p4[r]["terburuk"]]
    pr_terburuk_5 = [r for r in p5 if "per_rasio" in p5[r]["terburuk"]]
    ser_terburuk_5 = [r for r in p5 if "seragam" in p5[r]["terburuk"]]

    bobot = {}
    for r in RATIOS:
        b = {k: [agr["bobot_per_fold"][f"fold{f}"][f"{r}%"][k] for f in FOLDS] for k in ("w_l1", "w_gm", "w_entropi")}
        bobot[f"{r}%"] = {k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))} for k, v in b.items()}

    def kesalahan(m, r):
        tot, lintas, pasangan = [], [], {}
        for f in FOLDS:
            cm = np.array(unit(f, m, r)["test"]["confusion_matrix"])
            off = cm.copy(); np.fill_diagonal(off, 0)
            tot.append(int(off.sum()))
            lintas.append(int(sum(off[i, j] for i in range(9) for j in range(9) if TANAMAN[i] != TANAMAN[j])))
            for i in range(9):
                for j in range(9):
                    if off[i, j]:
                        pasangan[f"{KELAS[i]}->{KELAS[j]}"] = pasangan.get(f"{KELAS[i]}->{KELAS[j]}", 0) + int(off[i, j])
        top = max(pasangan.items(), key=lambda kv: kv[1])
        return {"total_mean": float(np.mean(tot)), "lintas_tanaman_mean": float(np.mean(lintas)),
                "pasangan_tersering": top[0], "pasangan_tersering_mean": top[1] / 5}

    err = {"kontrol/0": kesalahan("kontrol", 0)}
    for r in (30, 40, 70):
        terbaik_tunggal = max(["l1", "gm", "entropy"], key=lambda m: benar[m][r].sum())
        err[f"{terbaik_tunggal}/{r}"] = kesalahan(terbaik_tunggal, r)
        err[f"seragam/{r}"] = kesalahan("seragam", r)
        err[f"per_rasio/{r}"] = kesalahan("per_rasio", r)

    mk = ho["metrik_kurva"]
    holdout = {m: {"mean_10_70": mk[m]["mean_acc_10_70"], "worst_drop": mk[m]["worst_drop_vs_kontrol"],
                   "slope": mk[m]["slope_pp_per_persen"], "r2": mk[m]["r2"]}
               for m in ["l1", "gm", "entropy", "seragam", "per_rasio", "val_selected"]}

    # ---------- cetak ----------
    nama = {"l1": "L1", "gm": "GM", "entropy": "Entropy", "seragam": "Uniform", "per_rasio": "Per-ratio",
            "val_selected": "Val-selected"}
    print("=" * 100)
    print("ANGKA PAPER ICERA 2027, CV 5 fold (227 citra uji per fold), std ddof=1")
    print("=" * 100)
    print(f"Kontrol 0%: {kontrol.mean():.2f} +/- {kontrol.std(ddof=DDOF):.2f}")
    print(f"{'rasio':>5} " + " ".join(f"{nama[m]:>14}" for m in LIMA + ['val_selected']) + "   terbaik(5)  terburuk(5)")
    for r in RATIOS:
        k = f"{r}%"
        print(f"{k:>5} " + " ".join(f"{tabel[m][k]['mean']:6.2f}+/-{tabel[m][k]['std']:4.2f} " for m in LIMA + ['val_selected'])
              + f"  {','.join(nama[m] for m in p5[k]['terbaik'])}  {','.join(nama[m] for m in p5[k]['terburuk'])}")
    for key in ("slope", "r2", "mean_10_70", "worst_drop_vs_kontrol"):
        print(f"{key:>22}: " + " ".join(f"{nama[m]}={ringkas[m][key]:.4f}" for m in LIMA + ['val_selected']))
    print(f"\nPer-rasio terburuk di antara 4 metode pada rasio: {pr_terburuk_4 or 'tidak ada'}")
    print(f"Per-rasio terburuk di antara 5 metode pada rasio: {pr_terburuk_5 or 'tidak ada'}")
    print(f"Seragam terburuk di antara 5 metode pada rasio: {ser_terburuk_5 or 'tidak ada'}")
    print(f"Slope paling landai (5 metode): {nama[max(LIMA, key=lambda m: ringkas[m]['slope'])]}")
    print("\nBobot per rasio lintas fold (mean [min-maks]):")
    for r in RATIOS:
        b = bobot[f"{r}%"]
        print(f"  {r}%: " + "  ".join(f"{k}={b[k]['mean']:.3f} [{b[k]['min']:.3f}-{b[k]['max']:.3f}]" for k in b))
    print("\nKesalahan uji CV (mean per fold):")
    for k, v in err.items():
        print(f"  {k:<14} total {v['total_mean']:.2f} | lintas tanaman {v['lintas_tanaman_mean']:.2f} | "
              f"tersering {v['pasangan_tersering']} ({v['pasangan_tersering_mean']:.2f})")
    print("\nHold-out 5 seed (175 citra):")
    for m, v in holdout.items():
        print(f"  {m:<14} mean {v['mean_10_70']:.2f} | worst drop {v['worst_drop']:.2f} | slope {v['slope']:.4f}")

    # ---------- gambar ----------
    gaya = {"per_rasio": ("Per-ratio weights", "#2a78d6", "o", -2.0),
            "seragam": ("Uniform weights", "#8a5cc2", "v", -1.0),
            "l1": ("L1", "#eb6834", "s", 0.0),
            "gm": ("GM", "#1baf7a", "^", 1.0),
            "entropy": ("Entropy", "#eda100", "D", 2.0)}
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
    km, ks = kontrol.mean(), kontrol.std(ddof=DDOF)
    ax.axhspan(km - ks, km + ks, color="#8a8984", alpha=0.12, lw=0, zorder=0)
    ax.axhline(km, color="#8a8984", lw=1.0, ls=(0, (4, 3)), zorder=1, label=f"Unpruned control ({km:.2f})")
    for m, (lab, col, mk_, dx) in gaya.items():
        mean = np.array([tabel[m][f"{r}%"]["mean"] for r in RATIOS])
        std = np.array([tabel[m][f"{r}%"]["std"] for r in RATIOS])
        ax.errorbar(np.array(RATIOS) + dx, mean, yerr=std, color=col, lw=1.3, elinewidth=0.8, capsize=1.8,
                    marker=mk_, markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                    zorder=4 if m == "per_rasio" else 3, label=lab)
    ax.set_xlabel("Pruning ratio (%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(RATIOS)
    ax.set_xlim(5, 75)
    ax.set_ylim(77, 99)
    ax.set_yticks(np.arange(78, 99, 4))
    ax.grid(axis="y", color="#e4e3df", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=6.4, handlelength=1.8)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig_icera_cv_accuracy.{ext}", bbox_inches="tight")
    plt.close(fig)

    keluaran = {"deskripsi": "Angka paper ICERA 2027. CV 5 fold utama, hold-out 5 seed pelengkap. Fakta saja.",
                "dibuat": datetime.now().isoformat(timespec="seconds"), "ddof": DDOF, "citra_uji_per_fold": N,
                "catatan_seragam": "Slope, R2, mean, worst drop bobot seragam di CV bersifat deskriptif, tidak ada di rencana butir 19.",
                "kontrol": {"mean": float(km), "std": float(ks)}, "tabel_cv": tabel, "ringkasan_kurva_cv": ringkas,
                "peringkat_4_metode": p4, "peringkat_5_metode": p5,
                "per_rasio_terburuk_4": pr_terburuk_4, "per_rasio_terburuk_5": pr_terburuk_5,
                "seragam_terburuk_5": ser_terburuk_5, "bobot_lintas_fold": bobot, "kesalahan_cv": err,
                "holdout_ringkas": holdout}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUT}")


if __name__ == "__main__":
    main()
