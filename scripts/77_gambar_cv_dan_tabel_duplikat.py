"""
77_gambar_cv_dan_tabel_duplikat.py - Bahan bab hasil tesis. Tidak ada training,
hanya membaca JSON hasil.

1. Gambar akurasi test vs rasio pemangkasan, CV 5 fold. Empat skenario Tabel 11
   (L1, GM-Ekspansi, Entropi, bobot per rasio) ditambah kontrol 0%. Sebaran antar
   fold ditampilkan dua cara: titik per fold (kecil) dan error bar std ddof=1
   di sekitar rata-rata (penanda besar). Titik digeser sedikit per skenario
   supaya tidak saling menutupi. Sumber: outputs/cv/manifest_cv.json.
2. Tabel perbandingan hold-out 5 seed dengan 175 citra uji (angka paper) dan 169
   citra uji (tanpa 6 citra yang punya kembaran identik di latih/validasi).
   Sumber: outputs/dampak_duplikat_holdout.json (skrip 72).

Warna: urutan kategori palet tervalidasi (biru, oranye, aqua, kuning), setiap
skenario juga punya bentuk penanda berbeda supaya tetap terbaca saat dicetak
hitam putih. Label bahasa Indonesia, font Arial.

Jalankan:
    venv/Scripts/python.exe -u scripts/77_gambar_cv_dan_tabel_duplikat.py > logs/77_gambar_cv_dan_tabel_duplikat.log 2>&1
Hasil: outputs/figures_tesis/gambar_cv_akurasi_vs_rasio.{png,pdf}
       outputs/figures_tesis/tabel_dampak_duplikat_holdout.csv
"""

import os
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = ROOT / "outputs" / "cv" / "manifest_cv.json"
DUPLIKAT = ROOT / "outputs" / "dampak_duplikat_holdout.json"
OUT_DIR = ROOT / "outputs" / "figures_tesis"

FOLDS = [1, 2, 3, 4, 5]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
DDOF = 1
# Urutan slot palet tervalidasi. Metode usulan di slot 1 (kontras tertinggi).
GAYA = {
    "per_rasio": {"label": "Bobot per rasio (usulan)", "warna": "#2a78d6", "penanda": "o", "geser": -1.5},
    "l1":        {"label": "L1",                       "warna": "#eb6834", "penanda": "s", "geser": -0.5},
    "gm":        {"label": "GM-Ekspansi",              "warna": "#1baf7a", "penanda": "^", "geser": 0.5},
    "entropy":   {"label": "Entropi",                  "warna": "#eda100", "penanda": "D", "geser": 1.5},
}
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
GRID = "#e4e3df"
NETRAL = "#8a8984"


def gambar_cv():
    man = json.load(open(MANIFEST, encoding="utf-8"))["unit"]
    assert sum(1 for v in man.values() if v["status"] == "selesai") == 150

    def acc(f, m, r):
        return man[f"fold{f}/{m}/{r}"]["test"]["benar"] / man[f"fold{f}/{m}/{r}"]["test"]["total"] * 100

    kontrol = np.array([acc(f, "kontrol", 0) for f in FOLDS])
    plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.edgecolor": TINTA_2,
                         "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2})
    fig, ax = plt.subplots(figsize=(5.4, 3.7), dpi=300)

    km, ks = kontrol.mean(), kontrol.std(ddof=DDOF)
    ax.axhspan(km - ks, km + ks, color=NETRAL, alpha=0.12, lw=0, zorder=0)
    ax.axhline(km, color=NETRAL, lw=1.2, ls=(0, (4, 3)), zorder=1,
               label=f"Kontrol 0% ({km:.2f} ± {ks:.2f})".replace(".", ","))

    ringkas = {}
    for m, g in GAYA.items():
        per_fold = np.array([[acc(f, m, r) for f in FOLDS] for r in RATIOS])  # [rasio, fold]
        mean, std = per_fold.mean(1), per_fold.std(1, ddof=DDOF)
        ringkas[m] = (mean, std)
        xs = np.array(RATIOS) + g["geser"]
        for i, x in enumerate(xs):
            ax.scatter(np.full(len(FOLDS), x), per_fold[i], s=7, color=g["warna"], alpha=0.45,
                       linewidths=0, zorder=2)
        ax.errorbar(xs, mean, yerr=std, color=g["warna"], lw=1.6, elinewidth=1.0, capsize=2.2,
                    marker=g["penanda"], markersize=5.2, markeredgecolor="white", markeredgewidth=0.8,
                    zorder=4 if m == "per_rasio" else 3, label=g["label"])

    ax.set_xlabel("Rasio pemangkasan (%)")
    ax.set_ylabel("Akurasi uji (%)")
    ax.set_xticks(RATIOS)
    ax.set_xlim(5, 75)
    ax.set_ylim(77, 99)
    ax.set_yticks(np.arange(78, 99, 4))  # tick bilangan bulat eksplisit, tanpa pembulatan label
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    leg = ax.legend(loc="lower left", frameon=False, fontsize=7.6, ncol=1, handlelength=2.2)
    for t in leg.get_texts():
        t.set_color(TINTA)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"gambar_cv_akurasi_vs_rasio.{ext}", bbox_inches="tight")
    plt.close(fig)

    print("GAMBAR CV: mean +/- std (ddof=1) yang diplot, 227 citra uji per fold")
    print(f"  Kontrol 0%: {km:.2f} +/- {ks:.2f}")
    for m, (mean, std) in ringkas.items():
        print(f"  {GAYA[m]['label']:<26} " + "  ".join(f"{a:.2f}+/-{b:.2f}" for a, b in zip(mean, std)))


def tabel_duplikat():
    d = json.load(open(DUPLIKAT, encoding="utf-8"))
    metode = [("l1", "L1"), ("gm", "GM-Ekspansi"), ("entropy", "Entropi"), ("seragam", "Bobot seragam"),
              ("per_rasio", "Bobot per rasio")]
    baris = []
    k175, k169 = d["kontrol"]["175"]["mean"], d["kontrol"]["169"]["mean"]
    baris.append(["0% (kontrol)", "Kontrol", f"{k175:.2f}", f"{k169:.2f}", f"{k169 - k175:+.2f}"])
    for r in RATIOS:
        for m, nm in metode:
            a, b = d["per_metode"][m][f"{r}%"]["175"]["mean"], d["per_metode"][m][f"{r}%"]["169"]["mean"]
            baris.append([f"{r}%", nm, f"{a:.2f}", f"{b:.2f}", f"{b - a:+.2f}"])
    for m, nm in metode:
        a, b = d["h2"]["175"]["kurva"][m]["slope"], d["h2"]["169"]["kurva"][m]["slope"]
        baris.append(["slope 10-70%", nm, f"{a:.4f}", f"{b:.4f}", f"{b - a:+.4f}"])
    path = OUT_DIR / "tabel_dampak_duplikat_holdout.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rasio", "metode", "mean_175_citra", "mean_169_citra", "selisih_169_minus_175"])
        w.writerows(baris)
    print(f"\nTABEL DUPLIKAT (hold-out 5 seed, mean akurasi uji %): {len(baris)} baris")
    print(f"  citra dibuang: {d['citra_uji_dibuang']}")
    print(f"  peringkat 5 metode berubah di: {d['peringkat_5_metode_berubah_di'] or 'tidak ada rasio'}")
    for b in baris:
        print("  " + " | ".join(b))


if __name__ == "__main__":
    gambar_cv()
    tabel_duplikat()
    print(f"\n[SELESAI] {OUT_DIR}")
