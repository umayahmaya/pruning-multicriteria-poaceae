"""
84_gambar_paper_icera.py - Gambar pendukung draf Word paper ICERA 2027.
Tidak ada training. Jalankan dengan venv/ (butuh matplotlib).

1. Diagram metode (padanan Fig. 1 TikZ di icera2027_pruning.tex) -> fig_icera_method.png
2. Setiap persamaan display di icera2027_pruning.tex dirender dengan mathtext (font STIX,
   10 pt, 600 dpi) -> docx_eq/eq{n}.png. Skrip 85 menyisipkan gambar ini dengan lebar
   piksel/600 inci, sehingga ukuran huruf rumus sama dengan teks 10 pt.

Mode --id (versi bahasa Indonesia untuk bimbingan, 2026-11-26): sumber
icera2027_pruning_id.tex, persamaan ke docx_eq_id/, diagram fig_icera_method_id.png, dan
gambar akurasi CV berlabel Indonesia fig_icera_cv_accuracy_id.png. Gambar akurasi digambar
ulang dari angka_icera.json (skrip 83) dengan gaya yang sama, tanpa menghitung angka baru.

Jalankan:
    venv/Scripts/python.exe -u scripts/84_gambar_paper_icera.py > logs/84_gambar_paper_icera.log 2>&1
    venv/Scripts/python.exe -u scripts/84_gambar_paper_icera.py --id > logs/84_gambar_paper_icera_id.log 2>&1
"""

import os
import re
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = ROOT / "outputs" / "figures_paper"
ID = "--id" in sys.argv
SNCS = "--sncs" in sys.argv  # 2026-11-30: persamaan naskah SN Computer Science (11 pt, satu kolom)
TEX = DIR / ("sncs_pruning.tex" if SNCS else "icera2027_pruning_id.tex" if ID else "icera2027_pruning.tex")
EQ_DIR = DIR / ("docx_eq_sncs" if SNCS else "docx_eq_id" if ID else "docx_eq")
FS = 11 if SNCS else 10
DPI = 600
L = {"exp": "ekspansi", "dw": "depthwise", "proj": "proyeksi", "gm": "jarak GM", "l1": "norma L1",
     "h": "entropi aktivasi", "fw": "bobot filter", "kw": "bobot kernel", "act": "aktivasi"} if ID else \
    {"exp": "expansion", "dw": "depthwise", "proj": "projection", "gm": "GM distance", "l1": "L1 norm",
     "h": "activation entropy", "fw": "filter weights", "kw": "kernel weights", "act": "activations"}

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})


def ke_mathtext(s):
    s = s.strip()
    s = s.replace(r"\lVert", r"\Vert").replace(r"\rVert", r"\Vert")
    s = s.replace(r"\qquad", r"\quad\quad").replace(r"\frac", r"\dfrac")
    s = re.sub(r"\s*([.,])\s*$", r"\ \1", s)  # tanda baca penutup diberi jarak
    return f"${s}$"


def render_persamaan():
    tex = TEX.read_text(encoding="utf-8")
    eqs = re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", tex, flags=re.S)
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    for f in EQ_DIR.glob("eq*.png"):
        f.unlink()
    for i, e in enumerate(eqs, 1):
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, ke_mathtext(e), fontsize=FS)
        fig.savefig(EQ_DIR / f"eq{i}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.02, transparent=False,
                    facecolor="white")
        plt.close(fig)
        print(f"eq{i}: {ke_mathtext(e)}")
    return len(eqs)


def kotak(ax, x, y, w, h, teks, isi="white", fs=7, garis="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                linewidth=0.7, edgecolor="black", facecolor=isi, linestyle=garis))
    ax.text(x, y, teks, ha="center", va="center", fontsize=fs)


def panah(ax, x0, y0, x1, y1, putus=False, label=None, ly=0.0, lx=0.0, rot=0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", linestyle=(0, (3, 2)) if putus else "-",
                                mutation_scale=7, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, ha="center", va="center", fontsize=5.5, rotation=rot)


def gambar_metode():
    fig, ax = plt.subplots(figsize=(3.45, 1.95), dpi=DPI)
    ax.set_xlim(-1.4, 5.6)
    ax.set_ylim(-3.65, 0.45)
    ax.axis("off")
    bw, bh = 2.3, 0.55
    kotak(ax, 0, 0, bw, bh, r"$1\times1$ " + L["exp"])
    kotak(ax, 0, -1.0, bw, bh, r"$3\times3$ " + L["dw"])
    kotak(ax, 0, -2.0, bw, bh, r"$1\times1$ " + L["proj"])
    panah(ax, 0, -bh / 2, 0, -1.0 + bh / 2)
    panah(ax, 0, -1.0 - bh / 2, 0, -2.0 + bh / 2)
    cw = 2.9
    kotak(ax, 4.0, 0, cw, bh, L["gm"] + r" $s_{GM}(c)$", isi="#ececec")
    kotak(ax, 4.0, -1.0, cw, bh, L["l1"] + r" $s_{L1}(c)$", isi="#ececec")
    kotak(ax, 4.0, -2.0, cw, bh, L["h"] + r" $s_{H}(c)$", isi="#ececec")
    panah(ax, bw / 2, 0, 4.0 - cw / 2, 0, putus=True, label=L["fw"], ly=0.12)
    panah(ax, bw / 2, -1.0, 4.0 - cw / 2, -1.0, putus=True, label=L["kw"], ly=0.12)
    panah(ax, bw / 2, -1.2, 4.0 - cw / 2, -2.0, putus=True, label=L["act"], ly=-0.2, lx=0.05, rot=-24)
    ax.add_patch(Rectangle((4.0 - cw / 2 - 0.1, -2.0 - bh / 2 - 0.1), cw + 0.2, 2.0 + bh + 0.2, fill=False,
                           lw=0.6, linestyle=(0, (1, 1.5))))
    kotak(ax, 2.05, -3.2, 6.7, 0.6,
          r"$I_r(c)=w_1(r)\,\tilde{s}_{L1}(c)+w_2(r)\,\tilde{s}_{GM}(c)+w_3(r)\,\tilde{s}_{H}(c)$", isi="#d4d4d4")
    panah(ax, 4.0, -2.0 - bh / 2 - 0.1, 4.0, -3.2 + 0.3)
    nama = "fig_icera_method_id.png" if ID else "fig_icera_method.png"
    fig.savefig(DIR / nama, dpi=DPI, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"{nama} ditulis")


def koma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def gambar_akurasi_id():
    """Padanan berlabel Indonesia dari fig_icera_cv_accuracy (skrip 83), gaya identik, angka dari JSON."""
    a = json.loads((DIR / "angka_icera.json").read_text(encoding="utf-8"))
    tabel, km, ks = a["tabel_cv"], a["kontrol"]["mean"], a["kontrol"]["std"]
    ratios = [10, 20, 30, 40, 50, 60, 70]
    gaya = {"per_rasio": ("Bobot per rasio", "#2a78d6", "o", -2.0),
            "seragam": ("Bobot seragam", "#8a5cc2", "v", -1.0),
            "l1": ("L1", "#eb6834", "s", 0.0),
            "gm": ("GM", "#1baf7a", "^", 1.0),
            "entropy": ("Entropi", "#eda100", "D", 2.0)}
    with plt.rc_context({"font.family": "Arial", "font.size": 8, "axes.edgecolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "mathtext.fontset": "dejavusans"}):
        fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
        ax.axhspan(km - ks, km + ks, color="#8a8984", alpha=0.12, lw=0, zorder=0)
        ax.axhline(km, color="#8a8984", lw=1.0, ls=(0, (4, 3)), zorder=1,
                   label=f"Kontrol tanpa pemangkasan ({koma(km)})")
        for m, (lab, col, mk_, dx) in gaya.items():
            mean = np.array([tabel[m][f"{r}%"]["mean"] for r in ratios])
            std = np.array([tabel[m][f"{r}%"]["std"] for r in ratios])
            ax.errorbar(np.array(ratios) + dx, mean, yerr=std, color=col, lw=1.3, elinewidth=0.8, capsize=1.8,
                        marker=mk_, markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                        zorder=4 if m == "per_rasio" else 3, label=lab)
        ax.set_xlabel("Rasio pemangkasan (%)")
        ax.set_ylabel("Akurasi uji (%)")
        ax.set_xticks(ratios)
        ax.set_xlim(5, 75)
        ax.set_ylim(77, 99)
        ax.set_yticks(np.arange(78, 99, 4))
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="lower left", frameon=False, fontsize=6.4, handlelength=1.8)
        fig.tight_layout()
        fig.savefig(DIR / "fig_icera_cv_accuracy_id.png", bbox_inches="tight")
        plt.close(fig)
    print(f"fig_icera_cv_accuracy_id.png ditulis (kontrol {koma(km)} +/- {koma(ks)})")


if __name__ == "__main__":
    n = render_persamaan()
    if SNCS:  # diagram metode memakai fig_icera_method.png yang sudah ada
        print(f"[SELESAI] {n} persamaan (SNCS)")
        sys.exit(0)
    gambar_metode()
    if ID:
        gambar_akurasi_id()
    print(f"[SELESAI] {n} persamaan, {'2 gambar' if ID else '1 diagram'}")
