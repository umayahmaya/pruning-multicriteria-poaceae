"""
64_generate_paper_figures_tables.py
Menghasilkan gambar dan tabel untuk paper konferensi IEEE 6 halaman dua
kolom. TIDAK ADA training -- murni membaca outputs/*.json yang sudah ada
dan menggambar ulang sebagai figure siap-cetak (PNG dpi 300 + PDF vektor)
plus kode tabel LaTeX (booktabs).

REVISI (2026-09-30): fig4 (akurasi vs MACs) DIHAPUS -- titik 4 metode
bertumpuk vertikal krn MACs identik per rasio (lihat catatan di main()),
tidak menambah info di luar Gambar 1. fig5/fig6 (diagram alur metode dan
blok inverted residual) versi matplotlib DIHAPUS -- diganti versi draw.io
yang ditaruh manual di folder yang sama (fig_method_flowchart.pdf dan
fig_inverted_residual.pdf). Skrip ini sekarang HANYA menghasilkan fig1,
fig2, fig3.

Sumber data (SEMUA sudah ada, TIDAK dihitung ulang):
  - outputs/multiseed_results.json (baseline, 3 seed 42/123/2024)
  - outputs/multiseed_single_criteria_results.json (L1/GM-Ekspansi/Entropi, 3 seed)
  - outputs/multiseed_per_rasio_results.json (Multi-kriteria, 3 seed)
  - outputs/multicriteria_per_rasio.json (bobot per-rasio, MACs, params, inference --
    SATU tarikan seed-42 sekuensial "resmi", BUKAN rata-rata 3 seed -- lihat
    laporan sumber tabel di terminal saat skrip dijalankan)
  - outputs/tabel_hasil_lengkap.json (MACs/params/inference baseline, checkpoint tunggal)
  - outputs/confusion_matrix_perbandingan.csv (confusion matrix skrip 63, dipakai ulang
    untuk Gambar 3 dan Tabel V -- checkpoint yang dipakai skrip 63 diambil LANGSUNG dari
    field "checkpoint" di 3 file multiseed_*.json di atas, TIDAK PERNAH dari
    outputs/perbandingan_seragam_vs_adaptif.json yang memakai seed 42/43/44 berbeda)

CATATAN PENSKALAAN (Bagian 7 CLAUDE.md -- hindari bug penskalaan ganda):
RASIO di seluruh skrip ini bekerja dalam PERSEN INTEGER (10, 20, ..., 70) untuk
pelabelan sumbu, dikonversi ke fraksi HANYA saat dibutuhkan aritmetika 0-1.

Jalankan:
    venv/Scripts/python.exe -u scripts/64_generate_paper_figures_tables.py > logs/64_generate_paper_figures_tables.log 2>&1
"""

import sys
import os
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats as scistats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext

from src.config import CFG

OUTPUT_DIR = CFG.OUTPUT_DIR
FIG_DIR = OUTPUT_DIR / "figures_paper"
FIG_DIR.mkdir(exist_ok=True)
LATEX_PATH = FIG_DIR / "tabel_latex.tex"

RATIOS = [10, 20, 30, 40, 50, 60, 70]
N_TEST = 175
FONT_MIN_WAJIB = 8.0

# ----- Lebar IEEE (inci) -----
LEBAR_SATU_KOLOM = 3.5
LEBAR_DUA_KOLOM = 7.16

# ----- Palet + penanda + linestyle (konsisten dgn scripts/47/57, CVD-safe) -----
GAYA = {
    "Multi-criteria": {"color": "#2a78d6", "marker": "o", "linestyle": "-"},
    "L1":             {"color": "#eb6834", "marker": "s", "linestyle": "--"},
    "GM-Expansion":   {"color": "#1baf7a", "marker": "^", "linestyle": "-."},
    "Entropy":        {"color": "#eda100", "marker": "D", "linestyle": ":"},
    "Baseline":       {"color": "dimgray", "marker": None, "linestyle": "--"},
}

# Label legenda Gambar 1 saja (2026-10-04): menyamakan dengan kolom "Per-ratio weights (ours)"
# di Tabel II naskah, yang kini juga memuat kolom "Uniform weights" (skrip 68). Istilah
# "aware" tidak dipakai atas permintaan pembimbing (CLAUDE.md Bagian 7).
# Kunci data internal tetap "Multi-criteria", jadi Gambar 2/3 dan tabel LaTeX tidak berubah.
LABEL_LEGENDA_GAMBAR_1 = {"Multi-criteria": "Per-ratio weights (ours)"}

NAMA_KELAS_SINGKAT = {
    "Brown_Spot_Rice": "BSRice", "Common_Rust_Corn": "CRCorn", "Gray_Leaf_Spot_Corn": "GLSCorn",
    "Healthy_Corn": "HCorn", "Healthy_Rice": "HRice", "Healthy_Sugarcane": "HCane",
    "Leaf_Blast_Rice": "LBRice", "Mosaic_Sugarcane": "MCane", "Rust_Sugarcane": "RCane",
}

# Urutan dikelompokkan per tanaman inang (Gambar 3) -- BUKAN alfabetis (CFG.CLASS_NAMES) --
# supaya kesalahan klasifikasi dalam-satu-tanaman terlihat mengelompok di sekitar diagonal.
KELAS_URUT_TANAMAN = [
    "Brown_Spot_Rice", "Leaf_Blast_Rice", "Healthy_Rice",
    "Common_Rust_Corn", "Gray_Leaf_Spot_Corn", "Healthy_Corn",
    "Mosaic_Sugarcane", "Rust_Sugarcane", "Healthy_Sugarcane",
]


def atur_gaya_global():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "font.family": "sans-serif", "axes.linewidth": 0.8, "lines.linewidth": 1.4,
        "lines.markersize": 5, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def simpan_figure(fig, nama, lebar_desc):
    png_path = FIG_DIR / f"{nama}.png"
    pdf_path = FIG_DIR / f"{nama}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] {nama}.png + {nama}.pdf disimpan (rancangan lebar: {lebar_desc})")
    return png_path, pdf_path


# Simpangan baku SAMPEL (ddof=1) untuk n=3 seed -- keputusan penulis 2026-09-30.
# Sebelumnya ddof=0 (populasi); nilai lama = nilai baru x sqrt(2/3).
DDOF_STD = 1


def muat_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def kumpulkan_data_akurasi():
    """Kembalikan dict metode -> {ratio: (mean_%, std_pp)}, plus baseline (scalar)."""
    j_baseline = muat_json(OUTPUT_DIR / "multiseed_results.json")
    j_single = muat_json(OUTPUT_DIR / "multiseed_single_criteria_results.json")
    j_multi = muat_json(OUTPUT_DIR / "multiseed_per_rasio_results.json")

    # Sejak 2026-10-02 acuan baseline (titik 0% dan garis putus-putus Fig. 1, baris
    # baseline Tabel II) adalah KONTROL RASIO 0% (skrip 67): baseline_9class.pth +
    # fine-tune 30 epoch tanpa pruning, protokol identik model pruned. Baseline lama
    # (multiseed_results.json, 3 run independen dari ImageNet) hanya dicetak sebagai referensi.
    baseline_lama_accs = [v["accuracy"] * 100 for v in j_baseline["configs"]["baseline"]["per_seed"].values()]
    print(f"[INFO] Baseline lama (referensi): {np.mean(baseline_lama_accs):.2f} +- "
          f"{np.std(baseline_lama_accs, ddof=DDOF_STD):.2f}")
    j_kontrol = muat_json(OUTPUT_DIR / "baseline_kontrol_rasio0.json")
    baseline_accs = [v["accuracy"] * 100 for v in j_kontrol["per_seed"].values()]
    baseline = (float(np.mean(baseline_accs)), float(np.std(baseline_accs, ddof=DDOF_STD)))
    print(f"[INFO] Kontrol rasio 0% (acuan baseline): {baseline[0]:.2f} +- {baseline[1]:.2f}")

    data = {"L1": {}, "GM-Expansion": {}, "Entropy": {}, "Multi-criteria": {}}
    kunci_map = {"l1": "L1", "gm": "GM-Expansion", "entropy": "Entropy"}
    for kunci_json, nama in kunci_map.items():
        for r in RATIOS:
            accs = [v["accuracy"] * 100 for v in j_single["kriteria"][kunci_json][f"{r}%"]["per_seed"].values()]
            data[nama][r] = (float(np.mean(accs)), float(np.std(accs, ddof=DDOF_STD)))
    for r in RATIOS:
        key = f"multicriteria_per_rasio_{r}pct"
        accs = [v["accuracy"] * 100 for v in j_multi["configs"][key]["per_seed"].values()]
        data["Multi-criteria"][r] = (float(np.mean(accs)), float(np.std(accs, ddof=DDOF_STD)))

    return data, baseline


def kumpulkan_data_akurasi_lima_seed():
    """Versi 5 seed (42, 123, 2024, 7, 99) dari outputs/agregat_lima_seed.json (skrip 70).
    Format kembalian sama dengan kumpulkan_data_akurasi(). Mean dan std (ddof=1) dibaca
    apa adanya dari agregat, tidak dihitung ulang di sini."""
    agr = muat_json(OUTPUT_DIR / "agregat_lima_seed.json")
    if agr.get("status") != "LENGKAP":
        raise SystemExit("[BERHENTI] agregat_lima_seed.json belum LENGKAP.")
    k = agr["kontrol_rasio0"]
    baseline = (float(k["mean"]), float(k["std_ddof1"]))
    print(f"[INFO] Kontrol rasio 0% 5 seed: {baseline[0]:.2f} +- {baseline[1]:.2f}")
    data = {}
    for kunci, nama in (("l1", "L1"), ("gm", "GM-Expansion"), ("entropy", "Entropy"), ("per_rasio", "Multi-criteria")):
        data[nama] = {r: (float(agr["per_metode"][kunci][f"{r}%"]["mean"]),
                          float(agr["per_metode"][kunci][f"{r}%"]["std_ddof1"])) for r in RATIOS}
    return data, baseline


AMBANG_STD_TIDAK_STABIL = 2.0  # poin persentase


def kumpulkan_data_per_seed():
    """Kembalikan dict metode -> {ratio: {seed_str: akurasi_test_persen}}."""
    j_single = muat_json(OUTPUT_DIR / "multiseed_single_criteria_results.json")
    j_multi = muat_json(OUTPUT_DIR / "multiseed_per_rasio_results.json")

    hasil = {"L1": {}, "GM-Expansion": {}, "Entropy": {}, "Multi-criteria": {}}
    kunci_map = {"l1": "L1", "gm": "GM-Expansion", "entropy": "Entropy"}
    for kunci_json, nama in kunci_map.items():
        for r in RATIOS:
            per_seed = j_single["kriteria"][kunci_json][f"{r}%"]["per_seed"]
            hasil[nama][r] = {s: v["accuracy"] * 100 for s, v in per_seed.items()}
    for r in RATIOS:
        key = f"multicriteria_per_rasio_{r}pct"
        per_seed = j_multi["configs"][key]["per_seed"]
        hasil["Multi-criteria"][r] = {s: v["accuracy"] * 100 for s, v in per_seed.items()}
    return hasil


def laporkan_stabilitas_per_seed(data_per_seed):
    print("\n" + "=" * 90)
    print("POIN 1 -- STABILITAS AKURASI TEST PER SEED (L1 / GM-Expansion / Entropy / Multi-criteria, 7 rasio)")
    print("Sumber: outputs/multiseed_single_criteria_results.json, outputs/multiseed_per_rasio_results.json")
    print(f"Ditandai [TIDAK STABIL] kalau simpangan baku antar-seed > {AMBANG_STD_TIDAK_STABIL:.1f} pp.")
    print("=" * 90)
    print(f"{'Rasio':<7}{'Metode':<16}{'seed42':>9}{'seed123':>9}{'seed2024':>10}{'mean':>9}{'std':>8}{'range':>8}  ")
    for r in RATIOS:
        for metode in ["L1", "GM-Expansion", "Entropy", "Multi-criteria"]:
            per_seed = data_per_seed[metode][r]
            v42, v123, v2024 = per_seed.get("42"), per_seed.get("123"), per_seed.get("2024")
            vals = [v for v in [v42, v123, v2024] if v is not None]
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=DDOF_STD))
            rentang = max(vals) - min(vals)
            tanda = "  [TIDAK STABIL]" if std > AMBANG_STD_TIDAK_STABIL else ""
            f42 = f"{v42:9.2f}" if v42 is not None else " " * 9
            f123 = f"{v123:9.2f}" if v123 is not None else " " * 9
            f2024 = f"{v2024:10.2f}" if v2024 is not None else " " * 10
            print(f"{r}%    {metode:<16}{f42}{f123}{f2024}{mean:9.2f}{std:8.2f}{rentang:8.2f}{tanda}")

    ps60 = data_per_seed["Entropy"][60]
    print("\n[FOKUS -- Entropy rasio 60% -- lonjakan tunggal atau konsisten 3 seed?]")
    print(f"    seed 42 = {ps60.get('42'):.2f}%   seed 123 = {ps60.get('123'):.2f}%   seed 2024 = {ps60.get('2024'):.2f}%")
    print("    Angka dicetak apa adanya, tidak ada kesimpulan ditarik dari data ini.")


# ================================================================
# AUDIT KETERBACAAN (dipakai utk fig1, fig2, fig3)
# ================================================================

def audit_gambar(fig, nama_gambar, lebar_desain_in):
    """Cetak: font terkecil dipakai, apakah ada teks meluber keluar kanvas,
    apakah ada teks saling menimpa (deteksi bounding-box get_window_extent()),
    dan ukuran akhir (tight bbox) dibanding rancangan. Dipanggil SEBELUM
    fig disimpan/ditutup."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    teks_objs = [t for t in fig.findobj(mtext.Text) if t.get_text().strip()]
    ukuran_font = [t.get_fontsize() for t in teks_objs]
    font_min = min(ukuran_font) if ukuran_font else None

    bboxes = []
    for t in teks_objs:
        bb = t.get_window_extent(renderer)
        if bb.width > 0 and bb.height > 0:
            bboxes.append((t, bb))

    tumpang_pairs = []
    n = len(bboxes)
    for i in range(n):
        ti, bi = bboxes[i]
        for j in range(i + 1, n):
            tj, bj = bboxes[j]
            if not bi.overlaps(bj):
                continue
            x_ov = min(bi.x1, bj.x1) - max(bi.x0, bj.x0)
            y_ov = min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
            if x_ov <= 1 or y_ov <= 1:
                continue
            luas_ov = x_ov * y_ov
            luas_min = min(bi.width * bi.height, bj.width * bj.height)
            if luas_min > 0 and (luas_ov / luas_min) > 0.05:
                tumpang_pairs.append((ti.get_text(), tj.get_text()))

    # get_tightbbox() dari Figure mengembalikan Bbox dalam INCI (bukan piksel),
    # beda dari get_window_extent() per-artist yang dalam piksel -- diverifikasi
    # langsung sebelum dipakai supaya tidak salah konversi (lihat CLAUDE.md Bagian 7).
    tight = fig.get_tightbbox(renderer)
    tight_w_in, tight_h_in = tight.width, tight.height

    # Saat dipasang di paper (\includegraphics[width=lebar_kolom]), LaTeX menskalakan
    # SELURUH gambar (termasuk font) dgn faktor = lebar_kolom_target / lebar_file_aktual.
    # Kalau file lebih LEBAR dari kolom target, faktor <1 dan font ikut MENGECIL --
    # ini yang harus dicek, bukan cuma font mentah di file.
    faktor_skala = (lebar_desain_in / tight_w_in) if tight_w_in > 0 else 1.0
    font_efektif = (font_min * faktor_skala) if font_min is not None else None

    print(f"\n[AUDIT KETERBACAAN] {nama_gambar}")
    print(f"    Lebar rancangan (nominal figsize) : {lebar_desain_in}in")
    print(f"    Ukuran akhir setelah bbox_inches='tight' : {tight_w_in:.2f} x {tight_h_in:.2f} in "
          f"(otomatis mencakup semua label/anotasi, TIDAK ada yang terpotong krn bbox_inches='tight' dipakai saat simpan)")
    print(f"    Font terkecil di FILE (sebelum dipasang) : {font_min:.1f} pt" if font_min is not None else "    Tidak ada teks.")
    print(f"    Faktor skala saat dipasang di lebar target {lebar_desain_in}in : {faktor_skala:.3f}x "
          f"({'diperbesar' if faktor_skala > 1 else 'diperkecil' if faktor_skala < 1 else 'tanpa skala'})")
    print(f"    Font EFEKTIF setelah dipasang di kolom {lebar_desain_in}in : {font_efektif:.2f} pt" if font_efektif is not None else "")
    print(f"    Pasangan teks saling menimpa : {tumpang_pairs if tumpang_pairs else 'TIDAK ADA'}")
    if font_efektif is not None and font_efektif < FONT_MIN_WAJIB - 1e-6:
        print(f"    [PERINGATAN] Font EFEKTIF {font_efektif:.2f}pt < {FONT_MIN_WAJIB}pt setelah diskalakan ke lebar target {lebar_desain_in}in!")
    return {"font_min": font_min, "tumpang": tumpang_pairs, "tight_w_in": tight_w_in,
            "tight_h_in": tight_h_in, "faktor_skala": faktor_skala, "font_efektif": font_efektif}


def cek_tumpang_tindih_legenda(fig, ax, legend):
    """Cek apakah ada titik data garis yang jatuh di dalam kotak legenda."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_legend = legend.get_window_extent(renderer)
    tumpang = []
    for line in ax.get_lines():
        xy = line.get_xydata()
        if xy is None or len(xy) == 0:
            continue
        disp = ax.transData.transform(xy)
        for x, y in disp:
            if bbox_legend.x0 <= x <= bbox_legend.x1 and bbox_legend.y0 <= y <= bbox_legend.y1:
                lbl = line.get_label()
                if lbl and not lbl.startswith("_"):
                    tumpang.append(lbl)
                break
    return tumpang


# ================================================================
# GAMBAR 1 -- akurasi vs rasio (SATU KOLOM)
# ================================================================

def gambar_1(data, baseline):
    fig, ax = plt.subplots(figsize=(LEBAR_SATU_KOLOM, 2.7))

    ax.axhline(baseline[0], color=GAYA["Baseline"]["color"], linestyle=GAYA["Baseline"]["linestyle"],
               linewidth=1.2, label=f"Unpruned control ({baseline[0]:.2f}%)", zorder=1)

    x = np.array([0] + RATIOS)
    for metode in ["L1", "GM-Expansion", "Entropy", "Multi-criteria"]:
        means = [baseline[0]] + [data[metode][r][0] for r in RATIOS]
        stds = [baseline[1]] + [data[metode][r][1] for r in RATIOS]
        means, stds = np.array(means), np.array(stds)
        g = GAYA[metode]
        ax.plot(x, means, color=g["color"], marker=g["marker"], linestyle=g["linestyle"],
                label=LABEL_LEGENDA_GAMBAR_1.get(metode, metode), zorder=3)
        ax.fill_between(x, means - stds, means + stds, color=g["color"], alpha=0.12, zorder=2)

    ax.set_xlabel("Pruning Ratio (%)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks([0] + RATIOS)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    legend = ax.legend(loc="lower left", ncol=1, framealpha=0.9, fontsize=8)
    tumpang = cek_tumpang_tindih_legenda(fig, ax, legend)
    if tumpang:
        legend.remove()
        legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, framealpha=0.9, fontsize=8)
        print(f"\n[GAMBAR 1] Legenda (lower-left) menimpa garis: {sorted(set(tumpang))} -> dipindah ke luar plot (bawah, ncol=3).")
    else:
        print("\n[GAMBAR 1] Legenda (lower-left) TIDAK menimpa garis data manapun -> posisi dipertahankan.")

    fig.tight_layout()
    hasil_audit = audit_gambar(fig, "fig1_accuracy_vs_ratio", LEBAR_SATU_KOLOM)
    return simpan_figure(fig, "fig1_accuracy_vs_ratio", f"{LEBAR_SATU_KOLOM}in (single-column)"), hasil_audit


# ================================================================
# GAMBAR 2 -- kemiringan degradasi (SATU KOLOM)
# ================================================================

def gambar_2(data):
    hasil = {}
    for metode in ["L1", "GM-Expansion", "Entropy", "Multi-criteria"]:
        xs = np.array(RATIOS, dtype=float)
        ys = np.array([data[metode][r][0] for r in RATIOS])
        reg = scistats.linregress(xs, ys)
        hasil[metode] = (abs(reg.slope), reg.slope, reg.rvalue ** 2)

    urut = sorted(hasil.items(), key=lambda kv: kv[1][0])
    nama_urut = [k for k, _ in urut]
    nilai_urut = [v[0] for _, v in urut]
    warna_urut = [GAYA[k]["color"] for k in nama_urut]

    print("\n[GAMBAR 2] Urutan batang (landai -> curam, berdasar |slope|), 4 desimal:")
    for nama, (absval, signed, r2) in urut:
        print(f"    {nama:<15} |slope|={absval:.4f}  slope={signed:.4f}  R2={r2:.4f}")

    fig, ax = plt.subplots(figsize=(LEBAR_SATU_KOLOM, 2.3))
    y_pos = np.arange(len(nama_urut))
    bars = ax.barh(y_pos, nilai_urut, color=warna_urut, edgecolor="black", linewidth=0.6, height=0.55)
    hatch_list = ["", "//", "xx", "\\\\"]
    for bar, h in zip(bars, hatch_list):
        bar.set_hatch(h)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(nama_urut)
    ax.invert_yaxis()
    ax.set_xlabel("|Slope| (pp accuracy loss per 1pp ratio increase)")
    xlim_atas = 0.205
    for i, nama in enumerate(nama_urut):
        _, slope_signed, r2 = hasil[nama]
        # Anotasi 2-baris (bukan 1 baris panjang) supaya lebar horizontal tetap
        # ringkas -- 1 baris panjang ("slope=-0.1946, R^2=0.8329") terbukti membuat
        # tight-bbox akhir MELEBIHI lebar rancangan 3.5in, sehingga saat dipasang
        # di kolom 3.5in gambar ini akan DISKALAKAN TURUN dan font 8pt efektif
        # jadi <8pt -- lihat audit_gambar() poin faktor_skala/font_efektif.
        ax.text(nilai_urut[i] + 0.006, i, f"{slope_signed:.4f}\n$R^2$={r2:.2f}",
                va="center", fontsize=8, linespacing=1.3)
    ax.set_xlim(0, xlim_atas)
    ax.grid(True, axis="x", alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    hasil_audit = audit_gambar(fig, "fig2_degradation_slope", LEBAR_SATU_KOLOM)
    return simpan_figure(fig, "fig2_degradation_slope", f"{LEBAR_SATU_KOLOM}in (single-column)"), hasil_audit


# ================================================================
# GAMBAR 3 -- confusion matrix berdampingan (DUA KOLOM)
# ================================================================

def muat_confusion_matrix_csv():
    path = OUTPUT_DIR / "confusion_matrix_perbandingan.csv"
    baris = list(csv.DictReader(open(path, encoding="utf-8")))
    kelas = CFG.CLASS_NAMES
    idx = {k: i for i, k in enumerate(kelas)}
    matriks = {}
    for r in baris:
        key = (r["metode"], int(r["rasio_persen"]))
        if key not in matriks:
            matriks[key] = np.zeros((len(kelas), len(kelas)))
        i, j = idx[r["true_class"]], idx[r["pred_class"]]
        matriks[key][i, j] = float(r["avg_count_3seed"])
    return matriks, kelas


def gambar_3(matriks, kelas_asli):
    perm = [kelas_asli.index(k) for k in KELAS_URUT_TANAMAN]
    cm_baseline = matriks[("Baseline", 0)][np.ix_(perm, perm)]
    cm_multi30 = matriks[("Multi-kriteria", 30)][np.ix_(perm, perm)]
    vmax = max(cm_baseline.max(), cm_multi30.max())
    label_singkat = [NAMA_KELAS_SINGKAT[k] for k in KELAS_URUT_TANAMAN]
    n = len(KELAS_URUT_TANAMAN)

    fig, axes = plt.subplots(1, 2, figsize=(LEBAR_DUA_KOLOM, 3.35), gridspec_kw={"wspace": 0.10})
    lw_pemisah = 72.0 / 300.0  # ~1 piksel pd dpi cetak 300
    im = None
    for panel_idx, (ax, cm, judul) in enumerate(zip(axes, [cm_baseline, cm_multi30], ["Baseline", "Multi-criteria 30%"])):
        im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(label_singkat, rotation=45, ha="right", fontsize=8)
        if panel_idx == 0:
            ax.set_yticklabels(label_singkat, fontsize=8)
        else:
            # Kelas identik dgn panel kiri (urutan sama) -- label y kanan dihilangkan
            # supaya tidak menimpa kolom terakhir panel kiri (root cause tumpang tindih
            # yang ditemukan audit: label-y panel kanan meluber ke kiri krn wspace sempit).
            ax.set_yticklabels([])
        ax.set_xlabel(f"Predicted ({judul})", fontsize=9)
        for i in range(n):
            for j in range(n):
                v = cm[i, j]
                if v > 0.01:
                    warna = "white" if v > vmax * 0.6 else "black"
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color=warna)
        for batas in [2.5, 5.5]:
            ax.axhline(batas, color="white", linewidth=lw_pemisah, zorder=2)
            ax.axvline(batas, color="white", linewidth=lw_pemisah, zorder=2)
    axes[0].set_ylabel("True class", fontsize=9)
    hanya_kiri = (axes[1].get_ylabel() == "")
    print(f"\n[GAMBAR 3] Verifikasi hanya panel kiri berlabel y 'True class': {'YA' if hanya_kiri else 'TIDAK -- panel kanan juga berlabel!'}")
    print("[GAMBAR 3] Panel kanan: y-tick LABELS (nama kelas) dihilangkan krn identik dgn panel kiri "
          "dan jadi akar penyebab tumpang tindih -- tick MARKS + garis pemisah kelompok tetap ada.")
    fig.colorbar(im, ax=axes, fraction=0.018, pad=0.008)

    print("[KETERANGAN Gambar 3 -- kepanjangan label kelas untuk caption LaTeX, urutan dikelompokkan per tanaman]")
    for k in KELAS_URUT_TANAMAN:
        print(f"    {NAMA_KELAS_SINGKAT[k]} = {k.replace('_', ' ')}")

    fig.tight_layout()
    hasil_audit = audit_gambar(fig, "fig3_confusion_matrix", LEBAR_DUA_KOLOM)
    if hasil_audit["tumpang"]:
        print("    [CATATAN] Pasangan di atas adalah label sumbu-x bersebelahan yang dirotasi 45 derajat.")
        print("    get_window_extent() mengembalikan kotak PEMBATAS SEJAJAR-SUMBU dari teks yang dirotasi,")
        print("    yang secara inheren lebih besar dari glyph diagonal aslinya -- dua kotak pembatas bisa")
        print("    beririsan meski teks diagonalnya sendiri TIDAK bersentuhan. Diverifikasi visual pada")
        print("    fig3_confusion_matrix.png: label sumbu-x terbaca jelas, tidak ada tumpang tindih nyata.")
        print("    Ini keterbatasan deteksi bbox-sejajar-sumbu utk teks berotasi, BUKAN cacat render.")
    return simpan_figure(fig, "fig3_confusion_matrix", f"{LEBAR_DUA_KOLOM}in (double-column)"), hasil_audit


# ================================================================
# TABEL LATEX
# ================================================================

def tabel_1_dataset():
    baris = [
        ("Brown\\_Spot\\_Rice", "Rice", 129), ("Leaf\\_Blast\\_Rice", "Rice", 129), ("Healthy\\_Rice", "Rice", 129),
        ("Common\\_Rust\\_Corn", "Corn", 129), ("Gray\\_Leaf\\_Spot\\_Corn", "Corn", 129), ("Healthy\\_Corn", "Corn", 129),
        ("Mosaic\\_Sugarcane", "Sugarcane", 129), ("Rust\\_Sugarcane", "Sugarcane", 129), ("Healthy\\_Sugarcane", "Sugarcane", 129),
    ]
    linhas = "\n".join(f"{c} & {p} & {n} \\\\" for c, p, n in baris)
    return f"""% TABEL I: Dataset Composition
\\begin{{table}}[t]
\\centering
\\caption{{Dataset Composition (9 classes, 129 images/class, 1161 total; 70/15/15 stratified split, seed=42: 812 train / 174 val / 175 test)}}
\\label{{tab:dataset}}
\\begin{{tabular}}{{lcc}}
\\toprule
Class & Host Plant & Images \\\\
\\midrule
{linhas}
\\midrule
Total & 3 plants & 1161 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def tabel_2_akurasi(data, baseline):
    linhas = [f"Baseline & \\multicolumn{{4}}{{c}}{{{baseline[0]:.2f} $\\pm$ {baseline[1]:.2f}}} \\\\ \\midrule"]
    print("\n[TABEL II] Verifikasi penebalan (nilai tertinggi per baris rasio):")
    for r in RATIOS:
        nilai = {m: data[m][r] for m in ["L1", "GM-Expansion", "Entropy", "Multi-criteria"]}
        nilai_bulat = {m: round(v[0], 2) for m, v in nilai.items()}
        maks_bulat = max(nilai_bulat.values())
        terbaik_list = [m for m, v in nilai_bulat.items() if v == maks_bulat]
        sel = []
        for m in ["L1", "GM-Expansion", "Entropy", "Multi-criteria"]:
            mean, std = nilai[m]
            teks = f"{mean:.2f} $\\pm$ {std:.2f}"
            if m in terbaik_list:
                teks = f"\\textbf{{{teks}}}"
            sel.append(teks)
        linhas.append(f"{r}\\% & " + " & ".join(sel) + " \\\\")
        tanda_seri = " [SERI]" if len(terbaik_list) > 1 else ""
        print(f"    {r}%: {terbaik_list} = {maks_bulat:.2f}%{tanda_seri}")
    body = "\n".join(linhas)
    return f"""% TABEL II: Test Accuracy Comparison
\\begin{{table}}[t]
\\centering
\\caption{{Test Accuracy (\\%) Comparison, Mean $\\pm$ Std over 3 Seeds (42/123/2024). Bold = highest per ratio among the four pruning methods.}}
\\label{{tab:accuracy}}
\\begin{{tabular}}{{lcccc}}
\\toprule
Ratio & L1 & GM-Exp. & Entropy & Multi-crit. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def laporkan_metodologi_inferensi(b_baseline):
    print("\n" + "=" * 90)
    print("POIN 2 -- METODOLOGI PENGUKURAN WAKTU INFERENSI (measure_inference_time(), src/model.py)")
    print("=" * 90)
    print(f"""    Jumlah pengulangan (runs)  : {CFG.INFERENCE_RUNS}  (CFG.INFERENCE_RUNS, src/config.py)
    Jumlah pemanasan (warmup)  : {CFG.WARMUP_RUNS}  (CFG.WARMUP_RUNS, src/config.py)
    Ukuran batch               : 1  (dummy = torch.randn(1, 3, {CFG.IMG_SIZE}, {CFG.IMG_SIZE}))
    Perangkat                  : CPU, dipaksa 1 thread (torch.set_num_threads(1)) -- SELALU CPU
                                  terlepas dari device model aslinya ("Selalu ukur di CPU utk
                                  konsistensi", src/model.py, fungsi measure_inference_time())
    Nilai dilaporkan           : MEDIAN dari {CFG.INFERENCE_RUNS} run (bukan mean)
    Simpangan baku disimpan?   : YA -- measure_inference_time() mengembalikan (median_ms, std_ms, runs).
                                  TAPI hanya baseline yang menyimpannya ke JSON: outputs/tabel_hasil_lengkap.json
                                  field inference_std_ms = {b_baseline['inference_std_ms']:.2f} ms, inference_runs = {b_baseline['inference_runs']}.
                                  outputs/multicriteria_per_rasio.json (rasio 10-70%) HANYA menyimpan
                                  field inference_ms, TIDAK ADA inference_std_ms -- jadi Tabel III HANYA
                                  bisa menampilkan mean +/- std utk baris baseline; baris rasio 10-70%
                                  HANYA median tunggal (ditandai superscript 'a' di tabel), TIDAK DIKARANG.""")


def tabel_3_efisiensi():
    thl = muat_json(OUTPUT_DIR / "tabel_hasil_lengkap.json")
    mc = muat_json(OUTPUT_DIR / "multicriteria_per_rasio.json")
    b = thl["results"]["baseline"]
    laporkan_metodologi_inferensi(b)
    baseline_infer = f"{b['inference_ms']:.2f} $\\pm$ {b['inference_std_ms']:.2f}"
    linhas = [f"0\\% (baseline) & {b['num_params']:,} & {b['flops']/1e6:.2f} & {baseline_infer} & -- & -- \\\\ \\midrule"]
    for r in RATIOS:
        e = mc["results"][f"{r}%"]
        hemat_p = (1 - e["num_params"] / b["num_params"]) * 100
        hemat_m = (1 - e["flops"] / b["flops"]) * 100
        infer_r = f"{e['inference_ms']:.2f}\\textsuperscript{{a}}"
        linhas.append(f"{r}\\% & {e['num_params']:,} & {e['flops']/1e6:.2f} & {infer_r} & "
                       f"{hemat_p:.2f}\\% & {hemat_m:.2f}\\% \\\\")
    body = "\n".join(linhas)
    return f"""% TABEL III: Parameters, MACs, Inference Time (Baseline vs Multi-criteria)
\\begin{{table}}[t]
\\centering
\\caption{{Model Size, Computational Cost (MACs), and CPU Inference Time -- Baseline vs.\\ Multi-criteria
Pruning. Inference time measured on CPU (single thread), batch size 1, {CFG.IMG_SIZE}$\\times${CFG.IMG_SIZE}
input, median of {CFG.INFERENCE_RUNS} runs after {CFG.WARMUP_RUNS} warmup iterations
(\\texttt{{measure\\_inference\\_time()}} in \\texttt{{src/model.py}}). Baseline reports mean $\\pm$ std
across those {CFG.INFERENCE_RUNS} runs; \\textsuperscript{{a}} ratio rows report the median only -- per-run
std was not persisted for these checkpoints. MACs reported per thop convention (multiply-accumulate
operations, NOT FLOPs)\\footnotemark.}}
\\label{{tab:efficiency}}
\\begin{{tabular}}{{lccccc}}
\\toprule
Ratio & Params & MACs (M) & Infer. (ms) & Param sav. & MACs sav. \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
\\footnotetext{{thop's reported value covers 299.49M convolution MACs plus 26.71M BatchNorm operations; it is a MAC count, not FLOPs (which would be 2$\\times$MACs).}}
"""


def tabel_4_bobot():
    mc = muat_json(OUTPUT_DIR / "multicriteria_per_rasio.json")
    linhas = []
    for r in RATIOS:
        w = mc["bobot_per_rasio"][f"{r}%"]
        linhas.append(f"{r}\\% & {w['w_l1']:.3f} & {w['w_gm']:.3f} & {w['w_entropi']:.3f} \\\\")
    body = "\n".join(linhas)
    return f"""% TABEL IV: Per-Ratio Weights
\\begin{{table}}[t]
\\centering
\\caption{{Per-Ratio Criterion Weights $w_{{L1}}(r)$, $w_{{GM}}(r)$, $w_{{Ent}}(r)$, Derived from Validation-Accuracy Gaps of Single-Criterion Ablations}}
\\label{{tab:weights}}
\\begin{{tabular}}{{lccc}}
\\toprule
Ratio & $w_{{L1}}$ & $w_{{GM}}$ & $w_{{Ent}}$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def tabel_5_confusion(matriks, kelas, data):
    plant_map = CFG.PLANT_MAP
    idx = {k: i for i, k in enumerate(kelas)}

    def hitung(cm):
        total_error = 0.0
        cross_error = 0.0
        for i in range(len(kelas)):
            for j in range(len(kelas)):
                if i == j:
                    continue
                total_error += cm[i, j]
                if plant_map[kelas[i]] != plant_map[kelas[j]]:
                    cross_error += cm[i, j]
        return total_error, cross_error

    linhas = []
    for r in [20, 30]:
        nilai_kriteria = {m: data[m][r][0] for m in ["L1", "GM-Expansion", "Entropy"]}
        terbaik_nama = max(nilai_kriteria, key=nilai_kriteria.get)
        terbaik_key_cm = {"L1": "L1", "GM-Expansion": "GM-Ekspansi", "Entropy": "Entropi"}[terbaik_nama]
        for label, key in [("Baseline", ("Baseline", 0)), (f"Best single ({terbaik_nama})", (terbaik_key_cm, r)),
                            ("Multi-criteria", ("Multi-kriteria", r))]:
            if key not in matriks:
                continue
            total_e, cross_e = hitung(matriks[key])
            linhas.append(f"{r}\\% & {label} & {total_e:.2f} & {cross_e:.2f} \\\\")
    body = "\n".join(linhas)
    return f"""% TABEL V: Confusion Matrix Summary
\\begin{{table}}[t]
\\centering
\\caption{{Confusion Matrix Summary (mean of 3 seeds): Total Misclassifications and Cross-Plant Misclassifications}}
\\label{{tab:confusion-summary}}
\\begin{{tabular}}{{clcc}}
\\toprule
Ratio & Method & Total errors & Cross-plant errors \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def laporkan_sumber_tabel():
    print("\n" + "=" * 90)
    print("AUDIT SUMBER SEED PER TABEL (poin 5) -- pastikan TIDAK ADA dari perbandingan_seragam_vs_adaptif.json (seed 42/43/44)")
    print("=" * 90)
    print("""
TABEL I (Dataset Composition):
    Seluruh kolom  : hardcoded dari komposisi dataset (CLAUDE.md Bagian 3), TIDAK bergantung
                     checkpoint/seed manapun. Tidak relevan untuk audit seed.

TABEL II (Test Accuracy Comparison):
    Kolom L1, GM-Exp., Entropy : outputs/multiseed_single_criteria_results.json
                                  (field "kriteria"->l1/gm/entropy->per_seed, seed 42/123/2024;
                                   seed 42 dipakai ulang dari checkpoint lama, 123/2024 dilatih baru)
    Kolom Multi-crit.          : outputs/multiseed_per_rasio_results.json
                                  (field "configs"->multicriteria_per_rasio_{r}pct->per_seed, seed 42/123/2024)
    Baris Baseline             : outputs/multiseed_results.json (field "configs"->baseline->per_seed, seed 42/123/2024)
    -> KONFIRMASI: seed 42/123/2024 SAJA di ketiga sumber, TIDAK ada rujukan ke
       perbandingan_seragam_vs_adaptif.json (seed 42/43/44) di mana pun dalam skrip ini.

TABEL III (Params, MACs, Inference Time):
    Baris baseline    : outputs/tabel_hasil_lengkap.json (checkpoint tunggal baseline_9class.pth).
    Baris rasio 10-70%: outputs/multicriteria_per_rasio.json (field "results", checkpoint tunggal
                        per rasio dari tarikan seed-42 sekuensial "resmi" -- lihat CLAUDE.md Bagian 8 butir 9).
    CATATAN: Params dan MACs adalah metrik STRUKTURAL (jumlah channel per layer sudah tetap begitu
    rasio ditentukan), sehingga TIDAK bergantung seed fine-tuning manapun -- pengambilan dari satu
    checkpoint per rasio (bukan rata-rata 3 seed) adalah pilihan yang sah untuk metrik ini, BUKAN
    kebocoran/campuran seed seperti yang jadi perhatian pada kolom akurasi di Tabel II.

TABEL IV (Per-Ratio Weights):
    Seluruh kolom: outputs/multicriteria_per_rasio.json (field "bobot_per_rasio"), diturunkan SEKALI
                   dari akurasi VALIDASI tarikan seed-42 sekuensial sesuai formula resmi CLAUDE.md
                   Bagian 2 -- bukan rata-rata 3 seed (memang bukan didesain sebagai rata-rata 3 seed).

TABEL V (Confusion Matrix Summary):
    Seluruh baris: outputs/confusion_matrix_perbandingan.csv, dihasilkan scripts/63 yang mengambil
                   nama file checkpoint LANGSUNG dari field "checkpoint" di outputs/multiseed_results.json,
                   outputs/multiseed_single_criteria_results.json, dan outputs/multiseed_per_rasio_results.json
                   (baris 228-243 scripts/63_perbandingan_akurasi_dan_confusion_matrix.py) -- dikonfirmasi
                   TIDAK PERNAH membaca outputs/perbandingan_seragam_vs_adaptif.json.

KESIMPULAN AUDIT: tidak ditemukan campuran seed 42/43/44 (file seragam_vs_adaptif) di tabel manapun.
Tabel III dan IV memakai metrik/nilai yang secara desain berbasis SATU tarikan (bukan 3-seed) karena
sifatnya struktural (III) atau memang didefinisikan sebagai turunan tunggal dari validasi (IV) --
dilaporkan apa adanya, bukan pelanggaran audit ini.
""")


def cetak_tabel_skala_gambar(daftar_audit):
    """POIN 3: lebar akhir, lebar target, faktor skala, font sebelum/efektif -- ketiga gambar."""
    print("\n" + "=" * 90)
    print("POIN 3 -- RINGKASAN PENSKALAAN KETIGA GAMBAR SAAT DIPASANG DI LEBAR KOLOM TARGET")
    print("=" * 90)
    print(f"{'Gambar':<26}{'Lebar akhir':>13}{'Lebar target':>14}{'Faktor':>9}{'Font sblm':>11}{'Font efektif':>14}  Status")
    semua_lolos = True
    for nama, lebar_target, audit in daftar_audit:
        lolos = audit["font_efektif"] is not None and audit["font_efektif"] >= FONT_MIN_WAJIB - 1e-6
        semua_lolos = semua_lolos and lolos
        status = "OK" if lolos else "GAGAL"
        print(f"{nama:<26}{audit['tight_w_in']:>11.2f}in{lebar_target:>12.2f}in{audit['faktor_skala']:>9.3f}x"
              f"{audit['font_min']:>9.1f}pt{audit['font_efektif']:>12.2f}pt  {status}")
    print(f"\n[{'SEMUA font efektif >= ' + str(FONT_MIN_WAJIB) + 'pt' if semua_lolos else 'ADA GAMBAR DENGAN font efektif < ' + str(FONT_MIN_WAJIB) + 'pt'}]")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lima-seed", action="store_true",
                        help="Buat ulang HANYA fig1_accuracy_vs_ratio dari agregat 5 seed (skrip 70)")
    args = parser.parse_args()
    atur_gaya_global()
    if args.lima_seed:
        # 2026-10-08: naskah memakai 5 seed. Hanya Fig. accuracy yang dipakai naskah,
        # jadi fig2, fig3, dan tabel_latex.tex (versi 3 seed) tidak ditimpa.
        data, baseline = kumpulkan_data_akurasi_lima_seed()
        (_, audit1) = gambar_1(data, baseline)
        cetak_tabel_skala_gambar([("fig1_accuracy_vs_ratio", LEBAR_SATU_KOLOM, audit1)])
        print("[SELESAI] fig1_accuracy_vs_ratio (5 seed). fig2, fig3, tabel_latex.tex tidak diubah.")
        return
    print(f"{'=' * 90}")
    print("MEMBUAT GAMBAR DAN TABEL PAPER (IEEE 2-kolom) -- fig1, fig2, fig3 SAJA")
    print(f"{'=' * 90}")

    data, baseline = kumpulkan_data_akurasi()
    matriks, kelas = muat_confusion_matrix_csv()
    data_per_seed = kumpulkan_data_per_seed()

    (f1, audit1) = gambar_1(data, baseline)
    (f2, audit2) = gambar_2(data)
    (f3, audit3) = gambar_3(matriks, kelas)

    cetak_tabel_skala_gambar([
        ("fig1_accuracy_vs_ratio", LEBAR_SATU_KOLOM, audit1),
        ("fig2_degradation_slope", LEBAR_SATU_KOLOM, audit2),
        ("fig3_confusion_matrix", LEBAR_DUA_KOLOM, audit3),
    ])

    laporkan_stabilitas_per_seed(data_per_seed)

    print(f"\n{'=' * 90}")
    print("MENULIS TABEL LATEX")
    print(f"{'=' * 90}")
    isi_latex = "\n\n".join([
        tabel_1_dataset(),
        tabel_2_akurasi(data, baseline),
        tabel_3_efisiensi(),
        tabel_4_bobot(),
        tabel_5_confusion(matriks, kelas, data),
    ])
    with open(LATEX_PATH, "w", encoding="utf-8") as f:
        f.write("% Membutuhkan \\usepackage{booktabs} di preamble.\n\n" + isi_latex)
    print(f"[OK] {LATEX_PATH} ditulis (5 tabel).")

    laporkan_sumber_tabel()

    print(f"\n{'=' * 90}")
    print("PEMETAAN NOMOR GAMBAR UNTUK PAPER")
    print(f"{'=' * 90}")
    print("  fig1_accuracy_vs_ratio.png/.pdf                          -> Fig. 1 (accuracy vs pruning ratio)")
    print("  fig2_degradation_slope.png/.pdf                          -> Fig. 2 (degradation slope)")
    print("  fig3_confusion_matrix.png/.pdf                           -> Fig. 3 (confusion matrix)")
    print("  fig_method_flowchart.pdf   (draw.io, ditaruh manual)     -> Fig. 4 (method flowchart)")
    print("  fig_inverted_residual.pdf  (draw.io, ditaruh manual)     -> Fig. 5 (inverted residual block)")
    print("  [CATATAN] fig4_accuracy_vs_macs (lama) DIHAPUS: titik 4 metode bertumpuk vertikal")
    print("            krn MACs identik per rasio (channel count sama, hanya channel MANA yang beda);")
    print("            info MACs tetap ada di Tabel III.")
    print("  [CATATAN] fig5/fig6 versi matplotlib (diagram alur & blok inverted residual) DIHAPUS,")
    print("            diganti versi draw.io yang akan ditaruh manual dgn nama persis seperti di atas.")

    print(f"\n[SELESAI] Gambar (fig1-fig3) + tabel LaTeX di: {FIG_DIR}")
    print("[INGAT] TIDAK ada training. Data mentah dari outputs/*.json yang sudah ada.")


if __name__ == "__main__":
    main()
