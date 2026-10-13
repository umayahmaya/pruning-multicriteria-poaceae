"""
61_perbandingan_pada_macs_setara.py
Lanjutan skrip 60 -- TIDAK ADA training di skrip ini. Murni analisis/interpolasi
di atas data yang SUDAH ADA, karena perbandingan SERAGAM vs ADAPTIF pada jumlah
CHANNEL yang setara (skrip 60) ternyata tidak adil dari sisi beban komputasi:
ADAPTIF selalu punya MACs lebih besar pada rasio channel yang sama (selisih
membesar dari 2,18 juta di 10% sampai 28,12 juta di 50%), karena ADAPTIF
cenderung melindungi layer awal (peta fitur besar, sensitif) dan memangkas
lebih banyak di layer dalam (peta fitur kecil, MACs/channel rendah).

Skrip ini membandingkan kedua konfigurasi pada beban komputasi (MACs, lalu
jumlah parameter sebagai pemeriksaan kedua) yang SETARA, bukan pada jumlah
channel yang setara -- lewat interpolasi linier di kurva SERAGAM (7 rasio +
baseline), BUKAN pengukuran baru.

TAHAP A -- Pemetaan titik yang sudah ada
    SERAGAM 10-50%: outputs/perbandingan_seragam_vs_adaptif.json (skrip 60).
    SERAGAM 60-70%: outputs/multicriteria_per_rasio.json (MACs/params) +
    outputs/multiseed_per_rasio_results.json (akurasi test 3-seed) --
    diverifikasi SAMA PERSIS formulanya dengan SERAGAM skrip 60 (min-maks
    per layer, bobot per-rasio identik), jadi ini PENGUKURAN ASLI, bukan
    diasumsikan. Baseline (0%) diikutkan sebagai titik SERAGAM juga, dari
    outputs/multiseed_results.json + outputs/tabel_flops_per_rasio.csv.
    ADAPTIF 10-50%: outputs/perbandingan_seragam_vs_adaptif.json.

TAHAP B -- Kurva akurasi vs MACs (dan vs params sebagai pemeriksaan kedua)
    Untuk tiap titik ADAPTIF, cari 2 titik SERAGAM yang MENGAPIT MACs-nya
    (satu di atas, satu di bawah) dari 8 titik SERAGAM (baseline + 7 rasio),
    lalu interpolasi linier akurasi test SERAGAM pada MACs itu. Kalau MACs
    ADAPTIF dalam jarak relatif < 0,1% dari SATU titik SERAGAM, dipakai
    LANGSUNG (ditandai "pengukuran", bukan interpolasi) -- ambang ini dipilih
    sendiri karena user tidak menetapkan angka pasti, didokumentasikan
    eksplisit di sini. Kalau MACs ADAPTIF di LUAR rentang 8 titik SERAGAM
    (ekstrapolasi), dilaporkan sebagai "di luar rentang" -- TIDAK
    diekstrapolasi (user hanya minta interpolasi antar titik yang mengapit).

TAHAP C -- Rasio SERAGAM yang setara MACs
    Interpolasi BALIK: dari MACs ADAPTIF, cari rasio SERAGAM (bukan cuma
    akurasinya) yang akan menghasilkan MACs sama, lewat interpolasi linier
    pada pasangan (rasio, MACs) SERAGAM yang mengapit.

TAHAP D -- Titik yang perlu diukur langsung (TIDAK dijalankan)
    Daftar rasio SERAGAM hasil Tahap C (dibulatkan 1 desimal) yang BUKAN
    salah satu dari 8 titik yang sudah diukur -- daftar saja, TIDAK
    dijalankan. Estimasi waktu memakai rerata menit/run AKTUAL dari skrip 60
    (dihitung dari selisih waktu mulai-selesai proses skrip 60 yang
    sesungguhnya, BUKAN estimasi historis skrip 43/53 yang dipakai skrip 60
    SEBELUM training-nya sendiri berjalan).

OUTPUT: outputs/perbandingan_pada_macs_setara.csv, outputs/kurva_akurasi_vs_macs.png
(dpi 200, penanda beda untuk titik pengukuran vs interpolasi). Data mentah
saja -- TIDAK ada kesimpulan konfigurasi mana yang lebih baik.

Jalankan:
    venv/Scripts/python.exe -u scripts/61_perbandingan_pada_macs_setara.py > logs/61_perbandingan_pada_macs_setara.log 2>&1
"""

import sys
import os
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CFG

PERBANDINGAN_JSON = CFG.OUTPUT_DIR / "perbandingan_seragam_vs_adaptif.json"
MULTICRITERIA_JSON = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
MULTISEED_PER_RASIO_JSON = CFG.OUTPUT_DIR / "multiseed_per_rasio_results.json"
MULTISEED_BASELINE_JSON = CFG.OUTPUT_DIR / "multiseed_results.json"
OUTPUT_CSV = CFG.OUTPUT_DIR / "perbandingan_pada_macs_setara.csv"
OUTPUT_PNG = CFG.OUTPUT_DIR / "kurva_akurasi_vs_macs.png"

AMBANG_DEKAT_RELATIF = 0.001  # 0,1% -- ambang "cukup dekat" dipilih sendiri, didokumentasikan di docstring
# Rerata menit/run AKTUAL skrip 60 (30 run, 2026-09-29 08:56:29 s/d 2026-09-30 10:07:55
# menurut timestamp log & output JSON skrip 60 -- BUKAN estimasi historis skrip 43/53).
MENIT_PER_RUN_AKTUAL_SKRIP60 = ((25 * 60) + 11.43) / 30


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


def muat_titik():
    """Kembalikan list of dict: {config, rasio_persen, macs, params, acc_mean, acc_std, sumber}."""
    titik = []

    with open(PERBANDINGAN_JSON, encoding="utf-8") as f:
        perbandingan = json.load(f)
    for rasio_key, entri in perbandingan["per_rasio"].items():
        rasio_persen = int(rasio_key.rstrip("%"))
        for cfg in ["seragam", "adaptif"]:
            titik.append({
                "config": cfg, "rasio_persen": rasio_persen,
                "macs": entri[cfg]["macs_thop"]["mean"], "params": entri[cfg]["num_params"]["mean"],
                "acc_mean": entri[cfg]["test_accuracy_%"]["mean"], "acc_std": entri[cfg]["test_accuracy_%"]["std"],
                "sumber": "scripts/60 (3 seed, diukur)",
            })

    with open(MULTICRITERIA_JSON, encoding="utf-8") as f:
        mc = json.load(f)
    with open(MULTISEED_PER_RASIO_JSON, encoding="utf-8") as f:
        ms = json.load(f)
    for r in [60, 70]:
        rasio_key = f"{r}%"
        macs = mc["results"][rasio_key]["flops"]
        params = mc["results"][rasio_key]["num_params"]
        e = ms["configs"][f"multicriteria_per_rasio_{r}pct"]
        titik.append({
            "config": "seragam", "rasio_persen": r, "macs": macs, "params": params,
            "acc_mean": e["mean_accuracy"] * 100, "acc_std": e["std_accuracy"] * 100,
            "sumber": "outputs/multicriteria_per_rasio.json + multiseed_per_rasio_results.json (3 seed, diukur, formula sama persis dgn SERAGAM skrip 60 -- diverifikasi MACs/params identik utk 10-50%)",
        })

    with open(MULTISEED_BASELINE_JSON, encoding="utf-8") as f:
        mb = json.load(f)
    baseline = mb["configs"]["baseline"]
    titik.append({
        "config": "seragam", "rasio_persen": 0, "macs": mc["results"]["10%"]["flops"],  # placeholder, diganti di bawah
        "params": None, "acc_mean": baseline["mean_accuracy"] * 100, "acc_std": baseline["std_accuracy"] * 100,
        "sumber": "outputs/multiseed_results.json (baseline, 3 seed, diukur, tidak bergantung formula I(c))",
    })
    # MACs/params baseline dari tabel_flops_per_rasio.csv / evaluasi baseline langsung
    tabel_flops_path = CFG.OUTPUT_DIR / "tabel_flops_per_rasio.csv"
    with open(tabel_flops_path, encoding="utf-8") as f:
        for baris in csv.DictReader(f):
            if baris["rasio"].startswith("0%"):
                titik[-1]["macs"] = float(baris["macs_M"]) * 1e6
    with open(CFG.OUTPUT_DIR / "tabel_hasil_lengkap.json", encoding="utf-8") as f:
        thl = json.load(f)
    titik[-1]["params"] = thl["results"]["baseline"]["num_params"]

    return titik


def interpolasi_linier(x, x0, y0, x1, y1):
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def cari_bracket_dan_interpolasi(nilai_x, titik_seragam_terurut, kunci_x, kunci_y):
    """titik_seragam_terurut: list dict SERAGAM terurut ASCENDING pada kunci_x.
    Kembalikan (nilai_y_interpolasi, status, detail) -- status salah satu dari
    'pengukuran' (dalam ambang dekat titik ada), 'interpolasi', 'diluar_rentang'."""
    xs = [t[kunci_x] for t in titik_seragam_terurut]
    for t in titik_seragam_terurut:
        if abs(t[kunci_x] - nilai_x) / max(abs(nilai_x), 1e-9) < AMBANG_DEKAT_RELATIF:
            return t[kunci_y], "pengukuran", {"rasio_persen": t["rasio_persen"]}
    if nilai_x < min(xs) or nilai_x > max(xs):
        return None, "diluar_rentang", {}
    for i in range(len(xs) - 1):
        lo, hi = sorted([xs[i], xs[i + 1]])
        if lo <= nilai_x <= hi:
            t_lo = titik_seragam_terurut[i] if xs[i] <= xs[i + 1] else titik_seragam_terurut[i + 1]
            t_hi = titik_seragam_terurut[i + 1] if xs[i] <= xs[i + 1] else titik_seragam_terurut[i]
            y = interpolasi_linier(nilai_x, t_lo[kunci_x], t_lo[kunci_y], t_hi[kunci_x], t_hi[kunci_y])
            return y, "interpolasi", {"rasio_bawah": t_lo["rasio_persen"], "rasio_atas": t_hi["rasio_persen"]}
    return None, "diluar_rentang", {}


def main():
    for path in [PERBANDINGAN_JSON, MULTICRITERIA_JSON, MULTISEED_PER_RASIO_JSON, MULTISEED_BASELINE_JSON]:
        if not path.exists():
            print(f"[ERROR] {path} tidak ditemukan.")
            return

    titik = muat_titik()
    seragam = sorted([t for t in titik if t["config"] == "seragam"], key=lambda t: t["macs"])
    adaptif = sorted([t for t in titik if t["config"] == "adaptif"], key=lambda t: t["macs"])

    semua_baris_csv = []

    # ================================================================
    # TAHAP A
    # ================================================================
    print(f"\n{'=' * 100}")
    print("TAHAP A -- PEMETAAN TITIK YANG SUDAH ADA (diurutkan berdasarkan MACs)")
    print(f"{'=' * 100}")
    semua_titik_urut = sorted(titik, key=lambda t: t["macs"])
    headers = ["config", "rasio_%", "macs", "params", "test_acc_mean_%", "test_acc_std_pp", "sumber"]
    rows = []
    for t in semua_titik_urut:
        rows.append([t["config"], t["rasio_persen"], t["macs"], t["params"], t["acc_mean"], t["acc_std"], t["sumber"]])
        semua_baris_csv.append({
            "tahap": "A", "tabel": "pemetaan_titik", "config": t["config"], "rasio_persen": t["rasio_persen"],
            "macs": t["macs"], "params": t["params"], "test_acc_mean_persen": round(t["acc_mean"], 4),
            "test_acc_std_pp": round(t["acc_std"], 4), "status": "pengukuran", "info_tambahan": t["sumber"],
        })
    cetak_markdown(headers, rows, presisi={3: 0, 4: 2, 5: 2})

    # ================================================================
    # TAHAP B -- kurva akurasi vs MACs, lalu vs params
    # ================================================================
    hasil_macs, hasil_params = [], []
    for sumbu, kunci, titik_seragam_urut, hasil_list, label_tahap in [
        ("MACs", "macs", seragam, hasil_macs, "B_macs"),
        ("params", "params", sorted(seragam, key=lambda t: t["params"]), hasil_params, "B_params"),
    ]:
        print(f"\n{'=' * 100}")
        print(f"TAHAP B -- KURVA AKURASI VS {sumbu.upper()}")
        print(f"{'=' * 100}")
        headers = ["adaptif_rasio_%", f"adaptif_{kunci}", f"seragam_{kunci}_pembanding", f"selisih_{kunci}_%",
                   "adaptif_acc_%", "seragam_acc_%_(*)", "selisih_acc_pp", "status"]
        rows = []
        for a in adaptif:
            nilai_x = a[kunci]
            y_interp, status, detail = cari_bracket_dan_interpolasi(nilai_x, titik_seragam_urut, kunci, "acc_mean")
            if status == "diluar_rentang":
                rows.append([a["rasio_persen"], nilai_x, "-", "-", a["acc_mean"], "-", "-", "DI LUAR RENTANG"])
                hasil_list.append({"rasio": a["rasio_persen"], "status": "diluar_rentang"})
                continue
            if status == "pengukuran":
                seragam_x_pembanding = nilai_x
                ket_status = f"PENGUKURAN (rasio seragam {detail['rasio_persen']}%)"
            else:
                seragam_x_pembanding = nilai_x  # per definisi interpolasi, x-nya sama persis dgn adaptif
                ket_status = f"INTERPOLASI (antara seragam {detail['rasio_bawah']}%-{detail['rasio_atas']}%)"
            selisih_x_persen = (nilai_x - seragam_x_pembanding) / seragam_x_pembanding * 100 if seragam_x_pembanding else 0.0
            selisih_acc = a["acc_mean"] - y_interp
            rows.append([a["rasio_persen"], nilai_x, seragam_x_pembanding, selisih_x_persen,
                         a["acc_mean"], y_interp, selisih_acc, ket_status])
            hasil_list.append({"rasio": a["rasio_persen"], kunci: nilai_x, "acc_adaptif": a["acc_mean"],
                                "acc_seragam_setara": y_interp, "selisih_acc": selisih_acc, "status": status,
                                "detail": detail})
            semua_baris_csv.append({
                "tahap": "B", "tabel": f"kurva_vs_{kunci}", "config": "adaptif", "rasio_persen": a["rasio_persen"],
                "macs": nilai_x if kunci == "macs" else "", "params": nilai_x if kunci == "params" else "",
                "test_acc_mean_persen": round(a["acc_mean"], 4), "test_acc_std_pp": "",
                "status": status, "info_tambahan": f"seragam_setara_{kunci}={seragam_x_pembanding}; "
                                                     f"acc_seragam_setara={y_interp:.4f}; selisih_acc_pp={selisih_acc:.4f}; {ket_status}",
            })
        cetak_markdown(headers, rows, presisi={1: 0, 2: 0, 3: 2, 4: 2, 5: 2, 6: 2})
        print(f"(*) akurasi SERAGAM pada {sumbu} yang SAMA dengan ADAPTIF -- PENGUKURAN kalau ADAPTIF "
              f"berada dalam {AMBANG_DEKAT_RELATIF*100:.1f}% dari satu titik SERAGAM asli, kalau tidak INTERPOLASI "
              f"linier antara dua titik SERAGAM yang mengapit (ditandai jelas di kolom status).")

    # ================================================================
    # TAHAP C -- rasio SERAGAM setara MACs (interpolasi balik)
    # ================================================================
    print(f"\n{'=' * 100}")
    print("TAHAP C -- RASIO SERAGAM YANG SETARA MACS (interpolasi balik dari MACs ke rasio)")
    print(f"{'=' * 100}")
    headers = ["adaptif_rasio_%", "adaptif_macs", "rasio_seragam_setara_%", "status"]
    rows = []
    rasio_setara_list = []
    for a in adaptif:
        rasio_setara, status, detail = cari_bracket_dan_interpolasi(a["macs"], seragam, "macs", "rasio_persen")
        if status == "diluar_rentang":
            rows.append([a["rasio_persen"], a["macs"], "-", "DI LUAR RENTANG"])
            continue
        ket = "PENGUKURAN (persis)" if status == "pengukuran" else f"INTERPOLASI ({detail['rasio_bawah']}%-{detail['rasio_atas']}%)"
        rows.append([a["rasio_persen"], a["macs"], rasio_setara, ket])
        rasio_setara_list.append(rasio_setara)
        semua_baris_csv.append({
            "tahap": "C", "tabel": "rasio_seragam_setara", "config": "adaptif", "rasio_persen": a["rasio_persen"],
            "macs": a["macs"], "params": "", "test_acc_mean_persen": "", "test_acc_std_pp": "",
            "status": status, "info_tambahan": f"rasio_seragam_setara_persen={rasio_setara:.4f}; {ket}",
        })
    cetak_markdown(headers, rows, presisi={1: 0, 2: 2})

    # ================================================================
    # TAHAP D -- titik yang perlu diukur langsung (TIDAK dijalankan)
    # ================================================================
    print(f"\n{'=' * 100}")
    print("TAHAP D -- TITIK SERAGAM YANG PERLU DIUKUR LANGSUNG (DAFTAR SAJA, TIDAK DIJALANKAN)")
    print(f"{'=' * 100}")
    rasio_sudah_diukur = {t["rasio_persen"] for t in seragam}
    kandidat_baru = sorted(set(round(r, 1) for r in rasio_setara_list if round(r, 1) not in rasio_sudah_diukur))
    print(f"Rasio SERAGAM yang sudah diukur langsung: {sorted(rasio_sudah_diukur)}")
    print(f"Rasio SERAGAM setara hasil Tahap C yang BELUM ada pengukuran langsung: {kandidat_baru}")

    n_seed = 3
    n_run_baru = len(kandidat_baru) * n_seed
    estimasi_menit = n_run_baru * MENIT_PER_RUN_AKTUAL_SKRIP60
    print(f"\n[INFO] Kalau {len(kandidat_baru)} rasio ini diukur langsung ({n_seed} seed masing-masing, "
          f"{n_run_baru} run baru), estimasi waktu = {n_run_baru} x {MENIT_PER_RUN_AKTUAL_SKRIP60:.2f} menit/run "
          f"(rerata AKTUAL skrip 60) = {estimasi_menit:.0f} menit = {estimasi_menit/60:.2f} jam.")
    print("[INGAT] Daftar ini TIDAK dijalankan -- murni identifikasi, sesuai instruksi.")
    for r in kandidat_baru:
        semua_baris_csv.append({
            "tahap": "D", "tabel": "kandidat_pengukuran_baru", "config": "seragam", "rasio_persen": r,
            "macs": "", "params": "", "test_acc_mean_persen": "", "test_acc_std_pp": "",
            "status": "BELUM_DIUKUR", "info_tambahan": f"estimasi_menit_3seed={n_seed*MENIT_PER_RUN_AKTUAL_SKRIP60:.2f}",
        })

    # ================================================================
    # Simpan CSV
    # ================================================================
    fieldnames = ["tahap", "tabel", "config", "rasio_persen", "macs", "params", "test_acc_mean_persen",
                  "test_acc_std_pp", "status", "info_tambahan"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(semua_baris_csv)
    print(f"\n[INFO] Tabel disimpan: {OUTPUT_CSV} ({len(semua_baris_csv)} baris)")

    # ================================================================
    # Grafik akurasi test vs MACs
    # ================================================================
    fig, ax = plt.subplots(figsize=(11, 6.5))

    seragam_x = [t["macs"] / 1e6 for t in seragam]
    seragam_y = [t["acc_mean"] for t in seragam]
    seragam_yerr = [t["acc_std"] for t in seragam]
    ax.errorbar(seragam_x, seragam_y, yerr=seragam_yerr, marker="o", linestyle="-", color="#2a78d6",
                label="SERAGAM (diukur, incl. baseline)", markersize=8, linewidth=2, capsize=4, zorder=3)

    adaptif_x = [t["macs"] / 1e6 for t in adaptif]
    adaptif_y = [t["acc_mean"] for t in adaptif]
    adaptif_yerr = [t["acc_std"] for t in adaptif]
    ax.errorbar(adaptif_x, adaptif_y, yerr=adaptif_yerr, marker="s", linestyle="None", color="#eb6834",
                label="ADAPTIF (diukur)", markersize=9, capsize=4, zorder=4)

    # Titik seragam-setara (hasil Tahap B, MACs) -- interpolasi
    interp_x = [h[ "macs"] / 1e6 for h in hasil_macs if h.get("status") == "interpolasi"]
    interp_y = [h["acc_seragam_setara"] for h in hasil_macs if h.get("status") == "interpolasi"]
    if interp_x:
        ax.scatter(interp_x, interp_y, marker="x", color="#c62828", s=90, linewidths=2.5, zorder=5,
                   label="SERAGAM setara-MACs (INTERPOLASI, bukan pengukuran)")

    for i, t in enumerate(seragam):
        ax.annotate(f"{t['rasio_persen']}%", (seragam_x[i], seragam_y[i]), textcoords="offset points",
                    xytext=(0, 10), fontsize=8, color="#2a78d6", ha="center")
    for i, t in enumerate(adaptif):
        ax.annotate(f"{t['rasio_persen']}%", (adaptif_x[i], adaptif_y[i]), textcoords="offset points",
                    xytext=(0, -14), fontsize=8, color="#eb6834", ha="center")

    ax.set_xlabel("MACs (juta)", fontsize=12)
    ax.set_ylabel("Akurasi Test (%)", fontsize=12)
    ax.set_title("Akurasi Test vs MACs -- SERAGAM vs ADAPTIF\n"
                  "(X = penanda pengukuran, bukan interpolasi -- lihat legenda)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()  # MACs makin kecil = rasio makin tinggi, dibaca kiri-ke-kanan sbg kompresi meningkat

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight")
    print(f"[INFO] Grafik disimpan: {OUTPUT_PNG} (dpi=200)")

    print(f"\n{'=' * 100}")
    print("[SELESAI] Data mentah saja -- TIDAK ada kesimpulan konfigurasi mana yang lebih baik.")
    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
