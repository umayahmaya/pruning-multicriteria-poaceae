"""
76_uji_hipotesis_tabel11_holdout.py - Uji H1 dan H2 versi Tabel 11 proposal pada
hasil HOLD-OUT 5 seed (42, 123, 2024, 7, 99). Definisi sama persis dengan
CLAUDE.md poin 13-15 (commit dc84ef8) dan skrip 75, dengan SEED menggantikan
FOLD. Hanya membaca outputs/agregat_lima_seed.json (skrip 70), tidak melatih apa pun.

Empat skenario Tabel 11: L1, GM-Ekspansi, Entropi, Per-rasio (bobot seragam dan
Val-selected tidak ikut, sama dengan skrip 75).
H1: per rasio, Selisih = mean Per-rasio - mean kriteria tunggal terbaik.
    Batas UTAMA sqrt(std_PR^2 + std_terbaik^2), std antar 5 seed ddof=1.
    Batas PELENGKAP std (ddof=1) selisih berpasangan per seed (sah karena ukuran
    layer identik antar metode pada rasio sama, CLAUDE.md butir 16).
    Di dalam batas bila |Selisih| <= batas. Diterima bila >= 5 dari 7 rasio.
H2: (a) std (ddof=1) ketujuh titik kurva mean Per-rasio paling kecil, seri 4
    desimal = tidak terpenuhi. (b) titik terendah Per-rasio tidak lebih rendah
    dari titik terendah setiap kriteria tunggal.
Tambahan: sel dari 35 (5 seed x 7 rasio) tempat Per-rasio terburuk, seri dihitung terburuk.
Seri dibanding memakai jumlah citra benar (175 citra uji).

Jalankan:
    venv/Scripts/python.exe -u scripts/76_uji_hipotesis_tabel11_holdout.py > logs/76_uji_hipotesis_tabel11_holdout.log 2>&1
Hasil: outputs/uji_hipotesis_tabel11_holdout.json
"""

import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGREGAT = ROOT / "outputs" / "agregat_lima_seed.json"
OUT = ROOT / "outputs" / "uji_hipotesis_tabel11_holdout.json"

SEEDS = ["42", "123", "2024", "7", "99"]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
TUNGGAL = ["l1", "gm", "entropy"]
EMPAT = TUNGGAL + ["per_rasio"]
NAMA = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi", "per_rasio": "Per-rasio"}
N_UJI = 175
DDOF = 1
MIN_RASIO_H1 = 5


def main():
    agr = json.load(open(AGREGAT, encoding="utf-8"))
    if agr.get("status") != "LENGKAP":
        raise SystemExit(f"[BERHENTI] agregat belum lengkap: {agr.get('status')}")
    pm = agr["per_metode"]

    def benar(m, r, s):
        return pm[m][f"{r}%"]["benar_per_seed"][s]

    for m in EMPAT:  # cek konsistensi benar vs persen
        for r in RATIOS:
            for s in SEEDS:
                assert abs(benar(m, r, s) / N_UJI * 100 - pm[m][f"{r}%"]["per_seed_persen"][s]) < 1e-9

    arr = {m: {r: np.array([benar(m, r, s) / N_UJI * 100 for s in SEEDS]) for r in RATIOS} for m in EMPAT}
    tot = {m: {r: sum(benar(m, r, s) for s in SEEDS) for r in RATIOS} for m in EMPAT}

    h1 = {}
    for r in RATIOS:
        maks = max(tot[k][r] for k in TUNGGAL)
        terbaik = [k for k in TUNGGAL if tot[k][r] == maks]
        kandidat = []
        for k in terbaik:
            sd_pr, sd_k = arr["per_rasio"][r].std(ddof=DDOF), arr[k][r].std(ddof=DDOF)
            d = arr["per_rasio"][r] - arr[k][r]
            kandidat.append({"kriteria": k, "std_terbaik": float(sd_k), "std_per_rasio": float(sd_pr),
                             "batas_gabungan": float(np.sqrt(sd_pr ** 2 + sd_k ** 2)),
                             "batas_berpasangan": float(d.std(ddof=DDOF)), "selisih_per_seed": [float(x) for x in d]})
        pilih = min(kandidat, key=lambda c: c["batas_gabungan"])
        batas_pas = min(c["batas_berpasangan"] for c in kandidat)
        selisih = float(arr["per_rasio"][r].mean() - arr[pilih["kriteria"]][r].mean())
        h1[f"{r}%"] = {
            "terbaik": terbaik, "kriteria_dipakai": pilih["kriteria"],
            "mean_per_rasio": float(arr["per_rasio"][r].mean()), "mean_terbaik": float(arr[pilih["kriteria"]][r].mean()),
            "selisih_pp": selisih, "arah": "lebih tinggi" if selisih > 1e-9 else ("lebih rendah" if selisih < -1e-9 else "sama"),
            "batas_gabungan_pp": pilih["batas_gabungan"], "di_dalam_batas_gabungan": abs(selisih) <= pilih["batas_gabungan"] + 1e-12,
            "batas_berpasangan_pp": batas_pas, "di_dalam_batas_berpasangan": abs(selisih) <= batas_pas + 1e-12,
            "kandidat_seri": kandidat,
        }
    n_gab = sum(v["di_dalam_batas_gabungan"] for v in h1.values())
    n_pas = sum(v["di_dalam_batas_berpasangan"] for v in h1.values())

    kurva = {m: np.array([arr[m][r].mean() for r in RATIOS]) for m in EMPAT}
    std_kurva = {m: float(kurva[m].std(ddof=DDOF)) for m in EMPAT}
    terendah = {m: float(kurva[m].min()) for m in EMPAT}
    rasio_terendah = {m: RATIOS[int(kurva[m].argmin())] for m in EMPAT}
    pr4, lain4 = round(std_kurva["per_rasio"], 4), [round(std_kurva[m], 4) for m in TUNGGAL]
    h2a, h2a_seri = pr4 < min(lain4), pr4 == min(lain4)
    terendah_tot = {m: min(tot[m][r] for r in RATIOS) for m in EMPAT}
    h2b = all(terendah_tot["per_rasio"] >= terendah_tot[k] for k in TUNGGAL)

    sel = []
    for s in SEEDS:
        for r in RATIOS:
            b = {m: benar(m, r, s) for m in EMPAT}
            if b["per_rasio"] <= min(b.values()):
                sel.append({"seed": s, "rasio": r, "benar_per_metode": b,
                            "seri_dengan": [NAMA[m] for m in TUNGGAL if b[m] == b["per_rasio"]]})

    print("=" * 92)
    print("UJI HIPOTESIS VERSI TABEL 11 PROPOSAL, HOLD-OUT 5 SEED (definisi poin 13-15, seed menggantikan fold)")
    print("=" * 92)
    print("\nH1: |mean Per-rasio - mean kriteria tunggal terbaik| <= batas, diterima bila >= 5 dari 7 rasio")
    print(f"  {'rasio':>5} {'terbaik':<22} {'PR':>7} {'terbaik':>8} {'selisih':>8}  {'batas gab':>9} {'dalam':>6}  {'batas pas':>9} {'dalam':>6}")
    for r in RATIOS:
        v = h1[f"{r}%"]
        nm = "+".join(NAMA[k] for k in v["terbaik"])
        print(f"  {r:>4}% {nm:<22} {v['mean_per_rasio']:7.2f} {v['mean_terbaik']:8.2f} {v['selisih_pp']:+8.2f}  "
              f"{v['batas_gabungan_pp']:9.2f} {str(v['di_dalam_batas_gabungan']):>6}  "
              f"{v['batas_berpasangan_pp']:9.2f} {str(v['di_dalam_batas_berpasangan']):>6}")
        if len(v["kandidat_seri"]) > 1:
            print("        seri terbaik: " + "; ".join(f"{NAMA[c['kriteria']]} batas gab {c['batas_gabungan']:.2f} pas {c['batas_berpasangan']:.2f}"
                                               for c in v["kandidat_seri"]) + f" -> dipakai {NAMA[v['kriteria_dipakai']]}")
    print(f"  Di dalam batas gabungan (UTAMA)       : {n_gab}/7 rasio -> H1 {'DITERIMA' if n_gab >= MIN_RASIO_H1 else 'TIDAK DITERIMA'}")
    print(f"  Di dalam batas berpasangan (PELENGKAP): {n_pas}/7 rasio -> H1 {'DITERIMA' if n_pas >= MIN_RASIO_H1 else 'TIDAK DITERIMA'}")
    print("\nH2: (a) std ketujuh titik kurva Per-rasio paling kecil, (b) titik terendah tidak lebih rendah dari setiap kriteria tunggal")
    for m in EMPAT:
        print(f"  {NAMA[m]:<12} std kurva {std_kurva[m]:.4f} | titik terendah {terendah[m]:.2f} (rasio {rasio_terendah[m]}%)")
    print(f"  (a) std Per-rasio paling kecil: {h2a}" + (" (SERI 4 desimal -> tidak terpenuhi)" if h2a_seri else ""))
    print(f"  (b) titik terendah Per-rasio >= setiap kriteria tunggal: {h2b}")
    print(f"  H2 {'DITERIMA' if (h2a and h2b) else 'TIDAK DITERIMA'}")
    print(f"\nTAMBAHAN: Per-rasio terburuk (seri dihitung terburuk) di {len(sel)} dari 35 sel (5 seed x 7 rasio)")
    for x in sel:
        b = x["benar_per_metode"]
        print(f"  seed {x['seed']} rasio {x['rasio']}%: benar /175 L1 {b['l1']}, GM {b['gm']}, Entropi {b['entropy']}, "
              f"Per-rasio {b['per_rasio']}" + (f" | seri dengan {', '.join(x['seri_dengan'])}" if x["seri_dengan"] else ""))

    keluaran = {
        "deskripsi": "Uji H1/H2 versi Tabel 11 proposal pada hold-out 5 seed. Definisi CLAUDE.md poin 13-15, seed menggantikan fold.",
        "dihitung": datetime.now().isoformat(timespec="seconds"), "sumber": "outputs/agregat_lima_seed.json",
        "H1": {"per_rasio": h1, "n_dalam_batas_gabungan": n_gab, "n_dalam_batas_berpasangan": n_pas,
               "diterima_batas_gabungan_utama": n_gab >= MIN_RASIO_H1,
               "diterima_batas_berpasangan_pelengkap": n_pas >= MIN_RASIO_H1, "syarat": ">= 5 dari 7 rasio"},
        "H2": {"std_kurva_ddof1": std_kurva, "titik_terendah": terendah, "rasio_titik_terendah": rasio_terendah,
               "a_std_per_rasio_terkecil": h2a, "a_seri_4_desimal": h2a_seri, "b_terendah_tidak_lebih_rendah": h2b,
               "diterima": bool(h2a and h2b)},
        "sel_per_rasio_terburuk": {"jumlah": len(sel), "dari": 35, "daftar": sel},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUT}")


if __name__ == "__main__":
    main()
