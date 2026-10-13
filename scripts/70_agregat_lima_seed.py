"""
70_agregat_lima_seed.py - Agregasi akurasi test 5 seed (42, 123, 2024, 7, 99)
untuk semua metode Tabel II. Tidak ada training, hanya membaca JSON.

Keputusan penulis yang diterapkan (CLAUDE.md Bagian 8 butir 16):
- Seed 7 dan 99 dari skrip 69 (tahap A-D).
- Seed 42 formula aktif di 20% dan 60% memakai hasil latih ulang tahap A
  (seed di-reset), bukan run berurutan skrip 44. Di 10/30/40/50/70% seed 42
  sudah di-reset sejak skrip 46.
- Seed 42 ketiga kriteria tunggal memakai hasil tahap E (seed di-reset), bukan
  run berurutan skrip 03/11/43. Tahap E wajib lengkap 21 run, kalau tidak skrip
  berhenti (kecuali mode --uji).
- Val-selected: kriteria DIPILIH dari akurasi validasi seed 42 LAMA
  (ablation_val_results.json, ablation_gm_expansion.json), sama dengan dasar
  bobot per rasio dan Tabel I. Nilai TEST-nya 5 seed kriteria terpilih (seed 42
  dari tahap E). Seri di validasi: akurasi test per seed dirata-rata lintas
  kriteria yang seri (sama dengan skrip 66).
- Bobot seragam di 10%: bobot per rasio di 10% sudah 1/3, sehingga modelnya
  identik dengan formula aktif 10%. Nilainya diambil dari formula aktif 10%.
- Waktu inferensi TIDAK diagregasi (aturan inferensi butir 16).

Isi keluaran per metode x rasio: akurasi test per seed (persen), mean, std
(ddof=1), min, maks, CI95 mean (distribusi t, n-1 derajat bebas), jumlah benar
per seed. Plus peringkat per rasio, metrik kurva per metode (mean 10-70%,
worst drop terhadap kontrol 0% 5 seed, slope, R2), dan selisih BERPASANGAN per
seed antara formula aktif dan tiap pembanding pada rasio yang sama.

Kenapa berpasangan sah: pada rasio yang sama, model hasil pruning semua metode
punya ukuran layer identik, sehingga apply_pruning memakai RNG dalam jumlah
yang sama dan seed yang sama memberi urutan data, augmentasi, dan dropout yang
sama. Kontrol 0% tidak melewati apply_pruning, jadi selisih terhadap kontrol
dilaporkan TIDAK berpasangan.

Jalankan dari root proyek:
    venv/Scripts/python.exe scripts/70_agregat_lima_seed.py
    venv/Scripts/python.exe scripts/70_agregat_lima_seed.py --uji DIR   (boleh data belum lengkap, tulis ke DIR)
Hasil: outputs/agregat_lima_seed.json
"""

import sys
import os
import json
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats

from src.config import CFG

SEEDS = ["42", "123", "2024", "7", "99"]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
KRITERIA = ["l1", "gm", "entropy"]
METODE_TABEL = ["l1", "gm", "entropy", "seragam", "per_rasio"]  # dibandingkan untuk peringkat (tanpa Val-selected)
PEMBANDING = ["l1", "gm", "entropy", "seragam", "val_selected"]
DDOF_STD = 1
N_VAL = 174
N_TEST = 175
OUT = CFG.OUTPUT_DIR


def muat(nama):
    with open(OUT / nama, encoding="utf-8") as f:
        return json.load(f)


def ringkas(per_seed_persen):
    a = np.array([per_seed_persen[s] for s in SEEDS], dtype=float)
    n = len(a)
    mean, std = float(a.mean()), float(a.std(ddof=DDOF_STD))
    t = float(stats.t.ppf(0.975, n - 1))
    return {
        "per_seed_persen": {s: float(per_seed_persen[s]) for s in SEEDS},
        "mean": mean, "std_ddof1": std,
        "min": float(a.min()), "max": float(a.max()), "n": n,
        "ci95_mean": [mean - t * std / np.sqrt(n), mean + t * std / np.sqrt(n)],
    }


def kumpulkan(lengkap_wajib, sumber_baru=None):
    ms = muat("multiseed_per_rasio_results.json")["configs"]
    kontrol_lama = muat("baseline_kontrol_rasio0.json")["per_seed"]
    seragam_lama = muat("ablasi_bobot_seragam.json")["hasil_per_rasio"]
    tunggal_lama = muat("multiseed_single_criteria_results.json")["kriteria"]
    if sumber_baru:
        with open(sumber_baru, encoding="utf-8") as f:
            baru_raw = json.load(f)
    else:
        baru_raw = muat("multiseed_lima_seed_results.json")
    baru = baru_raw["runs"]

    sumber = {}  # (metode, rasio, seed) -> asal nilai, untuk ketertelusuran
    hilang = []

    def ambil_baru(m, r, s):
        e = baru.get(m, {}).get(f"{r}%", {}).get(s)
        if e is None:
            hilang.append(f"{m} {r}% seed {s}")
            return None
        sumber[(m, r, s)] = f"skrip 69 tahap {e['tahap']} ({e['checkpoint']})"
        return e

    data = {m: {} for m in METODE_TABEL + ["kontrol"]}

    # Formula aktif
    for r in RATIOS:
        ps = ms[f"multicriteria_per_rasio_{r}pct"]["per_seed"]
        d = {}
        for s in ["42", "123", "2024"]:
            if s == "42" and r in (20, 60):
                e = ambil_baru("per_rasio", r, "42")  # latih ulang tahap A
            else:
                e = ps[s]
                sumber[("per_rasio", r, s)] = f"multiseed_per_rasio_results.json ({e.get('checkpoint')})"
            if e is not None:
                d[s] = e
        for s in ["7", "99"]:
            e = ambil_baru("per_rasio", r, s)
            if e is not None:
                d[s] = e
        data["per_rasio"][r] = d

    # Kontrol 0%
    d = {s: kontrol_lama[s] for s in ["42", "123", "2024"]}
    for s in ["42", "123", "2024"]:
        sumber[("kontrol", 0, s)] = f"baseline_kontrol_rasio0.json ({kontrol_lama[s]['checkpoint']})"
    for s in ["7", "99"]:
        e = ambil_baru("kontrol", 0, s)
        if e is not None:
            d[s] = e
    data["kontrol"][0] = d

    # Bobot seragam
    for r in RATIOS:
        if r == 10:
            data["seragam"][10] = data["per_rasio"][10]
            for s in data["per_rasio"][10]:
                sumber[("seragam", 10, s)] = "identik formula aktif 10% (bobot per rasio 10% = 1/3)"
            continue
        ps = seragam_lama[f"{r}%"]["per_seed"]
        d = {}
        for s in ["42", "123", "2024"]:
            d[s] = ps[s]
            sumber[("seragam", r, s)] = f"ablasi_bobot_seragam.json ({ps[s]['checkpoint']})"
        for s in ["7", "99"]:
            e = ambil_baru("seragam", r, s)
            if e is not None:
                d[s] = e
        data["seragam"][r] = d

    # Kriteria tunggal: seed 42 dari tahap E, 123/2024 dari skrip 48, 7/99 dari tahap D
    for k in KRITERIA:
        for r in RATIOS:
            ps = tunggal_lama[k][f"{r}%"]["per_seed"]
            d = {}
            for s in ["123", "2024"]:
                d[s] = ps[s]
                sumber[(k, r, s)] = f"multiseed_single_criteria_results.json ({ps[s]['checkpoint']})"
            for s in ["42", "7", "99"]:
                e = ambil_baru(k, r, s)
                if e is not None:
                    d[s] = e
            data[k][r] = d

    e_lengkap = sum(1 for k in KRITERIA for r in RATIOS if "42" in data[k][r])
    if lengkap_wajib and (hilang or e_lengkap != 21):
        raise SystemExit(f"[BERHENTI] Data belum lengkap ({len(hilang)} run hilang, tahap E {e_lengkap}/21). "
                         f"Contoh: {hilang[:5]}. Agregat tidak ditulis.")
    return data, sumber, hilang, tunggal_lama, baru_raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uji", default=None)
    p.add_argument("--sumber-baru", default=None, help="mode uji: baca JSON skrip 69 dari path lain")
    args = p.parse_args()
    if args.sumber_baru and not args.uji:
        raise SystemExit("--sumber-baru hanya boleh dipakai bersama --uji")

    data, sumber, hilang, tunggal_lama, baru_raw = kumpulkan(lengkap_wajib=args.uji is None,
                                                            sumber_baru=args.sumber_baru)
    if args.uji:
        print(f"[UJI] {len(hilang)} run belum ada, statistik dihitung dari seed yang tersedia saja.")

    def persen(d):
        return {s: d[s]["accuracy"] * 100 for s in d}

    def ringkas_aman(d):
        pp = persen(d)
        if len(pp) == len(SEEDS):
            return ringkas(pp)
        return {"per_seed_persen": pp, "n": len(pp), "catatan": "belum lengkap 5 seed (mode uji)"}

    # Val-selected: pilih dari validasi seed 42 LAMA
    val_l1_ent = muat("ablation_val_results.json")["ablation_val_results"]
    val_gm = muat("ablation_gm_expansion.json")["results"]
    data["val_selected"] = {}
    vs_info = {}
    for r in RATIOS:
        val = {"l1": val_l1_ent[f"{r}%"]["l1"]["accuracy"],
               "gm": val_gm[f"{r}%"]["validasi"]["accuracy"],
               "entropy": val_l1_ent[f"{r}%"]["entropy"]["accuracy"]}
        benar = {k: round(v * N_VAL) for k, v in val.items()}
        pemenang = [k for k in KRITERIA if benar[k] == max(benar.values())]
        seeds_ada = [s for s in SEEDS if all(s in data[k][r] for k in pemenang)]
        data["val_selected"][r] = {s: {"accuracy": float(np.mean([data[k][r][s]["accuracy"] for k in pemenang]))}
                                   for s in seeds_ada}
        vs_info[f"{r}%"] = {"val_benar_dari_174_seed42_lama": benar, "pemenang_validasi": pemenang,
                            "seri": len(pemenang) > 1}

    metode_semua = METODE_TABEL + ["val_selected"]
    hasil = {m: {f"{r}%": ringkas_aman(data[m][r]) for r in RATIOS} for m in metode_semua}
    for m in metode_semua:
        for r in RATIOS:
            if m != "val_selected":
                hasil[m][f"{r}%"]["benar_per_seed"] = {s: int(round(data[m][r][s]["accuracy"] * N_TEST))
                                                       for s in data[m][r]}
    kontrol = ringkas_aman(data["kontrol"][0])
    lengkap = all("mean" in hasil[m][f"{r}%"] for m in metode_semua for r in RATIOS) and "mean" in kontrol

    keluaran = {
        "deskripsi": "Agregat akurasi test 5 seed (42, 123, 2024, 7, 99) untuk semua metode Tabel II.",
        "seeds": SEEDS,
        "ddof_std": DDOF_STD,
        "ci95": "interval kepercayaan 95% mean, distribusi t dengan n-1 derajat bebas",
        "n_test": N_TEST,
        "satu_citra_uji_pp": 100 / N_TEST,
        "keputusan_diterapkan": [
            "Seed 42 formula aktif 20% dan 60% dari latih ulang tahap A (seed di-reset).",
            "Seed 42 kriteria tunggal dari tahap E (seed di-reset), bukan run berurutan skrip 03/11/43.",
            "Val-selected memilih dari validasi seed 42 lama (dasar bobot dan Tabel I), nilai test 5 seed dengan seed 42 tahap E.",
            "Bobot seragam 10% = formula aktif 10% (bobot per rasio 10% sudah 1/3).",
            "Bobot per rasio tidak dihitung ulang (outputs/multicriteria_per_rasio.json).",
        ],
        "catatan_inferensi": ("Agregat ini TIDAK memuat waktu inferensi. Waktu inferensi dari run training "
                              "hanya diagnostik, bukan angka yang dilaporkan. Angka resmi: "
                              "outputs/inferensi_ulang_satu_sesi.json (skrip 65) atau pengukuran ulang satu sesi."),
        "status": "LENGKAP" if lengkap else "BELUM LENGKAP (mode uji)",
        "run_belum_ada": hilang,
        "kontrol_rasio0": kontrol,
        "per_metode": hasil,
        "val_selected_pemilihan": vs_info,
    }

    if lengkap:
        # Peringkat per rasio (1 = mean tertinggi, seri berbagi peringkat terbaik)
        peringkat = {}
        for r in RATIOS:
            means = {m: round(hasil[m][f"{r}%"]["mean"], 6) for m in METODE_TABEL}
            urut = sorted(set(means.values()), reverse=True)
            peringkat[f"{r}%"] = {m: 1 + sum(1 for v in means.values() if v > means[m]) for m in METODE_TABEL}
            peringkat[f"{r}%"]["terbaik"] = [m for m in METODE_TABEL if means[m] == urut[0]]
            peringkat[f"{r}%"]["terburuk"] = [m for m in METODE_TABEL if means[m] == urut[-1]]
        keluaran["peringkat_per_rasio"] = {
            "catatan": "Di antara L1, GM, Entropi, seragam, dan formula aktif (Val-selected tidak ikut, seperti Tabel II). Seri berbagi peringkat.",
            **peringkat,
        }

        # Metrik kurva per metode
        kurva = {}
        xs = np.array(RATIOS, dtype=float)
        for m in metode_semua:
            ys = np.array([hasil[m][f"{r}%"]["mean"] for r in RATIOS])
            reg = stats.linregress(xs, ys)
            kurva[m] = {
                "mean_acc_10_70": float(ys.mean()),
                "worst_drop_vs_kontrol": float(kontrol["mean"] - ys.min()),
                "slope_pp_per_persen": float(reg.slope),
                "r2": float(reg.rvalue ** 2),
                "rata_std_10_70": float(np.mean([hasil[m][f"{r}%"]["std_ddof1"] for r in RATIOS])),
                "rata_std_20_70": float(np.mean([hasil[m][f"{r}%"]["std_ddof1"] for r in RATIOS[1:]])),
            }
        keluaran["metrik_kurva"] = {"catatan": "Dari mean 5 seed per rasio. Worst drop terhadap kontrol 0% 5 seed.",
                                    **kurva}

        # Selisih berpasangan: formula aktif - pembanding, per seed, rasio sama
        pasangan = {}
        for b in PEMBANDING:
            pasangan[b] = {}
            for r in RATIOS:
                a = np.array([hasil["per_rasio"][f"{r}%"]["per_seed_persen"][s] for s in SEEDS])
                c = np.array([hasil[b][f"{r}%"]["per_seed_persen"][s] for s in SEEDS])
                dlt = a - c
                sd = float(dlt.std(ddof=DDOF_STD))
                if sd > 0:
                    t = float(stats.t.ppf(0.975, len(dlt) - 1))
                    ci = [float(dlt.mean() - t * sd / np.sqrt(len(dlt))), float(dlt.mean() + t * sd / np.sqrt(len(dlt)))]
                    p_t = float(stats.ttest_rel(a, c).pvalue)
                else:
                    ci, p_t = [float(dlt.mean()), float(dlt.mean())], None
                pasangan[b][f"{r}%"] = {
                    "selisih_per_seed_pp": {s: float(x) for s, x in zip(SEEDS, dlt)},
                    "mean_selisih_pp": float(dlt.mean()),
                    "std_selisih_ddof1": sd,
                    "ci95_mean_selisih": ci,
                    "n_positif": int((dlt > 1e-9).sum()), "n_nol": int((np.abs(dlt) <= 1e-9).sum()),
                    "n_negatif": int((dlt < -1e-9).sum()),
                    "p_ttest_berpasangan_dua_sisi": p_t,
                    "melebihi_2pp_aturan5": bool(abs(dlt.mean()) >= 2.0),
                }
        keluaran["selisih_berpasangan_formula_aktif"] = {
            "definisi": "formula aktif dikurangi pembanding, per seed, pada rasio yang sama (positif = formula aktif lebih tinggi)",
            "alasan_berpasangan": ("Pada rasio yang sama ukuran layer hasil pruning identik untuk semua metode, sehingga "
                                   "seed yang sama memberi urutan data, augmentasi, dan dropout yang sama."),
            "catatan_statistik": ("n=5 per pasangan. Uji Wilcoxon dua sisi tidak bisa mencapai p<0,05 pada n=5 "
                                  "(p minimum 0,0625), jadi tidak dipakai. p uji t berpasangan disertakan sebagai "
                                  "informasi, dengan kekuatan uji rendah dan tanpa koreksi perbandingan berganda "
                                  "(7 rasio x 5 pembanding). p=null bila semua selisih identik (mis. seragam 10%)."),
            **pasangan,
        }
        keluaran["selisih_terhadap_kontrol_tidak_berpasangan"] = {
            "catatan": "mean metode dikurangi mean kontrol 0% (5 seed). Tidak berpasangan karena kontrol tidak melewati apply_pruning.",
            **{m: {f"{r}%": float(hasil[m][f"{r}%"]["mean"] - kontrol["mean"]) for r in RATIOS} for m in metode_semua},
        }

    keluaran["referensi_seed42_lama_tidak_dipakai"] = {
        k: {f"{r}%": tunggal_lama[k][f"{r}%"]["per_seed"]["42"]["accuracy"] * 100 for r in RATIOS} for k in KRITERIA
    }
    keluaran["sumber_per_nilai"] = {f"{m} {r}% seed {s}": v for (m, r, s), v in sorted(sumber.items(), key=str)}
    keluaran["sumber_run_baru_status"] = baru_raw.get("status")

    path = (Path(args.uji) / "agregat_lima_seed.json") if args.uji else (OUT / "agregat_lima_seed.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"[SELESAI] status={keluaran['status']} -> {path}")


if __name__ == "__main__":
    main()
