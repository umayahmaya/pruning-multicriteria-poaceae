"""
74_agregat_cv.py - Agregasi hasil CV 5 fold sesuai rencana pelaporan yang
DIKUNCI di CLAUDE.md ("Rencana pelaporan CV (dikunci sebelum fold 4 dan 5
selesai)", 2026-10-17 13.36, commit 7769594). Hanya membaca
outputs/cv/manifest_cv.json, tidak melatih apa pun.

Yang dihitung (poin 4 rencana):
    - akurasi test per fold per rasio per metode (L1, GM-Ekspansi, Entropi,
      Per-rasio, ditambah pembanding Val-selected dan kontrol 0%)
    - mean dan std (ddof=1) lintas fold
    - peringkat 4 metode per rasio (per fold dan pada rata-rata fold)
    - slope (regresi linear akurasi test vs rasio 10-70%) dan worst drop
      (kontrol 0% dikurangi akurasi terendah 10-70%) per metode
    - rata-rata 10-70% per metode
    - selisih berpasangan per fold: Per-rasio dikurangi L1, GM-Ekspansi
      (pembanding utama), Entropi, Val-selected, dan kontrol 0% (poin 8;
      Val-selected dan kontrol hanya deskriptif)
    - worst drop UTAMA dari kurva rata-rata fold, SEKUNDER mean dan std per fold (poin 9)
    - tabel bobot per rasio per fold
    - EKSPLORATORI: selisih slope x 60 dibanding ambang 2 pp, CV dan hold-out (poin 11)
Penilaian hipotesis (poin 2 dan 3), dari RATA-RATA fold:
    - H1: Per-rasio tidak pernah terburuk di antara 4 metode di ketujuh rasio.
      Seri dengan yang terburuk dihitung terburuk (konservatif). Perbandingan
      memakai jumlah citra benar (bilangan bulat), karena setiap fold punya
      227 citra uji, sehingga seri terdeteksi tanpa galat pembulatan.
    - H2: slope Per-rasio paling landai (nilai terbesar, paling dekat nol
      untuk slope negatif) di antara 4 metode. Seri setelah pembulatan 4
      desimal dengan slope paling landai = TIDAK terpenuhi (poin 10).
    Val-selected dan kontrol tidak ikut diperingkat.
Ambang 2 pp (poin 5) ditandai pada selisih, tidak dipakai untuk klaim di sini.
Tidak ada uji statistik (p-value) karena di luar daftar poin 4.

Val-selected per fold: kriteria tunggal dengan validasi fold tertinggi
(manifest: fold/val_selected_pemenang, dibanding sebagai jumlah benar).
Bila seri, akurasi test dirata-rata lintas kriteria yang seri (aturan sama
dengan hold-out, skrip 66/70).

Mode:
    --sementara : hanya fold yang lengkap 30/30 unit, output bertanda SEMENTARA,
                  JSON hanya ditulis bila --keluaran diberikan (jangan ke outputs/cv)
    (bawaan)    : FINAL, menolak berjalan bila belum 150/150 unit selesai,
                  menulis outputs/cv/agregat_cv.json
Jalankan:
    venv/Scripts/python.exe -u scripts/74_agregat_cv.py --sementara > logs/74_agregat_cv_sementara_<tanggal>.log 2>&1
    venv/Scripts/python.exe -u scripts/74_agregat_cv.py              > logs/74_agregat_cv_final.log 2>&1
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy import stats

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = ROOT / "outputs" / "cv" / "manifest_cv.json"
FINAL_PATH = ROOT / "outputs" / "cv" / "agregat_cv.json"
HOLDOUT_BOBOT = ROOT / "outputs" / "multicriteria_per_rasio.json"

N_FOLD = 5
UNIT_PER_FOLD = 30
RATIOS = [10, 20, 30, 40, 50, 60, 70]
EMPAT = ["l1", "gm", "entropy", "per_rasio"]          # diperingkat untuk H1 dan H2
PEMBANDING_PASANGAN = ["gm", "l1", "entropy", "val_selected", "kontrol"]  # gm = pembanding utama (poin 8)
DESKRIPTIF = {"val_selected", "kontrol"}   # poin 8: tidak memengaruhi H1 maupun H2
HOLDOUT_AGREGAT = ROOT / "outputs" / "agregat_lima_seed.json"
DEF_WORST_DROP = ("worst drop = akurasi kontrol 0% dikurangi akurasi test terendah di rasio 10-70% "
                  "(definisi skrip 66 dan 70). UTAMA: dari kurva rata-rata fold. SEKUNDER: mean dan std "
                  "(ddof=1) dari worst drop per fold (poin 9)")
NAMA = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi", "per_rasio": "Per-rasio",
        "val_selected": "Val-selected", "kontrol": "Kontrol 0%"}
AMBANG_PP = 2.0
DDOF = 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sementara", action="store_true")
    p.add_argument("--keluaran", default=None)
    a = p.parse_args()

    man = json.load(open(MANIFEST, encoding="utf-8"))
    U = {k: v for k, v in man["unit"].items() if v.get("status") == "selesai"}
    n_selesai = len(U)
    if not a.sementara and n_selesai != N_FOLD * UNIT_PER_FOLD:
        raise SystemExit(f"[BERHENTI] Mode FINAL butuh 150/150 unit selesai, baru {n_selesai}. "
                         f"Pakai --sementara untuk uji, hasilnya tidak untuk kesimpulan.")
    if not a.sementara and a.keluaran:
        raise SystemExit("--keluaran hanya untuk mode --sementara")

    fold_lengkap = [f for f in range(1, N_FOLD + 1)
                    if sum(1 for k in U if k.startswith(f"fold{f}/")) == UNIT_PER_FOLD]
    if not fold_lengkap:
        raise SystemExit("[BERHENTI] Belum ada fold yang lengkap.")
    status = "SEMENTARA" if a.sementara else "FINAL"
    garis = "=" * 96
    if a.sementara:
        print(garis)
        print(f"!!! HASIL SEMENTARA, TIDAK DIPAKAI UNTUK KESIMPULAN (rencana pelaporan poin 7) !!!")
        print(f"!!! {n_selesai}/150 unit selesai, fold lengkap yang dipakai: {fold_lengkap} !!!")
        print(garis)

    def benar(f, m, r):
        return U[f"fold{f}/{m}/{r}"]["test"]["benar"]

    def total(f):
        return U[f"fold{f}/kontrol/0"]["test"]["total"]

    n_uji = {f: total(f) for f in fold_lengkap}
    assert len(set(n_uji.values())) == 1, f"jumlah citra uji tidak sama antar fold: {n_uji}"
    N_UJI = next(iter(n_uji.values()))

    # ---------- akurasi per fold ----------
    acc = {}   # metode -> rasio -> fold -> persen
    for m in EMPAT:
        acc[m] = {r: {f: benar(f, m, r) / N_UJI * 100 for f in fold_lengkap} for r in RATIOS}
    acc["val_selected"] = {}
    pemenang = {}
    for r in RATIOS:
        acc["val_selected"][r] = {}
        for f in fold_lengkap:
            pem = man["fold"][f"fold{f}"]["val_selected_pemenang"][f"{r}%"]
            pemenang.setdefault(f, {})[f"{r}%"] = pem
            acc["val_selected"][r][f] = float(np.mean([benar(f, k, r) for k in pem])) / N_UJI * 100
    kontrol = {f: benar(f, "kontrol", 0) / N_UJI * 100 for f in fold_lengkap}

    def ms(vals):
        v = np.array(list(vals), dtype=float)
        return float(v.mean()), (float(v.std(ddof=DDOF)) if len(v) > 1 else None)

    ringkas = {m: {f"{r}%": dict(zip(("mean", "std_ddof1"), ms(acc[m][r].values())))
                   for r in RATIOS} for m in EMPAT + ["val_selected"]}
    kontrol_ms = dict(zip(("mean", "std_ddof1"), ms(kontrol.values())))

    # ---------- peringkat (4 metode) ----------
    def peringkat(nilai):
        return {m: 1 + sum(1 for v in nilai.values() if v > nilai[m]) for m in nilai}

    rank_mean, rank_fold = {}, {}
    h1_rasio = {}
    for r in RATIOS:
        tot = {m: sum(benar(f, m, r) for f in fold_lengkap) for m in EMPAT}   # setara mean, bilangan bulat
        rank_mean[f"{r}%"] = peringkat(tot)
        terburuk_nilai = min(tot.values())
        h1_rasio[f"{r}%"] = {"per_rasio_terburuk_atau_seri_terburuk": tot["per_rasio"] <= terburuk_nilai,
                             "terburuk": [m for m in EMPAT if tot[m] == terburuk_nilai]}
        rank_fold[f"{r}%"] = {f"fold{f}": peringkat({m: benar(f, m, r) for m in EMPAT}) for f in fold_lengkap}
    h1_berlaku = not any(v["per_rasio_terburuk_atau_seri_terburuk"] for v in h1_rasio.values())

    # ---------- slope, worst drop, rata-rata 10-70 ----------
    xs = np.array(RATIOS, dtype=float)

    def kurva(ys, k):
        reg = stats.linregress(xs, ys)
        return {"slope": float(reg.slope), "r2": float(reg.rvalue ** 2), "mean_10_70": float(np.mean(ys)),
                "worst_drop_vs_kontrol": float(k - np.min(ys))}

    kurva_mean = {m: kurva(np.array([ringkas[m][f"{r}%"]["mean"] for r in RATIOS]), kontrol_ms["mean"])
                  for m in EMPAT + ["val_selected"]}
    kurva_fold = {m: {f"fold{f}": kurva(np.array([acc[m][r][f] for r in RATIOS]), kontrol[f]) for f in fold_lengkap}
                  for m in EMPAT + ["val_selected"]}
    for m in EMPAT:  # slope kurva rata-rata == rata-rata slope per fold (regresi linear, x sama)
        assert abs(kurva_mean[m]["slope"] - np.mean([kurva_fold[m][f"fold{f}"]["slope"] for f in fold_lengkap])) < 1e-9
    # worst drop SEKUNDER (poin 9): mean dan std ddof=1 dari worst drop per fold
    worst_sekunder = {}
    for m in EMPAT + ["val_selected"]:
        w = np.array([kurva_fold[m][f"fold{f}"]["worst_drop_vs_kontrol"] for f in fold_lengkap])
        worst_sekunder[m] = {"mean": float(w.mean()), "std_ddof1": float(w.std(ddof=DDOF)) if len(w) > 1 else None}
    slope4 = {m: kurva_mean[m]["slope"] for m in EMPAT}
    lain = [slope4[m] for m in EMPAT if m != "per_rasio"]
    # poin 10: seri setelah pembulatan 4 desimal dengan slope paling landai -> H2 TIDAK terpenuhi
    pr4, maks4 = round(slope4["per_rasio"], 4), max(round(s, 4) for s in lain)
    h2_seri = pr4 == maks4
    h2 = pr4 > maks4

    # ---------- EKSPLORATORI (poin 11): selisih slope x 60 (rentang 10-70%) vs ambang 2 pp ----------
    def eksplor_slope(sl):
        return {m: {"selisih_slope": sl["per_rasio"] - sl[m], "setara_pp_rentang_60": (sl["per_rasio"] - sl[m]) * 60,
                    "abs_mencapai_2pp": bool(abs((sl["per_rasio"] - sl[m]) * 60) >= AMBANG_PP)}
                for m in EMPAT if m != "per_rasio"}
    eksplor_cv = eksplor_slope(slope4)
    ho_agr = json.load(open(HOLDOUT_AGREGAT, encoding="utf-8"))["metrik_kurva"]
    slope_ho = {m: ho_agr[m]["slope_pp_per_persen"] for m in EMPAT}
    eksplor_ho = eksplor_slope(slope_ho)

    # ---------- selisih berpasangan per fold ----------
    pasangan = {}
    for b in PEMBANDING_PASANGAN:
        pasangan[b] = {}
        for r in RATIOS:
            pembanding = (lambda f: kontrol[f]) if b == "kontrol" else (lambda f, b=b, r=r: acc[b][r][f])
            d = np.array([acc["per_rasio"][r][f] - pembanding(f) for f in fold_lengkap])
            pasangan[b][f"{r}%"] = {
                "selisih_per_fold_pp": {f"fold{f}": float(x) for f, x in zip(fold_lengkap, d)},
                "mean_pp": float(d.mean()), "std_ddof1_pp": float(d.std(ddof=DDOF)) if len(d) > 1 else None,
                "n_positif": int((d > 1e-9).sum()), "n_nol": int((abs(d) <= 1e-9).sum()), "n_negatif": int((d < -1e-9).sum()),
                "abs_mean_mencapai_2pp": bool(abs(d.mean()) >= AMBANG_PP)}

    # ---------- bobot per fold ----------
    bobot = {f"fold{f}": {f"{r}%": {k: man["fold"][f"fold{f}"]["bobot_per_rasio"][f"{r}%"][k]
                                    for k in ("w_l1", "w_gm", "w_entropi")} for r in RATIOS} for f in fold_lengkap}
    ho = json.load(open(HOLDOUT_BOBOT, encoding="utf-8"))["bobot_per_rasio"]

    # ---------- cetak ----------
    print(f"\n[{status}] fold dipakai: {fold_lengkap} | citra uji per fold: {N_UJI} (1 citra = {100 / N_UJI:.2f} pp)")
    print(f"\n1) AKURASI TEST PER FOLD (persen)")
    for f in fold_lengkap:
        print(f"  fold {f}: kontrol {kontrol[f]:.2f}")
        print("    rasio " + "".join(f"{NAMA[m]:>14}" for m in EMPAT + ["val_selected"]))
        for r in RATIOS:
            print(f"    {r:>4}% " + "".join(f"{acc[m][r][f]:14.2f}" for m in EMPAT + ["val_selected"]))
    print(f"\n2) MEAN +/- STD (ddof=1) LINTAS {len(fold_lengkap)} FOLD | kontrol {kontrol_ms['mean']:.2f}"
          + (f" +/- {kontrol_ms['std_ddof1']:.2f}" if kontrol_ms["std_ddof1"] is not None else ""))
    print("    rasio " + "".join(f"{NAMA[m]:>16}" for m in EMPAT + ["val_selected"]))
    for r in RATIOS:
        sel = []
        for m in EMPAT + ["val_selected"]:
            x = ringkas[m][f"{r}%"]
            sel.append(f"{x['mean']:8.2f}+/-{x['std_ddof1']:.2f}  " if x["std_ddof1"] is not None else f"{x['mean']:14.2f}  ")
        print(f"    {r:>4}% " + "".join(f"{s:>16}" for s in sel))
    print("\n3) PERINGKAT 4 METODE PER RASIO (1 = terbaik, seri berbagi peringkat terbaik)")
    for r in RATIOS:
        pf = " | ".join(f"f{f}: {''.join(str(rank_fold[f'{r}%'][f'fold{f}'][m]) for m in EMPAT)}" for f in fold_lengkap)
        print(f"    {r:>4}% rata-rata: " + ", ".join(f"{NAMA[m]} {rank_mean[f'{r}%'][m]}" for m in EMPAT)
              + f"   [per fold, urutan L1/GM/Ent/PR: {pf}]")
    print("\n4) SLOPE, WORST DROP, RATA-RATA 10-70% (kurva rata-rata fold; per fold dalam kurung untuk slope)")
    print(f"    Definisi: {DEF_WORST_DROP}")
    for m in EMPAT + ["val_selected"]:
        k = kurva_mean[m]
        ws = worst_sekunder[m]
        pf = ", ".join(f"{kurva_fold[m][f'fold{f}']['slope']:+.4f}" for f in fold_lengkap)
        print(f"    {NAMA[m]:<13} slope {k['slope']:+.4f} ({pf})  R2 {k['r2']:.2f}  rata-rata {k['mean_10_70']:.2f}  "
              f"worst drop UTAMA {k['worst_drop_vs_kontrol']:.2f} | sekunder per fold {ws['mean']:.2f}"
              + (f" +/- {ws['std_ddof1']:.2f}" if ws["std_ddof1"] is not None else ""))
    print("\n5) SELISIH BERPASANGAN PER FOLD: Per-rasio dikurangi pembanding (pp), GM-Ekspansi pembanding utama")
    print("    Val-selected dan kontrol 0%: DESKRIPTIF, tidak memengaruhi H1/H2 (poin 8). Kontrol = Per-rasio(r) - kontrol 0% fold yang sama.")
    for b in PEMBANDING_PASANGAN:
        print(f"    vs {NAMA[b]}{' (UTAMA)' if b == 'gm' else (' (deskriptif)' if b in DESKRIPTIF else '')}:")
        for r in RATIOS:
            x = pasangan[b][f"{r}%"]
            pf = " ".join(f"{v:+.2f}" for v in x["selisih_per_fold_pp"].values())
            print(f"      {r:>4}%: mean {x['mean_pp']:+.2f}"
                  + (f" +/- {x['std_ddof1_pp']:.2f}" if x["std_ddof1_pp"] is not None else "")
                  + f" | per fold [{pf}] | +{x['n_positif']}/0{x['n_nol']}/-{x['n_negatif']}"
                  + (" | >=2pp" if x["abs_mean_mencapai_2pp"] else ""))
    print("\n6) BOBOT PER RASIO PER FOLD (w_L1/w_GM/w_Ent), hold-out sebagai referensi")
    for r in RATIOS:
        h = ho[f"{r}%"]
        print(f"    {r:>4}% hold-out {h['w_l1']:.3f}/{h['w_gm']:.3f}/{h['w_entropi']:.3f} | "
              + " | ".join(f"f{f} {bobot[f'fold{f}'][f'{r}%']['w_l1']:.3f}/{bobot[f'fold{f}'][f'{r}%']['w_gm']:.3f}/"
                           f"{bobot[f'fold{f}'][f'{r}%']['w_entropi']:.3f}" for f in fold_lengkap))
    print(f"\n7) PENILAIAN HIPOTESIS [{status}] (dari rata-rata {len(fold_lengkap)} fold)")
    for r in RATIOS:
        x = h1_rasio[f"{r}%"]
        print(f"    H1 {r:>4}%: Per-rasio terburuk/seri terburuk = {x['per_rasio_terburuk_atau_seri_terburuk']} "
              f"(terburuk: {', '.join(NAMA[m] for m in x['terburuk'])})")
    print(f"    H1 berlaku di ketujuh rasio: {h1_berlaku}")
    print(f"    H2 slope Per-rasio paling landai: {h2} (Per-rasio {slope4['per_rasio']:+.4f}; "
          + ", ".join(f"{NAMA[m]} {slope4[m]:+.4f}" for m in EMPAT if m != 'per_rasio') + ")"
          + (" | SERI setelah pembulatan 4 desimal -> TIDAK terpenuhi (poin 10)" if h2_seri else ""))
    print("\n8) EKSPLORATORI (poin 11, TIDAK mengubah keputusan H2): selisih slope Per-rasio dikurangi metode lain,"
          " dikali 60 (rentang 10-70%) menjadi pp, dibanding ambang 2 pp")
    for judul, ek, sl in (("CV", eksplor_cv, slope4), ("hold-out 5 seed", eksplor_ho, slope_ho)):
        print(f"    {judul}: slope Per-rasio {sl['per_rasio']:+.4f}")
        for m, x in ek.items():
            print(f"      vs {NAMA[m]:<12} selisih slope {x['selisih_slope']:+.4f} -> {x['setara_pp_rentang_60']:+.2f} pp"
                  + (" (>= 2 pp)" if x["abs_mencapai_2pp"] else " (< 2 pp)"))
    if a.sementara:
        print(garis)
        print("!!! SEMENTARA: angka di atas BUKAN hasil CV dan TIDAK dipakai untuk kesimpulan !!!")
        print(garis)

    keluaran = {
        "status": status,
        "catatan": ("SEMENTARA: hanya fold lengkap, tidak dipakai untuk kesimpulan (rencana pelaporan poin 7)"
                    if a.sementara else "FINAL: 150/150 unit, rencana pelaporan CLAUDE.md (dikunci 2026-10-17 commit 7769594, tambahan definisi 2026-10-19 commit f1a451e)"),
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "unit_selesai": n_selesai, "fold_dipakai": fold_lengkap, "citra_uji_per_fold": N_UJI, "ddof_std": DDOF,
        "akurasi_per_fold": {m: {f"{r}%": {f"fold{f}": acc[m][r][f] for f in fold_lengkap} for r in RATIOS}
                             for m in EMPAT + ["val_selected"]},
        "kontrol_per_fold": {f"fold{f}": kontrol[f] for f in fold_lengkap}, "kontrol": kontrol_ms,
        "mean_std_lintas_fold": ringkas,
        "peringkat_rata_rata": rank_mean, "peringkat_per_fold": rank_fold,
        "kurva_rata_rata": kurva_mean, "kurva_per_fold": kurva_fold,
        "worst_drop_definisi": DEF_WORST_DROP, "worst_drop_sekunder_per_fold": worst_sekunder,
        "eksploratori_selisih_slope_x60": {"label": "EKSPLORATORI, tidak dipakai untuk H2 (poin 11)",
                                           "cv": eksplor_cv, "holdout_5_seed": eksplor_ho, "slope_holdout": slope_ho},
        "selisih_berpasangan_per_rasio_dikurangi": pasangan,
        "bobot_per_fold": bobot,
        "val_selected_pemenang_per_fold": {f"fold{f}": pemenang[f] for f in fold_lengkap},
        "H1": {"per_rasio": h1_rasio, "berlaku": h1_berlaku,
               "definisi": "Per-rasio tidak pernah terburuk di antara L1/GM/Entropi/Per-rasio di 10-70%, seri dihitung terburuk"},
        "H2": {"berlaku": h2, "seri_4_desimal": h2_seri, "slope": slope4,
               "definisi": ("slope Per-rasio paling landai (terbesar) di antara 4 metode, regresi linear akurasi test vs "
                            "rasio 10-70%. Seri setelah pembulatan 4 desimal dengan slope paling landai = TIDAK terpenuhi (poin 10)")},
    }
    if a.sementara:
        if a.keluaran:
            tujuan = Path(a.keluaran)
            if str(tujuan.resolve()).startswith(str((ROOT / "outputs" / "cv").resolve())):
                raise SystemExit("[BERHENTI] Hasil SEMENTARA tidak boleh ditulis ke outputs/cv.")
            with open(tujuan, "w", encoding="utf-8") as fh:
                json.dump(keluaran, fh, indent=2, ensure_ascii=False)
            print(f"[SEMENTARA] JSON uji -> {tujuan}")
    else:
        tmp = FINAL_PATH.with_name(FINAL_PATH.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(keluaran, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, FINAL_PATH)
        print(f"[FINAL] {FINAL_PATH}")


if __name__ == "__main__":
    main()
