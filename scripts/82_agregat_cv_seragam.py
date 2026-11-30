"""
82_agregat_cv_seragam.py - Agregasi Per-rasio vs bobot seragam pada CV 5 fold
MobileNetV2, PERSIS sesuai rencana yang dikunci di CLAUDE.md butir 19 (commit 5a76aac,
sebelum skrip 81 ditulis dan sebelum training). Hanya membaca manifest, tidak melatih
apa pun. Untuk versi jurnal. Fakta saja, tanpa kesimpulan.

Isi (rencana butir 19 poin 1-6):
  - Per rasio r: Selisih = mean Per-rasio - mean seragam (5 fold, akurasi uji).
    Batas UTAMA sqrt(std_PR^2 + std_seragam^2), batas PELENGKAP std selisih berpasangan,
    ddof=1. Di dalam batas bila |Selisih| <= batas.
  - Klasifikasi per batas: "Per-rasio unggul" bila Selisih > batas, "seragam unggul" bila
    Selisih < -batas, selain itu "setara".
  - Jumlah fold positif / nol / negatif, apakah |Selisih| mencapai 2 pp, dan apakah seragam
    terburuk dibanding L1, GM-Ekspansi, Entropi pada mean 5 fold (seri dihitung terburuk).
  - Sel yang disalin dari Per-rasio (mask identik) dilaporkan.
Perbandingan seri memakai jumlah citra benar (227 citra uji per fold).

Jalankan setelah 35/35 selesai:
    venv/Scripts/python.exe -u scripts/82_agregat_cv_seragam.py > logs/82_agregat_cv_seragam.log 2>&1
Mode uji (manifest tiruan, tidak menulis ke outputs/):
    venv/Scripts/python.exe -u scripts/82_agregat_cv_seragam.py --manifest PATH --keluaran PATH
Hasil: outputs/cv_seragam/agregat_cv_seragam.json
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAN_LAMA = ROOT / "outputs" / "cv" / "manifest_cv.json"
MAN_SERAGAM = ROOT / "outputs" / "cv_seragam" / "manifest_cv_seragam.json"
OUT = ROOT / "outputs" / "cv_seragam" / "agregat_cv_seragam.json"
FOLDS = [1, 2, 3, 4, 5]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
TUNGGAL = ["l1", "gm", "entropy"]
N_UJI = 227
DDOF = 1
NAMA = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi", "seragam": "Bobot seragam"}


def klasifikasi(selisih, batas):
    if selisih > batas + 1e-12:
        return "Per-rasio unggul"
    if selisih < -batas - 1e-12:
        return "seragam unggul"
    return "setara"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=None, help="mode uji: manifest seragam tiruan")
    p.add_argument("--keluaran", default=None, help="mode uji: path JSON keluaran")
    a = p.parse_args()
    uji = a.manifest is not None
    if uji and not a.keluaran:
        raise SystemExit("mode uji wajib memakai --keluaran di luar outputs/")

    lama = json.load(open(MAN_LAMA, encoding="utf-8"))["unit"]
    ser = json.load(open(a.manifest or MAN_SERAGAM, encoding="utf-8"))["unit"]
    ok = {k: v for k, v in ser.items() if v.get("status") in ("selesai", "disalin_dari_per_rasio")}
    if len(ok) != 35:
        raise SystemExit(f"[BERHENTI] butuh 35/35 sel seragam, baru {len(ok)}. Agregat tidak ditulis.")
    disalin = sorted(k for k, v in ok.items() if v["status"] == "disalin_dari_per_rasio")

    def benar(src, f, m, r):
        u = src[f"fold{f}/{m}/{r}"]
        assert u["test"]["total"] == N_UJI
        return u["test"]["benar"]

    hasil = {}
    for r in RATIOS:
        pr = np.array([benar(lama, f, "per_rasio", r) for f in FOLDS]) / N_UJI * 100
        sg = np.array([benar(ok, f, "seragam", r) for f in FOLDS]) / N_UJI * 100
        d = pr - sg
        selisih = float(pr.mean() - sg.mean())
        b_utama = float(np.sqrt(pr.std(ddof=DDOF) ** 2 + sg.std(ddof=DDOF) ** 2))
        b_pas = float(d.std(ddof=DDOF))
        tot = {m: sum(benar(lama, f, m, r) for f in FOLDS) for m in TUNGGAL}
        tot["seragam"] = sum(benar(ok, f, "seragam", r) for f in FOLDS)
        terendah = min(tot.values())
        hasil[f"{r}%"] = {
            "per_rasio_per_fold": [float(x) for x in pr], "seragam_per_fold": [float(x) for x in sg],
            "mean_per_rasio": float(pr.mean()), "std_per_rasio": float(pr.std(ddof=DDOF)),
            "mean_seragam": float(sg.mean()), "std_seragam": float(sg.std(ddof=DDOF)),
            "selisih_pp": selisih, "selisih_per_fold_pp": [float(x) for x in d],
            "batas_utama_pp": b_utama, "klasifikasi_utama": klasifikasi(selisih, b_utama),
            "batas_pelengkap_pp": b_pas, "klasifikasi_pelengkap": klasifikasi(selisih, b_pas),
            "fold_positif": int((d > 1e-9).sum()), "fold_nol": int((abs(d) <= 1e-9).sum()),
            "fold_negatif": int((d < -1e-9).sum()), "abs_selisih_mencapai_2pp": bool(abs(selisih) >= 2.0),
            "seragam_terburuk_vs_L1_GM_Ent": tot["seragam"] <= terendah,
            "terburuk_di_antara_4": [NAMA[m] for m in tot if tot[m] == terendah],
            "mean_kriteria_tunggal": {NAMA[m]: tot[m] / (5 * N_UJI) * 100 for m in TUNGGAL},
        }

    print("=" * 104)
    print("PER-RASIO vs BOBOT SERAGAM, CV 5 FOLD (rencana CLAUDE.md butir 19, commit 5a76aac)" + ("  [MODE UJI]" if uji else ""))
    print("=" * 104)
    print(f"sel disalin dari Per-rasio (mask identik): {disalin or 'tidak ada'}")
    print(f"{'rasio':>5} {'PR':>13} {'seragam':>13} {'selisih':>8} {'b.utama':>8} {'kelas utama':>17} "
          f"{'b.pas':>6} {'kelas pelengkap':>17} {'+/0/-':>6} {'>=2pp':>6} {'ser terburuk':>12}")
    for r in RATIOS:
        v = hasil[f"{r}%"]
        print(f"{r:>4}% {v['mean_per_rasio']:6.2f}+/-{v['std_per_rasio']:4.2f} {v['mean_seragam']:6.2f}+/-{v['std_seragam']:4.2f} "
              f"{v['selisih_pp']:+8.2f} {v['batas_utama_pp']:8.2f} {v['klasifikasi_utama']:>17} {v['batas_pelengkap_pp']:6.2f} "
              f"{v['klasifikasi_pelengkap']:>17} {v['fold_positif']}/{v['fold_nol']}/{v['fold_negatif']:<2} "
              f"{str(v['abs_selisih_mencapai_2pp']):>6} {str(v['seragam_terburuk_vs_L1_GM_Ent']):>12}")
    print("\nPer fold (Per-rasio dikurangi seragam, pp):")
    for r in RATIOS:
        print(f"  {r:>3}%: " + " ".join(f"{x:+.2f}" for x in hasil[f"{r}%"]["selisih_per_fold_pp"]))

    keluaran = {"deskripsi": "Per-rasio vs bobot seragam pada CV 5 fold MobileNetV2 (CLAUDE.md butir 19). Fakta saja.",
                "rencana_dikunci": "commit 5a76aac, 2026-11-23 12:05:40", "dibuat": datetime.now().isoformat(timespec="seconds"),
                "mode_uji": uji, "ddof": DDOF, "citra_uji_per_fold": N_UJI,
                "aturan": ("di dalam batas bila |selisih| <= batas, Per-rasio unggul bila selisih > batas, seragam unggul "
                           "bila selisih < -batas, selain itu setara. Seri terburuk dihitung terburuk."),
                "sel_disalin_dari_per_rasio": disalin, "per_rasio": hasil}
    path = Path(a.keluaran) if uji else OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {path}")


if __name__ == "__main__":
    main()
