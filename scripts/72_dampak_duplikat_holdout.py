"""
72_dampak_duplikat_holdout.py - Dampak kebocoran duplikat pada hasil hold-out
5 seed yang dipakai paper. MURNI EVALUASI, tanpa training.

Latar belakang (CLAUDE.md Bagian 8 butir 17, temuan 2026-10-13): 25 grup citra
identik byte per byte (SHA-256) di 1.161 citra dataset_split/. Enam citra uji
punya kembaran identik di data latih atau validasi. Skrip ini menghitung ulang
akurasi test setiap checkpoint Tabel II pada:
    - 175 citra uji penuh (angka paper sekarang), dan
    - 169 citra uji, setelah membuang 6 citra yang punya kembaran di latih/val.

Checkpoint: kumpulan yang SAMA dengan agregat 5 seed (fungsi kumpulkan() di
scripts/70_agregat_lima_seed.py): kontrol 0%, L1, GM, Entropi, bobot seragam,
formula aktif per rasio, 7 rasio x 5 seed (42, 123, 2024, 7, 99). Bobot seragam
10% = formula aktif 10% (model identik). Val-selected diturunkan dengan aturan
yang sama dengan agregat (pemilihan dari validasi seed 42 lama, seri dirata-rata).

Satu forward pass per checkpoint pada 175 citra (transform evaluasi, tanpa
augmentasi, num_workers=0). Versi 169 dihitung dari prediksi yang sama dengan
membuang 6 citra. Akurasi 175 wajib sama persis dengan agregat (cek konsistensi).
Peringkat dibandingkan dari jumlah total citra benar 5 seed (bilangan bulat).

Hasil: outputs/dampak_duplikat_holdout.json
Jalankan:
    venv/Scripts/python.exe -u scripts/72_dampak_duplikat_holdout.py > logs/72_dampak_duplikat_holdout.log 2>&1
"""

import sys
import os
import json
import hashlib
import importlib.util
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import CFG
from src.dataset import get_transforms
from src.model import load_checkpoint

_spec = importlib.util.spec_from_file_location(
    "_skrip_70", os.path.join(os.path.dirname(os.path.abspath(__file__)), "70_agregat_lima_seed.py"))
_mod70 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod70)

SEEDS = _mod70.SEEDS
RATIOS = [10, 20, 30, 40, 50, 60, 70]
KRITERIA = ["l1", "gm", "entropy"]
METODE_TABEL = ["l1", "gm", "entropy", "seragam", "per_rasio"]
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
OUTPUT_PATH = CFG.OUTPUT_DIR / "dampak_duplikat_holdout.json"
DDOF = 1
BOCOR_DIHARAPKAN = {
    ("Gray_Leaf_Spot_Corn", "DSC_0576.JPG"), ("Gray_Leaf_Spot_Corn", "DSC_1390.JPG"),
    ("Gray_Leaf_Spot_Corn", "image_65.JPG"), ("Leaf_Blast_Rice", "Leaf_blast  (16).jpg"),
    ("Leaf_Blast_Rice", "Leaf_blast  (172).jpg"), ("Mosaic_Sugarcane", "mosaic (408).jpeg"),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cari_citra_uji_bocor():
    hash_latih_val = set()
    for sp in ("train", "val"):
        for k in CFG.CLASS_NAMES:
            d = SPLIT_DIR / sp / k
            for n in os.listdir(d):
                hash_latih_val.add(sha256(d / n))
    test_ds = datasets.ImageFolder(SPLIT_DIR / "test", transform=get_transforms("test"))
    bocor = []
    for i, (p, _) in enumerate(test_ds.samples):
        if sha256(p) in hash_latih_val:
            bocor.append(i)
    nama = {(CFG.CLASS_NAMES[test_ds.targets[i]], os.path.basename(test_ds.samples[i][0])) for i in bocor}
    assert nama == BOCOR_DIHARAPKAN, f"Citra bocor tidak sesuai temuan: {nama}"
    return test_ds, bocor


def prediksi(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.extend(model(x).argmax(dim=1).tolist())
    return np.array(out)


def ringkas(benar_per_seed, n):
    a = np.array([benar_per_seed[s] / n * 100 for s in SEEDS])
    return {"per_seed_persen": {s: float(v) for s, v in zip(SEEDS, a)},
            "mean": float(a.mean()), "std_ddof1": float(a.std(ddof=DDOF)),
            "benar_total_5seed": int(sum(benar_per_seed[s] for s in SEEDS))}


def peringkat(benar_total):
    # 1 = terbaik, seri berbagi peringkat terbaik
    return {m: 1 + sum(1 for v in benar_total.values() if v > benar_total[m]) for m in benar_total}


def kurva(means, kontrol_mean):
    xs = np.array(RATIOS, dtype=float)
    ys = np.array([means[r] for r in RATIOS])
    reg = stats.linregress(xs, ys)
    return {"mean_10_70": float(ys.mean()), "worst_drop_vs_kontrol": float(kontrol_mean - ys.min()),
            "slope": float(reg.slope), "r2": float(reg.rvalue ** 2)}


def main():
    torch.set_num_threads(4)
    device = torch.device("cpu")
    data, _, _, _, _ = _mod70.kumpulkan(lengkap_wajib=True)
    agr = json.load(open(CFG.OUTPUT_DIR / "agregat_lima_seed.json", encoding="utf-8"))

    test_ds, bocor = cari_citra_uji_bocor()
    labels = np.array(test_ds.targets)
    simpan = np.ones(len(labels), dtype=bool)
    simpan[bocor] = False
    n_full, n_bersih = len(labels), int(simpan.sum())
    print(f"[DATA] citra uji: {n_full} | dibuang (punya kembaran identik di latih/val): {len(bocor)} | sisa: {n_bersih}")
    for i in bocor:
        print(f"       - {CFG.CLASS_NAMES[labels[i]]}: {os.path.basename(test_ds.samples[i][0])}")
    loader = DataLoader(test_ds, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=0)

    # Daftar checkpoint
    tugas = [("kontrol", 0)] + [(m, r) for m in KRITERIA + ["per_rasio"] for r in RATIOS] + \
            [("seragam", r) for r in RATIOS if r != 10]
    benar = defaultdict(dict)   # (metode, rasio) -> seed -> (benar175, benar169)
    cache = {}
    for m, r in tugas:
        for s in SEEDS:
            e = data[m][r][s]
            ck = e["checkpoint"]
            if ck not in cache:
                model, _ = load_checkpoint(CFG.CHECKPOINT_DIR / ck, device)
                pred = prediksi(model, loader)
                cache[ck] = (int((pred == labels).sum()), int((pred[simpan] == labels[simpan]).sum()))
            b175, b169 = cache[ck]
            assert abs(b175 / n_full - e["accuracy"]) < 1e-9, (m, r, s, b175, e["accuracy"])
            benar[(m, r)][s] = (b175, b169)
            print(f"[OK] {m} {r}% seed={s}: 175 -> {b175 / n_full * 100:.2f}% | 169 -> {b169 / n_bersih * 100:.2f}% "
                  f"| {ck}", flush=True)
    for s in SEEDS:  # seragam 10% = formula aktif 10%
        benar[("seragam", 10)][s] = benar[("per_rasio", 10)][s]

    def versi(idx, n):
        hasil = {m: {} for m in METODE_TABEL + ["val_selected"]}
        for m in METODE_TABEL:
            for r in RATIOS:
                hasil[m][r] = ringkas({s: benar[(m, r)][s][idx] for s in SEEDS}, n)
        for r in RATIOS:
            pem = agr["val_selected_pemilihan"][f"{r}%"]["pemenang_validasi"]
            per_seed = {s: float(np.mean([benar[(k, r)][s][idx] for k in pem])) for s in SEEDS}
            hasil["val_selected"][r] = ringkas(per_seed, n)
            hasil["val_selected"][r]["pemenang_validasi"] = pem
        kontrol = ringkas({s: benar[("kontrol", 0)][s][idx] for s in SEEDS}, n)
        return hasil, kontrol

    v175, k175 = versi(0, n_full)
    v169, k169 = versi(1, n_bersih)
    # cek: versi 175 sama dengan agregat
    for m in METODE_TABEL + ["val_selected"]:
        for r in RATIOS:
            assert abs(v175[m][r]["mean"] - agr["per_metode"][m][f"{r}%"]["mean"]) < 1e-9, (m, r)
    assert abs(k175["mean"] - agr["kontrol_rasio0"]["mean"]) < 1e-9

    # Tabel ringkas
    nama = {"l1": "L1", "gm": "GM", "entropy": "Entropi", "seragam": "Seragam", "per_rasio": "Per-rasio",
            "val_selected": "Val-sel"}
    print(f"\n{'=' * 100}\nAKURASI TEST: 175 citra vs 169 citra (mean ± std ddof=1, 5 seed), selisih = 169 - 175\n{'=' * 100}")
    print(f"Kontrol 0%: 175 {k175['mean']:.2f} ± {k175['std_ddof1']:.2f} | 169 {k169['mean']:.2f} ± {k169['std_ddof1']:.2f} "
          f"| selisih {k169['mean'] - k175['mean']:+.2f} pp")
    selisih_semua = []
    for r in RATIOS:
        print(f"\n-- Rasio {r}% --")
        for m in METODE_TABEL + ["val_selected"]:
            a, b = v175[m][r], v169[m][r]
            d = b["mean"] - a["mean"]
            print(f"  {nama[m]:<10} 175: {a['mean']:6.2f} ± {a['std_ddof1']:.2f} | 169: {b['mean']:6.2f} ± {b['std_ddof1']:.2f} | {d:+.2f} pp")
            selisih_semua.append((abs(d), d, m, r, "mean"))
            for s in SEEDS:
                ds = b["per_seed_persen"][s] - a["per_seed_persen"][s]
                selisih_semua.append((abs(ds), ds, m, r, f"seed {s}"))
    terbesar_mean = max(x for x in selisih_semua if x[4] == "mean")
    terbesar_seed = max(x for x in selisih_semua if x[4] != "mean")

    # Peringkat
    berubah = []
    rank_info = {}
    for r in RATIOS:
        t175 = {m: v175[m][r]["benar_total_5seed"] for m in METODE_TABEL}
        t169 = {m: v169[m][r]["benar_total_5seed"] for m in METODE_TABEL}
        p175, p169 = peringkat(t175), peringkat(t169)
        c175 = {m: t175[m] for m in KRITERIA + ["per_rasio"]}
        c169 = {m: t169[m] for m in KRITERIA + ["per_rasio"]}
        q175, q169 = peringkat(c175), peringkat(c169)
        rank_info[f"{r}%"] = {"peringkat_5_metode_175": p175, "peringkat_5_metode_169": p169,
                              "peringkat_4_kriteria_175": q175, "peringkat_4_kriteria_169": q169}
        if p175 != p169:
            berubah.append((r, p175, p169))

    # H1 dan H2
    def h1(v):
        hasil = {}
        for r in RATIOS:
            c = {m: v[m][r]["benar_total_5seed"] for m in KRITERIA + ["per_rasio"]}
            a5 = {m: v[m][r]["benar_total_5seed"] for m in METODE_TABEL}
            hasil[f"{r}%"] = {"per_rasio_terburuk_di_4_kriteria": c["per_rasio"] == min(c.values()),
                              "per_rasio_terburuk_di_5_metode": a5["per_rasio"] == min(a5.values())}
        return hasil
    def h2(v, kontrol):
        kv = {m: kurva({r: v[m][r]["mean"] for r in RATIOS}, kontrol["mean"]) for m in METODE_TABEL + ["val_selected"]}
        paling_landai = max(kv, key=lambda m: kv[m]["slope"])
        return kv, paling_landai
    h1_175, h1_169 = h1(v175), h1(v169)
    k175v, landai175 = h2(v175, k175)
    k169v, landai169 = h2(v169, k169)

    print(f"\n{'=' * 100}\nRINGKASAN\n{'=' * 100}")
    print(f"Selisih mean terbesar: {terbesar_mean[1]:+.2f} pp ({nama[terbesar_mean[2]]} {terbesar_mean[3]}%)")
    print(f"Selisih per seed terbesar: {terbesar_seed[1]:+.2f} pp ({nama[terbesar_seed[2]]} {terbesar_seed[3]}% {terbesar_seed[4]})")
    print(f"Peringkat 5 metode Tabel II berubah di: {[b[0] for b in berubah] or 'TIDAK ADA'}")
    for r, a, b in berubah:
        print(f"   {r}%: 175 {a} -> 169 {b}")
    print("H1 per-rasio terburuk di antara 4 kriteria (175 / 169):",
          {r: (h1_175[r]['per_rasio_terburuk_di_4_kriteria'], h1_169[r]['per_rasio_terburuk_di_4_kriteria']) for r in h1_175})
    print("H1 per-rasio terburuk di antara 5 metode (175 / 169):",
          {r: (h1_175[r]['per_rasio_terburuk_di_5_metode'], h1_169[r]['per_rasio_terburuk_di_5_metode']) for r in h1_175})
    print(f"H2 slope paling landai: 175 -> {nama[landai175]} | 169 -> {nama[landai169]}")
    print(f"{'Metode':<10}{'slope175':>10}{'slope169':>10}{'mean175':>9}{'mean169':>9}{'worst175':>9}{'worst169':>9}{'R2_175':>8}{'R2_169':>8}")
    for m in METODE_TABEL + ["val_selected"]:
        a, b = k175v[m], k169v[m]
        print(f"{nama[m]:<10}{a['slope']:10.4f}{b['slope']:10.4f}{a['mean_10_70']:9.2f}{b['mean_10_70']:9.2f}"
              f"{a['worst_drop_vs_kontrol']:9.2f}{b['worst_drop_vs_kontrol']:9.2f}{a['r2']:8.2f}{b['r2']:8.2f}")

    keluaran = {
        "deskripsi": ("Dampak 6 citra uji yang punya kembaran identik (SHA-256) di latih/val pada hasil hold-out "
                      "5 seed. Evaluasi saja. 175 = angka paper, 169 = tanpa 6 citra itu."),
        "citra_uji_dibuang": sorted(f"{CFG.CLASS_NAMES[labels[i]]}/{os.path.basename(test_ds.samples[i][0])}" for i in bocor),
        "n_test_penuh": n_full, "n_test_bersih": n_bersih, "seeds": SEEDS, "ddof_std": DDOF,
        "kontrol": {"175": k175, "169": k169},
        "per_metode": {m: {f"{r}%": {"175": v175[m][r], "169": v169[m][r],
                                     "selisih_mean_pp": v169[m][r]["mean"] - v175[m][r]["mean"]} for r in RATIOS}
                       for m in METODE_TABEL + ["val_selected"]},
        "selisih_mean_terbesar": {"pp": terbesar_mean[1], "metode": terbesar_mean[2], "rasio": terbesar_mean[3]},
        "selisih_per_seed_terbesar": {"pp": terbesar_seed[1], "metode": terbesar_seed[2], "rasio": terbesar_seed[3],
                                      "seed": terbesar_seed[4]},
        "peringkat": rank_info,
        "peringkat_5_metode_berubah_di": [b[0] for b in berubah],
        "h1": {"175": h1_175, "169": h1_169},
        "h2": {"175": {"kurva": k175v, "paling_landai": landai175}, "169": {"kurva": k169v, "paling_landai": landai169}},
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
