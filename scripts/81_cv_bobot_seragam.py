"""
81_cv_bobot_seragam.py - Bobot seragam (w_L1 = w_GM = w_Ent = 1/3) pada CV 5 fold
MobileNetV2, sebagai pembanding Per-rasio untuk VERSI JURNAL (CLAUDE.md butir 19,
rencana dikunci commit 5a76aac sebelum skrip ini ditulis). Hasil tesis tidak berubah.

PROTOKOL IDENTIK SKRIP 73: fungsi jalankan_unit, cek_holdout, status_unit, evaluasi
DIIMPOR dari skrip 73, tidak ditulis ulang. Baseline per fold dan skor kriteria per fold
dibaca dari CV lama (checkpoints/cv/fold{f}/, SHA-256 dicocokkan dengan manifest lama).
Mask seragam = get_pruning_mask(compute_importance_scores(l1, gm, ent, 1/3, 1/3, 1/3), r).

UJI REGRESI (mode --siapkan, tanpa training), BERHENTI bila ada yang gagal:
  1. SHA-256 baseline fold, skor fold, dan checkpoint Per-rasio lama cocok dengan manifest lama.
  2. Skor L1, GM-Ekspansi, Entropi dihitung ULANG dari baseline fold (kalibrasi entropi dari
     latih fold) dan harus identik dengan skor tersimpan.
  3. Bobot Per-rasio dihitung ULANG dari akurasi validasi di manifest lama (fungsi skrip 44)
     dan harus identik dengan bobot tersimpan.
  4. Mask Per-rasio yang dihitung ulang harus IDENTIK dengan mask yang dipakai CV lama.
     Mask lama dipulihkan dari checkpoint Per-rasio lama: setiap channel checkpoint
     dicocokkan ke channel baseline fold terdekat (bobot konvolusi ekspansi dan depthwise,
     jarak Euclidean). Pencocokan dianggap sah bila jarak terdekat kedua jauh lebih besar.
  5. Jumlah parameter model seragam sama dengan Per-rasio pada rasio yang sama.
  Lalu mask seragam dibandingkan dengan mask Per-rasio per sel. Sel identik tidak dilatih,
  hasilnya disalin dari Per-rasio dengan catatan.

PENYIMPANAN (tidak menimpa CV lama): checkpoints/cv_seragam/fold{f}/seragam_{r}pct_fold{f}.pth,
mask per run checkpoints/cv_seragam/fold{f}/mask_seragam_{r}pct_fold{f}.pt (SHA di manifest),
outputs/cv_seragam/manifest_cv_seragam.json. Hold-out (snapshot skrip 73) dan CV lama (SHA
manifest lama dan seluruh berkas checkpoints/cv) dicocokkan di awal dan akhir sesi.

PERINTAH (dari root proyek):
    venv/Scripts/python.exe -u scripts/81_cv_bobot_seragam.py --siapkan > logs/81_cv_seragam_siapkan.log 2>&1
    venv/Scripts/python.exe -u scripts/81_cv_bobot_seragam.py --uji DIR --epochs 1 --hanya 1:40
    venv/Scripts/python.exe -u scripts/81_cv_bobot_seragam.py > logs/81_cv_seragam_sesi.log 2>&1
"""

import os
import sys
import json
import time
import hashlib
import argparse
import importlib.util
from pathlib import Path
from datetime import datetime

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

import torch

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint, count_parameters
from src.pruning import compute_l1_scores, compute_entropy_scores, compute_importance_scores, get_pruning_mask


def _impor(nama_file, alias):
    spec = importlib.util.spec_from_file_location(alias, ROOT / "scripts" / nama_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m73 = _impor("73_cv_lima_fold.py", "_skrip_73")
_m43 = _m73._mod43
_m44 = _m73._mod44

FOLDS = [1, 2, 3, 4, 5]
RATIOS = [10, 20, 30, 40, 50, 60, 70]
SEED = 42
EPOCHS = CFG.BASELINE_EPOCHS
CV_LAMA_CKPT = CFG.CHECKPOINT_DIR / "cv"
CV_LAMA_MAN = CFG.OUTPUT_DIR / "cv" / "manifest_cv.json"
CKPT_ASLI = CFG.CHECKPOINT_DIR / "cv_seragam"
OUT_ASLI = CFG.OUTPUT_DIR / "cv_seragam"
SERAGAM = 1 / 3
#   Catatan: syarat awal "margin >= 5" (jarak terdekat kedua / terdekat) dipasang sebelum uji
#   pertama, gagal di 4 sel, dan diganti tiga syarat (unik, urut naik, mask identik) SETELAH uji
#   pertama dan SEBELUM training apa pun (CLAUDE.md butir 19). Margin tetap dicetak sebagai informasi.


def sha(p):
    return _m73.sha256_file(p)


def snapshot_cv_lama():
    """SHA manifest lama dan seluruh berkas di checkpoints/cv (bukti CV lama tidak tersentuh)."""
    berkas = sorted(p for p in CV_LAMA_CKPT.rglob("*") if p.is_file())
    isi = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in berkas}
    isi["outputs/cv/manifest_cv.json"] = sha(CV_LAMA_MAN)
    return isi


def pulihkan_keep(base_sd, old_sd):
    """Indeks channel baseline yang dipertahankan di checkpoint lama, per lapisan berekspansi
    (features.2 sampai features.17). Mengembalikan daftar tensor indeks, margin minimum
    (jarak terdekat kedua / terdekat, hanya informasi), dan apakah indeks hasil pencocokan
    unik serta urut naik di setiap lapisan (apply_pruning menyusun channel yang dipertahankan
    dalam urutan indeks naik)."""
    keep, margin, unik_urut = [], float("inf"), True
    for b in range(2, 18):
        vb = torch.cat([base_sd[f"features.{b}.conv.0.0.weight"].flatten(1),
                        base_sd[f"features.{b}.conv.1.0.weight"].flatten(1)], 1)
        vp = torch.cat([old_sd[f"features.{b}.conv.0.0.weight"].flatten(1),
                        old_sd[f"features.{b}.conv.1.0.weight"].flatten(1)], 1)
        d = torch.cdist(vp, vb)
        s = d.sort(1).values
        margin = min(margin, float((s[:, 1] / s[:, 0].clamp_min(1e-12)).min()))
        idx = d.argmin(1)
        unik_urut &= bool((idx[1:] > idx[:-1]).all()) and len(set(idx.tolist())) == len(idx)
        keep.append(idx)
    return keep, margin, unik_urut


def siapkan(man_lama, verbose=True):
    """Uji regresi 1-5 dan perbandingan mask. Mengembalikan konteks (skor, baseline, mask)."""
    gagal = []
    ctx = {"baseline": {}, "mask": {}, "identik": {}, "params": {}}
    for f in range(1, 6):
        fold_dir = _m73.CV_DATA / f"fold{f}"
        info = man_lama["fold"][f"fold{f}"]
        p_base = CV_LAMA_CKPT / f"fold{f}" / f"baseline_fold{f}.pth"
        p_skor = CV_LAMA_CKPT / f"fold{f}" / f"skor_fold{f}.pt"
        if sha(p_base) != man_lama["unit"][f"fold{f}/baseline/0"]["sha256"]:
            gagal.append(f"fold{f}: SHA baseline tidak cocok")
        if sha(p_skor) != info["skor"]["sha256"]:
            gagal.append(f"fold{f}: SHA skor tidak cocok")
        skor = torch.load(p_skor, map_location="cpu", weights_only=False)
        base, _ = load_checkpoint(p_base, torch.device("cpu"))
        base.eval()
        ctx["baseline"][f] = base

        # (2) skor dihitung ulang
        loaders, _ = get_dataloaders(fold_dir)
        ulang = {"l1": compute_l1_scores(base), "gm": _m43.hitung_skor_gm_ekspansi_semua_layer(base),
                 "entropy": compute_entropy_scores(base, loaders["train"], torch.device("cpu"),
                                                   samples_per_class=20, seed=CFG.SEED)}
        for k in ("l1", "gm", "entropy"):
            if set(ulang[k]) != set(skor[k]) or any(not torch.equal(ulang[k][i], skor[k][i]) for i in skor[k]):
                gagal.append(f"fold{f}: skor {k} hasil hitung ulang berbeda dari skor tersimpan")

        # (3) bobot dihitung ulang dari validasi manifest lama
        akurasi_val = {f"{r}%": {kk: man_lama["unit"][f"fold{f}/{k}/{r}"]["val"]["accuracy"]
                                 for k, kk in (("l1", "l1"), ("gm", "gm"), ("entropy", "entropi"))} for r in RATIOS}
        bobot = _m44.hitung_bobot_per_rasio(akurasi_val)
        if bobot != info["bobot_per_rasio"]:
            gagal.append(f"fold{f}: bobot hasil hitung ulang berbeda dari bobot tersimpan")

        imp_ser = compute_importance_scores(skor["l1"], skor["gm"], skor["entropy"], w1=SERAGAM, w2=SERAGAM, w3=SERAGAM)
        base_sd = torch.load(p_base, map_location="cpu", weights_only=False)["model_state_dict"]
        for r in RATIOS:
            w = info["bobot_per_rasio"][f"{r}%"]
            m_pr = get_pruning_mask(compute_importance_scores(skor["l1"], skor["gm"], skor["entropy"],
                                                              w1=w["w_l1"], w2=w["w_gm"], w3=w["w_entropi"]), r / 100)
            m_ser = get_pruning_mask(imp_ser, r / 100)
            # (1) dan (4) mask per-rasio vs checkpoint lama
            u_lama = man_lama["unit"][f"fold{f}/per_rasio/{r}"]
            p_old = ROOT / u_lama["checkpoint"]
            if sha(p_old) != u_lama["sha256"]:
                gagal.append(f"fold{f} {r}%: SHA checkpoint per_rasio lama tidak cocok")
            old_sd = torch.load(p_old, map_location="cpu", weights_only=False)["model_state_dict"]
            keep_lama, margin, unik_urut = pulihkan_keep(base_sd, old_sd)
            sama = all(torch.equal(torch.where(m_pr[i])[0], keep_lama[i]) for i in range(16))
            # Tiga syarat pencocokan (keputusan penulis 2026-11-23, menggantikan syarat margin >= 5,
            # CLAUDE.md butir 19): kandidat terdekat unik, urut naik per lapisan, mask identik.
            if not unik_urut:
                gagal.append(f"fold{f} {r}%: hasil pencocokan channel tidak unik atau tidak urut naik")
            if not sama:
                gagal.append(f"fold{f} {r}%: mask Per-rasio hasil hitung ulang TIDAK identik dengan CV lama")
            # (5) jumlah channel per lapisan sama -> parameter sama
            n_pr = [int(m_pr[i].sum()) for i in range(16)]
            n_ser = [int(m_ser[i].sum()) for i in range(16)]
            if n_pr != n_ser:
                gagal.append(f"fold{f} {r}%: jumlah channel per lapisan seragam berbeda dari Per-rasio")
            identik = all(torch.equal(m_pr[i], m_ser[i]) for i in range(16))
            beda = sum(int((m_pr[i] != m_ser[i]).sum()) for i in range(16)) // 2
            ctx["mask"][(f, r)] = m_ser
            ctx["identik"][(f, r)] = identik
            ctx["params"][(f, r)] = u_lama["num_params"]
            if verbose:
                print(f"[REGRESI] fold{f} {r}%: mask Per-rasio = CV lama: {sama} | unik dan urut naik: {unik_urut} "
                      f"(margin informasi {margin:.1f}) | "
                      f"seragam vs Per-rasio: {'IDENTIK, dilewati' if identik else f'{beda} channel ditukar'}", flush=True)
    return ctx, gagal


def estimasi_menit(man_lama, r):
    d = [man_lama["unit"][f"fold{f}/per_rasio/{r}"]["durasi_training_detik"] / 60 for f in FOLDS]
    return sum(d) / len(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--siapkan", action="store_true")
    p.add_argument("--uji", default=None)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--hanya", default=None, help="mode uji: fold:rasio, mis. 1:40")
    a = p.parse_args()
    if (a.epochs != EPOCHS or a.hanya) and not a.uji:
        raise SystemExit("--epochs selain 30 dan --hanya hanya boleh dipakai dengan --uji")

    man_lama = json.load(open(CV_LAMA_MAN, encoding="utf-8"))
    assert sum(1 for v in man_lama["unit"].values() if v.get("status") == "selesai") == 150
    _m73.cek_holdout("AWAL")
    snap_awal = snapshot_cv_lama()
    print(f"[CV LAMA] {len(snap_awal)} berkas dicatat SHA-256 (manifest lama dan checkpoints/cv)", flush=True)

    ctx_siap, gagal = siapkan(man_lama, verbose=a.siapkan or a.uji is None)
    if gagal:
        print("\n[GAGAL] uji regresi:")
        for g in gagal:
            print("   ", g)
        raise SystemExit("[BERHENTI] Uji regresi gagal. Tidak ada training yang dijalankan.")
    dilewati = [k for k, v in ctx_siap["identik"].items() if v]
    dilatih = [k for k, v in ctx_siap["identik"].items() if not v]
    est = sum(estimasi_menit(man_lama, r) for (_, r) in dilatih)
    print(f"\n[REGRESI] LOLOS semua: SHA, skor hitung ulang, bobot hitung ulang, mask Per-rasio = CV lama, "
          f"jumlah channel seragam = Per-rasio (35 sel).")
    print(f"[RENCANA] sel dilewati (mask identik): {dilewati or 'tidak ada'} | run dilatih: {len(dilatih)} | "
          f"estimasi {est:.0f} menit ({est / 60:.1f} jam, dari durasi Per-rasio CV lama)", flush=True)
    if a.siapkan:
        _m73.cek_holdout("AKHIR")
        return

    uji = a.uji is not None
    ckpt_dir = Path(a.uji) / "checkpoints" if uji else CKPT_ASLI
    out_dir = Path(a.uji) / "outputs" if uji else OUT_ASLI
    akar = [ckpt_dir, out_dir]
    for d_ in akar:
        d_.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest_cv_seragam.json"
    man = json.load(open(man_path, encoding="utf-8")) if man_path.exists() else {
        "deskripsi": "Bobot seragam 1/3 pada CV 5 fold MobileNetV2 (CLAUDE.md butir 19, untuk versi jurnal). "
                     "Protokol identik skrip 73 (fungsi diimpor).",
        "rencana_dikunci": "commit 5a76aac, 2026-11-23 12:05:40", "dibuat": datetime.now().isoformat(timespec="seconds"),
        "unit": {}, "sesi": []}
    sesi = {"mulai": datetime.now().isoformat(timespec="seconds"), "unit_dikerjakan": []}
    man["sesi"].append(sesi)
    # sel identik: salin dari Per-rasio lama
    for (f, r) in dilewati:
        u = man_lama["unit"][f"fold{f}/per_rasio/{r}"]
        man["unit"][f"fold{f}/seragam/{r}"] = {"status": "disalin_dari_per_rasio", "fold": f, "metode": "seragam",
                                              "rasio_persen": r, "val": u["val"], "test": u["test"],
                                              "num_params": u["num_params"],
                                              "catatan": "mask seragam identik dengan mask Per-rasio, tidak dilatih"}
    _m73.tulis_json_atomik(man, man_path, akar)

    ctx = {"ckpt_dir": ckpt_dir, "device": torch.device("cpu"), "epochs": a.epochs, "akar": akar, "uji": uji,
           "baseline": ctx_siap["baseline"], "mask": {(f, "seragam", r): m for (f, r), m in ctx_siap["mask"].items()},
           "sha_skrip": sha(Path(__file__))}
    daftar = sorted(dilatih)
    if a.hanya:
        f_, r_ = a.hanya.split(":")
        daftar = [x for x in daftar if x == (int(f_), int(r_))]
    _m73.tahan_standby()
    t0 = time.time()
    for (f, r) in daftar:
        st, path = _m73.status_unit(man, ckpt_dir, f, "seragam", r, akar)
        if st == "selesai":
            continue
        print(f"\n>>> fold{f}/seragam/{r} | sesi berjalan {(time.time() - t0) / 60:.1f} menit", flush=True)
        # Mask disimpan sebagai berkas tersendiri (keputusan penulis 2026-11-23) supaya verifikasi
        # berikutnya tidak perlu memulihkan mask dari checkpoint.
        mask = ctx["mask"][(f, "seragam", r)]
        p_mask = ckpt_dir / f"fold{f}" / f"mask_seragam_{r}pct_fold{f}.pt"
        _m73.pastikan_dalam(p_mask, akar)
        p_mask.parent.mkdir(parents=True, exist_ok=True)
        if p_mask.exists():
            lama = torch.load(p_mask, map_location="cpu", weights_only=False)
            if set(lama) != set(mask) or any(not torch.equal(lama[i], mask[i]) for i in mask):
                raise SystemExit(f"[BERHENTI] {p_mask.name} sudah ada tetapi isinya berbeda dari mask hasil hitung.")
        else:
            tmp = p_mask.with_name(p_mask.name + ".tmp")
            torch.save({i: m.clone() for i, m in mask.items()}, tmp)
            os.replace(tmp, p_mask)
        sha_mask = sha(p_mask)
        hasil = _m73.jalankan_unit(f, "seragam", r, path, ctx)
        hasil["mask_berkas"] = str(p_mask.relative_to(akar[1].parent if uji else ROOT)).replace("\\", "/")
        hasil["mask_sha256"] = sha_mask
        hasil["bobot"] = {"w_l1": SERAGAM, "w_gm": SERAGAM, "w_entropi": SERAGAM}
        hasil["sha256_skrip_73"] = sha(ROOT / "scripts" / "73_cv_lima_fold.py")
        hasil["catatan"] = "waktu inferensi tidak diukur, protokol identik skrip 73"
        if hasil["num_params"] != ctx_siap["params"][(f, r)]:
            raise SystemExit(f"[BERHENTI] jumlah parameter fold{f} {r}% berbeda dari Per-rasio")
        man["unit"][f"fold{f}/seragam/{r}"] = hasil
        sesi["unit_dikerjakan"].append(f"fold{f}/seragam/{r}")
        _m73.tulis_json_atomik(man, man_path, akar)
        print(f"[HASIL] fold{f}/seragam/{r}: val {hasil['val']['accuracy'] * 100:.2f}% | test "
              f"{hasil['test']['accuracy'] * 100:.2f}% | {hasil['durasi_training_detik'] / 60:.1f} menit", flush=True)

    sesi["selesai"] = datetime.now().isoformat(timespec="seconds")
    _m73.tulis_json_atomik(man, man_path, akar)
    selesai = sum(1 for v in man["unit"].values() if v.get("status") in ("selesai", "disalin_dari_per_rasio"))
    print(f"\n[SESI SELESAI] unit sesi ini: {len(sesi['unit_dikerjakan'])} | total {selesai}/35")
    _m73.cek_holdout("AKHIR")
    if snapshot_cv_lama() != snap_awal:
        raise SystemExit("[PERINGATAN] CV lama berubah selama sesi. Periksa manual.")
    print("[CV LAMA] UTUH (SHA sama dengan awal sesi)")


if __name__ == "__main__":
    main()
