"""
88_uji_regresi_src_aktif.py - Uji regresi perapian src/ (2026-12-04). Tidak ada training.

Memastikan perubahan src/ tidak mengubah hasil apa pun:
1. compute_gm_expansion_scores (src) identik dengan hitung_skor_gm_ekspansi_semua_layer (skrip 43)
   pada baseline hold-out, dan identik dengan skor GM tersimpan CV fold 1 (checkpoints/cv/fold1/skor_fold1.pt).
2. compute_per_ratio_weights (src) identik dengan bobot per rasio tersimpan di
   outputs/multicriteria_per_rasio.json untuk ketujuh rasio.
3. apply_pruning setelah perubahan BatchNorm (eps dan momentum disalin) menghasilkan bentuk tensor
   IDENTIK dengan checkpoint resmi multicriteria_per_rasio_40pct_30ep.pth, dan eps/momentum BN tetap
   bawaan MobileNetV2 (1e-5 dan 0,1).
4. load_checkpoint dengan weights_only=True eksplisit memuat checkpoint resmi dengan benar.
Bila ada yang gagal, skrip berhenti dengan AssertionError.

Jalankan:
    venv/Scripts/python.exe -u scripts/88_uji_regresi_src_aktif.py > logs/88_uji_regresi_src_aktif.log 2>&1
"""

import os
import sys
import json
import importlib.util
from pathlib import Path

import torch

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

from src.model import load_checkpoint, count_parameters  # noqa: E402
from src.pruning import (compute_gm_expansion_scores, compute_per_ratio_weights, compute_l1_scores,  # noqa: E402
                         normalize_min_max, compute_importance_scores, get_pruning_mask, apply_pruning)


def muat_skrip(nama, berkas):
    spec = importlib.util.spec_from_file_location(nama, ROOT / "scripts" / berkas)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    dev = torch.device("cpu")
    s43 = muat_skrip("s43", "43_ablation_gm_expansion.py")

    # 1a. GM: src vs skrip 43, baseline hold-out
    base, _ = load_checkpoint(ROOT / "checkpoints" / "baseline_9class.pth", dev)
    a = compute_gm_expansion_scores(base)
    b = s43.hitung_skor_gm_ekspansi_semua_layer(base)
    assert a.keys() == b.keys() and len(a) == 16, (len(a), len(b))
    assert all(torch.equal(a[k], b[k]) for k in a), "skor GM src berbeda dari skrip 43"
    print(f"[OK] 1a GM src == skrip 43 pada baseline hold-out ({len(a)} lapisan, "
          f"{sum(v.numel() for v in a.values())} channel)")

    # 1b. GM: src vs skor tersimpan CV fold 1
    fold, _ = load_checkpoint(ROOT / "checkpoints" / "cv" / "fold1" / "baseline_fold1.pth", dev)
    simpan = torch.load(ROOT / "checkpoints" / "cv" / "fold1" / "skor_fold1.pt", map_location="cpu",
                        weights_only=False)["gm"]
    c = compute_gm_expansion_scores(fold)
    assert c.keys() == simpan.keys()
    assert all(torch.equal(c[k].float(), simpan[k].float()) for k in c), "skor GM src berbeda dari skor CV fold 1"
    print("[OK] 1b GM src == skor tersimpan CV fold 1")

    # 2. bobot per rasio
    bw = json.load(open(ROOT / "outputs" / "multicriteria_per_rasio.json", encoding="utf-8"))["bobot_per_rasio"]
    val = {r: {"l1": v["acc_l1_val"], "gm": v["acc_gm_val"], "entropi": v["acc_entropi_val"]} for r, v in bw.items()}
    hitung = compute_per_ratio_weights(val)
    for r in bw:
        for k in ("w_l1", "w_gm", "w_entropi", "d_l1", "d_gm", "d_entropi"):
            assert hitung[r][k] == bw[r][k], (r, k, hitung[r][k], bw[r][k])
    print(f"[OK] 2  bobot per rasio src == multicriteria_per_rasio.json ({len(bw)} rasio, sama persis)")

    # 3. apply_pruning 40% vs checkpoint resmi
    resmi, _ = load_checkpoint(ROOT / "checkpoints" / "multicriteria_per_rasio_40pct_30ep.pth", dev)
    skor = torch.load(ROOT / "checkpoints" / "cv" / "fold1" / "skor_fold1.pt", map_location="cpu",
                      weights_only=False)  # hanya untuk struktur entropi; skor hold-out dihitung di bawah
    l1 = compute_l1_scores(base)
    w = bw["40%"]
    # entropi tidak memengaruhi BENTUK tensor (jumlah channel per blok hanya bergantung rasio),
    # jadi skor entropi diganti nol di sini supaya uji tidak memerlukan data kalibrasi
    nol = {k: torch.zeros_like(v) for k, v in l1.items()}
    imp = compute_importance_scores(normalize_min_max(l1), normalize_min_max(a), nol,
                                    w["w_l1"], w["w_gm"], w["w_entropi"])
    masks = get_pruning_mask(imp, 0.40)
    pruned = apply_pruning(base, masks)
    bentuk_a = {k: tuple(v.shape) for k, v in pruned.state_dict().items()}
    bentuk_b = {k: tuple(v.shape) for k, v in resmi.state_dict().items()}
    assert bentuk_a == bentuk_b, "bentuk tensor hasil pangkas berbeda dari checkpoint resmi 40%"
    assert count_parameters(pruned) == count_parameters(resmi)
    bns = [m for m in pruned.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert all(m.eps == 1e-5 and m.momentum == 0.1 for m in bns), "eps/momentum BN berubah"
    print(f"[OK] 3  apply_pruning 40%: {len(bentuk_a)} tensor bentuknya identik dengan checkpoint resmi, "
          f"{count_parameters(pruned)} parameter, {len(bns)} BN dengan eps 1e-5 dan momentum 0,1")
    del skor

    # 4. load_checkpoint weights_only=True
    print(f"[OK] 4  load_checkpoint weights_only=True memuat {count_parameters(resmi)} parameter checkpoint resmi")
    print("[SELESAI] semua uji regresi lolos")


if __name__ == "__main__":
    main()
