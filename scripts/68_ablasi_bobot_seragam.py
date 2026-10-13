"""
68_ablasi_bobot_seragam.py
Ablasi bobot SERAGAM (1/3, 1/3, 1/3) sebagai pembanding naif terhadap bobot
per-rasio resmi (CLAUDE.md Bagian 2), pada SEMUA rasio yang relevan (20
sampai 70 persen), 3 seed -- supaya perbandingan bobot-per-rasio vs
bobot-rata aman dan fair (bukan cuma uji sensitivitas statis skrip 54,
tapi juga diukur lewat akurasi fine-tuning sungguhan).

Rasio 10% TIDAK dijalankan: bobot resmi di rasio itu SUDAH 1/3-1/3-1/3
(lihat tabel bobot CLAUDE.md Bagian 2 dan outputs/multicriteria_per_rasio.json
bobot_per_rasio["10%"]), sehingga mask ablasi-seragam di rasio ini IDENTIK
dengan mask multi-kriteria resmi -- hasilnya sudah ada di
outputs/multiseed_per_rasio_results.json (config multicriteria_per_rasio_10pct),
menjalankan ulang hanya membuang waktu komputasi tanpa info baru.

Protokol fine-tuning IDENTIK scripts/45_multiseed_per_rasio.py /
scripts/46_multiseed_remaining5.py (lihat run_pruned_seed() di skrip itu):
    baseline_9class.pth -> apply_pruning(mask) -> train_model(
        num_epochs=CFG.BASELINE_EPOCHS (30), lr=CFG.FINETUNE_LR (1e-4))
    Adam (weight_decay=CFG.WEIGHT_DECAY=1e-4), StepLR(step_size=10, gamma=0.1),
    batch=CFG.BATCH_SIZE (32), checkpoint val terbaik, CPU (sama dengan skrip
    45/46/48/67 -- lihat CLAUDE.md Bagian 6).

Skor L1/GM-Ekspansi/Entropi: KOMPONEN FINAL, identik skrip 54/44/45 --
L1 dan GM-Ekspansi data-free dari baseline_9class.pth (GM-Ekspansi via
hitung_skor_gm_ekspansi_semua_layer, impor dinamis dari skrip 43, TIDAK
diubah); Entropi dari compute_entropy_scores() di src/pruning.py (kalibrasi:
TRAIN split, 20 citra/kelas, seed=CFG.SEED=42, transform evaluasi). Skor
mentah dihitung SEKALI, dipakai ulang untuk keenam rasio dan ketiga seed --
TIDAK bergantung rasio maupun seed fine-tuning.

Mask pemangkasan: get_pruning_mask() memangkas num_channels*rasio channel
PER LAPISAN (uniform per-layer), terlepas dari skor/bobot yang dipakai --
sehingga jumlah channel yang dipangkas per blok SELALU identik antara mask
bobot-seragam dan mask bobot-resmi pada rasio yang sama; yang berbeda hanya
CHANNEL MANA yang dipilih. Diverifikasi eksplisit untuk rasio 40% di awal
main() sebelum training (lihat verifikasi_channel_per_blok()).

Checkpoint: checkpoints/ablasi_seragam_{rasio}pct_seed{seed}.pth (nama baru,
TIDAK menimpa checkpoint manapun). Skip-jika-sudah-ada (evaluasi ulang saja)
supaya aman dihentikan dan dilanjutkan di hari lain. Hasil disimpan ke
outputs/ablasi_bobot_seragam.json setiap satu run selesai.

Jalankan (sesi terpisah disarankan, durasi total berjam-jam -- lihat
estimasi di laporan Langkah 3 percakapan):
    python -u scripts/68_ablasi_bobot_seragam.py > logs/68_ablasi_bobot_seragam.log 2>&1
"""

import sys
import os
import json
import random
import time
import platform
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import train_model, evaluate_model, load_checkpoint, count_parameters
from src.pruning import (
    compute_l1_scores, compute_entropy_scores,
    compute_importance_scores, get_pruning_mask, apply_pruning,
    _get_prunable_layers,
)

# ----- Impor dinamis hitung_skor_gm_ekspansi_semua_layer dari skrip 43 -----
# (pola identik 44/45/46/48/49/51/52/54, src/pruning.py dan skrip 43 TIDAK diubah)
_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

SEEDS = [42, 123, 2024]
RATIOS_PCT_URUTAN = [40, 70, 60, 50, 30, 20]  # urutan eksekusi PERSIS seperti diminta
RATIO_DILEWATI = 10
EPOCHS = CFG.BASELINE_EPOCHS  # 30
DDOF_STD = 1
PERANGKAT = "cpu"

SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
BASELINE_CKPT = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
RESULTS_PATH = CFG.OUTPUT_DIR / "ablasi_bobot_seragam.json"

RATIO_VERIFIKASI_PCT = 40


def set_seed(seed):
    # Identik set_seed() di scripts/45_multiseed_per_rasio.py / 67_baseline_kontrol_rasio0.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verifikasi_channel_per_blok(mask_seragam, mask_resmi, prunable, ratio_pct):
    """Cetak jumlah channel dipangkas per blok (mask seragam vs mask resmi)
    pada ratio_pct, dan pastikan keduanya sama -- get_pruning_mask() memangkas
    per LAPISAN (num_channels*ratio), independen dari skor/bobot yang dipakai,
    jadi count per blok WAJIB identik; hanya channel spesifik yang beda."""
    print(f"\n{'=' * 78}")
    print(f"VERIFIKASI CHANNEL DIPANGKAS PER BLOK -- rasio {ratio_pct}% "
          f"(bobot seragam 1/3 vs bobot resmi per-rasio)")
    print(f"{'=' * 78}")
    print(f"{'layer_idx':<10}{'block_idx (features[i])':<26}{'Dipangkas (seragam)':<22}{'Dipangkas (resmi)':<20}{'Cocok?'}")
    semua_cocok = True
    for layer_idx, (block_idx, _dw) in enumerate(prunable):
        n_prune_seragam = int((~mask_seragam[layer_idx]).sum().item())
        n_prune_resmi = int((~mask_resmi[layer_idx]).sum().item())
        cocok = n_prune_seragam == n_prune_resmi
        semua_cocok = semua_cocok and cocok
        print(f"{layer_idx:<10}{block_idx:<26}{n_prune_seragam:<22}{n_prune_resmi:<20}{'YA' if cocok else 'TIDAK -- BEDA!'}")
    print(f"{'=' * 78}")
    if semua_cocok:
        print(f"[OK] Jumlah channel dipangkas per blok IDENTIK di seluruh {len(prunable)} lapisan "
              f"pada rasio {ratio_pct}% (sesuai ekspektasi get_pruning_mask() per-layer).")
    else:
        print(f"[PERINGATAN] Ada lapisan dengan jumlah channel dipangkas BERBEDA -- periksa sebelum training!")
    return semua_cocok


def run_seragam_seed(ratio_pct, masks, seed, device, model_baseline):
    ckpt_name = f"ablasi_seragam_{ratio_pct}pct_seed{seed}.pth"
    ckpt_path = CFG.CHECKPOINT_DIR / ckpt_name

    set_seed(seed)
    dataloaders, dataset_sizes = get_dataloaders(SPLIT_DIR)

    t0 = time.time()
    if ckpt_path.exists():
        print(f"[SKIP] Ablasi-Seragam {ratio_pct}% seed={seed}: checkpoint sudah ada ({ckpt_name})", flush=True)
        model, _ = load_checkpoint(ckpt_path, device)
        dilatih = False
    else:
        print(f"\n{'=' * 60}")
        print(f"ABLASI-SERAGAM {ratio_pct}% seed={seed} (bobot 1/3-1/3-1/3, mask identik di ketiga seed)")
        print(f"{'=' * 60}", flush=True)
        pruned_model = apply_pruning(model_baseline, masks)
        model, _ = train_model(
            model=pruned_model,
            dataloaders=dataloaders,
            dataset_sizes=dataset_sizes,
            num_epochs=EPOCHS,
            lr=CFG.FINETUNE_LR,
            device=device,
            checkpoint_path=ckpt_path,
            phase_name=f"Ablasi-Seragam {ratio_pct}% seed={seed}",
        )
        dilatih = True
    durasi = time.time() - t0

    metrics_val, _, _ = evaluate_model(model, dataloaders["val"], device)
    metrics_test, _, _ = evaluate_model(model, dataloaders["test"], device)
    print(f"[HASIL] rasio={ratio_pct}% seed={seed}: val={metrics_val['accuracy'] * 100:.2f}%  "
          f"test={metrics_test['accuracy'] * 100:.2f}%  ({durasi / 60:.1f} menit)", flush=True)

    return {
        "accuracy": float(metrics_test["accuracy"]),
        "f1_score": float(metrics_test.get("f1_score", float("nan"))),
        "val_accuracy": float(metrics_val["accuracy"]),
        "num_params": count_parameters(model),
        "checkpoint": ckpt_name,
        "dilatih_di_run_ini": dilatih,
        "durasi_detik": durasi,
    }


def ringkas_per_rasio(per_seed_dict):
    accs = [v["accuracy"] * 100 for v in per_seed_dict.values()]
    val_accs = [v["val_accuracy"] * 100 for v in per_seed_dict.values()]
    ringkasan = {"n_seeds": len(accs)}
    if len(accs) >= 2:
        ringkasan.update({
            "mean_test_persen": float(np.mean(accs)),
            "std_test_persen_ddof1": float(np.std(accs, ddof=DDOF_STD)),
            "mean_val_persen": float(np.mean(val_accs)),
            "std_val_persen_ddof1": float(np.std(val_accs, ddof=DDOF_STD)),
        })
    elif len(accs) == 1:
        ringkasan.update({"mean_test_persen": accs[0], "mean_val_persen": val_accs[0]})
    return ringkasan


def simpan(all_results, selesai):
    for ratio_key, entry in all_results["hasil_per_rasio"].items():
        entry["ringkasan"] = ringkas_per_rasio(entry["per_seed"])
    all_results["status"] = "SELESAI" if selesai else "BERJALAN"
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)


def main():
    device = torch.device(PERANGKAT)
    print("=" * 78)
    print("ABLASI BOBOT SERAGAM (1/3-1/3-1/3) vs BOBOT PER-RASIO RESMI -- 3 SEED")
    print("=" * 78)
    print(f"  Rasio (urutan eksekusi) : {RATIOS_PCT_URUTAN}%  (10% DILEWATI, lihat alasan di JSON)")
    print(f"  Seed                    : {SEEDS}")
    print(f"  Epoch                   : {EPOCHS}, LR {CFG.FINETUNE_LR}, batch {CFG.BATCH_SIZE}")
    print(f"  Device                  : {device}  (torch {torch.__version__})", flush=True)

    if not BASELINE_CKPT.exists():
        print(f"[ERROR] {BASELINE_CKPT} tidak ditemukan.")
        return
    if not SPLIT_DIR.exists():
        print(f"[ERROR] {SPLIT_DIR} tidak ditemukan.")
        return
    if not PER_RASIO_PATH.exists():
        print(f"[ERROR] {PER_RASIO_PATH} tidak ditemukan (dibutuhkan utk verifikasi channel per blok).")
        return

    with open(PER_RASIO_PATH, encoding="utf-8") as f:
        bobot_per_rasio_resmi = json.load(f)["bobot_per_rasio"]

    print("\n[INFO] Memuat baseline & menghitung skor L1, GM-Ekspansi, Entropi FINAL sekali "
          "(dipakai ulang utk keenam rasio x 3 seed)...")
    model_baseline, _ = load_checkpoint(BASELINE_CKPT, device)
    model_baseline.eval()
    prunable = _get_prunable_layers(model_baseline)

    dataloaders_scoring, _ = get_dataloaders(SPLIT_DIR)
    l1_scores = compute_l1_scores(model_baseline)
    gm_scores = hitung_skor_gm_ekspansi_semua_layer(model_baseline)
    entropy_scores = compute_entropy_scores(
        model_baseline, dataloaders_scoring["train"], device, samples_per_class=20, seed=CFG.SEED
    )

    importance_seragam = compute_importance_scores(
        l1_scores, gm_scores, entropy_scores, w1=1 / 3, w2=1 / 3, w3=1 / 3
    )
    masks_per_ratio = {pct: get_pruning_mask(importance_seragam, pct / 100) for pct in RATIOS_PCT_URUTAN}

    # ----- Verifikasi WAJIB sebelum training: channel per blok rasio 40% -----
    w_resmi_40 = bobot_per_rasio_resmi[f"{RATIO_VERIFIKASI_PCT}%"]
    importance_resmi_40 = compute_importance_scores(
        l1_scores, gm_scores, entropy_scores,
        w1=w_resmi_40["w_l1"], w2=w_resmi_40["w_gm"], w3=w_resmi_40["w_entropi"],
    )
    mask_resmi_40 = get_pruning_mask(importance_resmi_40, RATIO_VERIFIKASI_PCT / 100)
    cocok = verifikasi_channel_per_blok(
        masks_per_ratio[RATIO_VERIFIKASI_PCT], mask_resmi_40, prunable, RATIO_VERIFIKASI_PCT
    )
    if not cocok:
        print("\n[BERHENTI] Verifikasi channel-per-blok GAGAL -- periksa sebelum melanjutkan training.")
        return

    all_results = {
        "deskripsi": (
            "Ablasi bobot SERAGAM (1/3, 1/3, 1/3) sebagai pembanding naif terhadap bobot "
            "per-rasio resmi (CLAUDE.md Bagian 2), protokol fine-tuning identik scripts/"
            "45_multiseed_per_rasio.py & 46_multiseed_remaining5.py."
        ),
        "titik_awal": str(BASELINE_CKPT.name),
        "bobot_dipakai": {"w_l1": 1 / 3, "w_gm": 1 / 3, "w_entropi": 1 / 3},
        "rasio_dijalankan_persen": RATIOS_PCT_URUTAN,
        "rasio_10_persen": {
            "dijalankan": False,
            "alasan": (
                "Bobot resmi per-rasio di 10% SUDAH 1/3-1/3-1/3 (lihat "
                "outputs/multicriteria_per_rasio.json bobot_per_rasio['10%']), sehingga mask "
                "ablasi-seragam di rasio ini IDENTIK dengan mask multi-kriteria resmi. Hasil "
                "sudah ada di outputs/multiseed_per_rasio_results.json "
                "(config multicriteria_per_rasio_10pct), tidak dijalankan ulang."
            ),
        },
        "verifikasi_channel_per_blok_40pct": {
            "cocok": cocok,
            "catatan": (
                "get_pruning_mask() memangkas int(num_channels*ratio) channel PER LAPISAN, "
                "independen dari skor/bobot -- jumlah per blok WAJIB identik antara mask "
                "seragam dan mask resmi pada rasio yang sama, hanya channel spesifik yang beda."
            ),
        },
        "epochs": EPOCHS,
        "lr": CFG.FINETUNE_LR,
        "weight_decay": CFG.WEIGHT_DECAY,
        "batch_size": CFG.BATCH_SIZE,
        "scheduler": "StepLR(step_size=10, gamma=0.1)",
        "ddof_std": DDOF_STD,
        "perangkat": {
            "device": str(device),
            "cuda_tersedia_tapi_tidak_dipakai": bool(torch.cuda.is_available()),
            "prosesor": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "hasil_per_rasio": {},
        "status": "BERJALAN",
    }

    run_plan = [(pct, seed) for pct in RATIOS_PCT_URUTAN for seed in SEEDS]
    total_runs = len(run_plan)
    start_time = time.time()

    for i, (pct, seed) in enumerate(run_plan, 1):
        elapsed = time.time() - start_time
        print(f"\n>>> Run {i}/{total_runs} | rasio={pct}% seed={seed} "
              f"| Waktu berjalan: {elapsed/60:.1f} menit", flush=True)

        hasil = run_seragam_seed(pct, masks_per_ratio[pct], seed, device, model_baseline)

        ratio_key = f"{pct}%"
        entry = all_results["hasil_per_rasio"].setdefault(ratio_key, {"per_seed": {}})
        entry["per_seed"][str(seed)] = hasil

        simpan(all_results, selesai=False)
        print(f"[INFO] Hasil sementara disimpan: {RESULTS_PATH}", flush=True)

    all_results["total_time_seconds"] = time.time() - start_time
    simpan(all_results, selesai=True)

    print(f"\n{'=' * 78}")
    print("RINGKASAN ABLASI BOBOT SERAGAM")
    print(f"{'=' * 78}")
    for ratio_key, entry in all_results["hasil_per_rasio"].items():
        r = entry["ringkasan"]
        print(f"\n{ratio_key}:")
        for seed_str, v in entry["per_seed"].items():
            print(f"  seed={seed_str:<6} val={v['val_accuracy']*100:.2f}%  test={v['accuracy']*100:.2f}%")
        if "mean_test_persen" in r:
            print(f"  Test: mean={r['mean_test_persen']:.2f}%  std(ddof=1)={r.get('std_test_persen_ddof1', float('nan')):.2f}%  (n={r['n_seeds']})")
    print(f"{'=' * 78}")
    print(f"\n[SELESAI] Hasil: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
