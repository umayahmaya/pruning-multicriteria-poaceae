"""
67_baseline_kontrol_rasio0.py - Kontrol "rasio 0%": baseline seed 42 yang
di-fine-tune ulang TANPA pruning, dengan protokol identik model pruned.

Latar belakang (temuan 2026-10-02, lihat CLAUDE.md Bagian 8 butir 5):
    - Baseline yang dilaporkan selama ini (outputs/multiseed_results.json,
      scripts/archive/15_multiseed_validation.py) dilatih 30 epoch dari ImageNet
      dengan LR 1e-3, independen per seed.
    - Model pruned (skrip 45/46/48) memuat checkpoints/baseline_9class.pth
      (seed 42, sudah 30 epoch), dipangkas, lalu di-fine-tune 30 epoch lagi
      dengan LR 1e-4. Total 60 epoch, dan ketiga seed berangkat dari
      checkpoint yang sama.
    Kontrol ini menyamakan keduanya: titik awal sama (baseline_9class.pth),
    total epoch sama (30 + 30), seed hanya memvariasikan fine-tuning.

Protokol (identik run_pruned_seed() di scripts/45_multiseed_per_rasio.py,
hanya tanpa apply_pruning):
    set_seed(seed) -> get_dataloaders(dataset_split) -> train_model(
        num_epochs=CFG.BASELINE_EPOCHS (30), lr=CFG.FINETUNE_LR (1e-4))
    train_model() memakai Adam (weight decay CFG.WEIGHT_DECAY = 1e-4),
    StepLR(step_size=10, gamma=0.1), batch CFG.BATCH_SIZE = 32, augmentasi
    get_transforms("train"), dan menyimpan checkpoint val terbaik.

Model dimuat ULANG dari baseline_9class.pth di setiap seed, karena
train_model() mengubah bobot model secara in-place.

Checkpoint baru: checkpoints/baseline_kontrol_rasio0_30ep_seed{seed}.pth
(nama baru, tidak menimpa checkpoint mana pun). Bila sudah ada, seed itu
di-skip dan hanya dievaluasi ulang, jadi skrip aman dijalankan ulang
bila proses terhenti di tengah jalan.

Perangkat: DIKUNCI ke CPU (PERANGKAT = "cpu"), sama dengan skrip 45/46/48
yang menghasilkan angka test 3 seed di paper. Perangkat, prosesor, versi
torch, dan jumlah thread dicatat di JSON keluaran (kunci "perangkat").

Hasil: outputs/baseline_kontrol_rasio0.json (per seed, mean, std ddof=1).

Jalankan dari root proyek:
    python -u scripts/67_baseline_kontrol_rasio0.py > logs/67_baseline_kontrol_rasio0.log 2>&1
"""

import sys
import os
import json
import random
import time
import platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import train_model, evaluate_model, load_checkpoint, count_parameters

SEEDS = [42, 123, 2024]
EPOCHS = CFG.BASELINE_EPOCHS  # 30, sama dengan fine-tuning model pruned
DDOF_STD = 1
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
BASELINE_CKPT = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
RESULTS_PATH = CFG.OUTPUT_DIR / "baseline_kontrol_rasio0.json"
PERANGKAT = "cpu"  # sama dengan skrip 45/46/48, lihat main()


def set_seed(seed):
    # Identik dengan set_seed() di scripts/45_multiseed_per_rasio.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_kontrol_seed(seed, device):
    ckpt_name = f"baseline_kontrol_rasio0_{EPOCHS}ep_seed{seed}.pth"
    ckpt_path = CFG.CHECKPOINT_DIR / ckpt_name

    set_seed(seed)
    dataloaders, dataset_sizes = get_dataloaders(SPLIT_DIR)

    t0 = time.time()
    if ckpt_path.exists():
        print(f"[SKIP] Kontrol 0% seed={seed}: checkpoint sudah ada ({ckpt_name})", flush=True)
        model, _ = load_checkpoint(ckpt_path, device)
        dilatih = False
    else:
        print(f"\n{'=' * 60}\nKONTROL RASIO 0% seed={seed} (tanpa pruning, fine-tune {EPOCHS} epoch)\n{'=' * 60}",
              flush=True)
        # Muat ulang dari checkpoint di SETIAP seed (train_model mengubah bobot in-place)
        model_awal, _ = load_checkpoint(BASELINE_CKPT, device)
        model, _ = train_model(
            model=model_awal,
            dataloaders=dataloaders,
            dataset_sizes=dataset_sizes,
            num_epochs=EPOCHS,
            lr=CFG.FINETUNE_LR,
            device=device,
            checkpoint_path=ckpt_path,
            phase_name=f"Kontrol rasio 0% seed={seed}",
        )
        dilatih = True
    durasi = time.time() - t0

    metrics_val, _, _ = evaluate_model(model, dataloaders["val"], device)
    metrics_test, _, _ = evaluate_model(model, dataloaders["test"], device)
    print(f"[HASIL] seed={seed}: val={metrics_val['accuracy'] * 100:.2f}%  "
          f"test={metrics_test['accuracy'] * 100:.2f}%  ({durasi / 60:.1f} menit)", flush=True)
    return {
        "accuracy": float(metrics_test["accuracy"]),
        "val_accuracy": float(metrics_val["accuracy"]),
        "f1_score": float(metrics_test.get("f1_score", float("nan"))),
        "num_params": count_parameters(model),
        "checkpoint": ckpt_name,
        "dilatih_di_run_ini": dilatih,
        "durasi_detik": durasi,
    }


def simpan(per_seed, device, selesai):
    accs = [per_seed[str(s)]["accuracy"] * 100 for s in SEEDS if str(s) in per_seed]
    ringkasan = {}
    if len(accs) >= 2:
        ringkasan = {
            "mean_accuracy_persen": float(np.mean(accs)),
            "std_accuracy_persen_ddof1": float(np.std(accs, ddof=DDOF_STD)),
            "min_accuracy_persen": float(np.min(accs)),
            "max_accuracy_persen": float(np.max(accs)),
            "n_seeds": len(accs),
        }
    hasil = {
        "deskripsi": ("Kontrol rasio 0%: baseline_9class.pth (seed 42, 30 epoch LR 1e-3) "
                      "di-fine-tune ulang 30 epoch LR 1e-4 TANPA pruning, protokol identik "
                      "model pruned skrip 45/46/48. Total 60 epoch, titik awal sama untuk "
                      "ketiga seed, seed hanya memvariasikan fine-tuning."),
        "titik_awal": str(BASELINE_CKPT.name),
        "epochs_fine_tune": EPOCHS,
        "lr": CFG.FINETUNE_LR,
        "weight_decay": CFG.WEIGHT_DECAY,
        "batch_size": CFG.BATCH_SIZE,
        "scheduler": "StepLR(step_size=10, gamma=0.1)",
        "ddof_std": DDOF_STD,
        "perangkat": {
            "device": str(device),
            "alasan": "Dikunci ke CPU, sama dengan skrip 45/46/48 (angka test 3 seed di paper).",
            "cuda_tersedia_tapi_tidak_dipakai": bool(torch.cuda.is_available()),
            "prosesor": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "num_threads": torch.get_num_threads(),
        },
        "per_seed": per_seed,
        "ringkasan": ringkasan,
        "status": "SELESAI" if selesai else "BERJALAN",
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)


def main():
    # Dikunci ke CPU, SAMA dengan skrip 45/46/48 yang menghasilkan angka test
    # 3 seed di paper (masing-masing `device = torch.device("cpu")`, log-nya
    # mencatat "Device : cpu"). Jangan diganti ke GPU.
    device = torch.device(PERANGKAT)
    print("=" * 70)
    print("KONTROL RASIO 0% -- baseline seed 42 + fine-tune 30 epoch tanpa pruning")
    print("=" * 70)
    print(f"  Titik awal : {BASELINE_CKPT}")
    print(f"  Seed       : {SEEDS}")
    print(f"  Epoch      : {EPOCHS}, LR {CFG.FINETUNE_LR}, batch {CFG.BATCH_SIZE}")
    print(f"  Device     : {device}  (torch {torch.__version__})", flush=True)

    if not BASELINE_CKPT.exists():
        print(f"[ERROR] {BASELINE_CKPT} tidak ditemukan.")
        return
    if not SPLIT_DIR.exists():
        print(f"[ERROR] {SPLIT_DIR} tidak ditemukan.")
        return

    per_seed = {}
    for seed in SEEDS:
        per_seed[str(seed)] = run_kontrol_seed(seed, device)
        simpan(per_seed, device, selesai=False)  # simpan bertahap, aman bila sesi terputus

    simpan(per_seed, device, selesai=True)
    with open(RESULTS_PATH, encoding="utf-8") as f:
        r = json.load(f)["ringkasan"]
    print(f"\n[SELESAI] Test kontrol 0%: {r['mean_accuracy_persen']:.2f} +- "
          f"{r['std_accuracy_persen_ddof1']:.2f} (ddof=1, n={r['n_seeds']})")
    print(f"          Hasil: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
