"""
65_ukur_ulang_inferensi.py - Ukur ulang waktu inferensi CPU kedelapan
checkpoint formula aktif (baseline + rasio 10-70%) dalam SATU sesi.

Latar belakang: angka inference_ms di outputs/multicriteria_per_rasio.json
diukur di sesi berbeda-beda (di tengah loop training), sehingga ada lompatan
janggal 31,20 -> 21,42 ms antara rasio 20% dan 30% padahal MACs hanya turun
~10%. Skrip ini mengukur ulang semua model berselang-seling dalam beberapa
putaran supaya drift termal/beban OS terbagi rata ke semua model.

Protokol per putaran per model sama dengan measure_inference_time() di
src/model.py: CPU, 1 thread, batch 1, input 224x224, 30 warm-up + 300 run
terukur. Tidak ada training, checkpoint hanya dibaca.

Hasil: outputs/inferensi_ulang_satu_sesi.json
"""

import sys
import os
import json
import time
import platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import CFG
from src.model import load_checkpoint

JUMLAH_PUTARAN = 3
CHECKPOINTS = [("0%", "baseline_9class.pth")] + [
    (f"{p}%", f"multicriteria_per_rasio_{p}pct_30ep.pth") for p in range(10, 80, 10)
]
OUTPUT_PATH = CFG.OUTPUT_DIR / "inferensi_ulang_satu_sesi.json"


def ukur_sekali(model, dummy):
    with torch.no_grad():
        for _ in range(CFG.WARMUP_RUNS):
            model(dummy)
        waktu = []
        for _ in range(CFG.INFERENCE_RUNS):
            t0 = time.perf_counter()
            model(dummy)
            waktu.append((time.perf_counter() - t0) * 1000)
    return waktu


def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    models = {}
    for rasio, nama in CHECKPOINTS:
        model, _ = load_checkpoint(CFG.CHECKPOINT_DIR / nama, device)
        models[rasio] = model.eval()

    torch.manual_seed(CFG.SEED)
    dummy = torch.randn(1, 3, CFG.IMG_SIZE, CFG.IMG_SIZE)
    semua = {rasio: [] for rasio, _ in CHECKPOINTS}
    median_per_putaran = {rasio: [] for rasio, _ in CHECKPOINTS}

    urutan = [r for r, _ in CHECKPOINTS]
    for putaran in range(JUMLAH_PUTARAN):
        # Urutan dibalik tiap putaran supaya tidak ada model yang selalu diukur
        # paling awal atau paling akhir
        for rasio in (urutan if putaran % 2 == 0 else urutan[::-1]):
            w = ukur_sekali(models[rasio], dummy)
            semua[rasio].extend(w)
            median_per_putaran[rasio].append(float(np.median(w)))
            print(f"[Putaran {putaran + 1}] {rasio:>4}: median {np.median(w):.2f} ms")

    hasil = {}
    print("\nRingkasan (gabungan seluruh putaran):")
    for rasio, _ in CHECKPOINTS:
        w = np.array(semua[rasio])
        q1, q3 = np.percentile(w, [25, 75])
        hasil[rasio] = {
            "median_ms": float(np.median(w)),
            "std_ms": float(np.std(w)),
            "iqr_ms": float(q3 - q1),
            "median_per_putaran_ms": median_per_putaran[rasio],
            "jumlah_run": int(len(w)),
        }
        print(f"  {rasio:>4}: median {hasil[rasio]['median_ms']:.2f} ms, "
              f"std {hasil[rasio]['std_ms']:.2f}, IQR {hasil[rasio]['iqr_ms']:.2f}, "
              f"per putaran {[round(x, 2) for x in median_per_putaran[rasio]]}")

    keluaran = {
        "protokol": (f"CPU, 1 thread, batch 1, input {CFG.IMG_SIZE}x{CFG.IMG_SIZE}, "
                     f"{CFG.WARMUP_RUNS} warm-up + {CFG.INFERENCE_RUNS} run per putaran, "
                     f"{JUMLAH_PUTARAN} putaran berselang-seling dalam satu sesi"),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "hasil": hasil,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
