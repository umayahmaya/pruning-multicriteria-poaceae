"""
68_confusion_kontrol_rasio0.py - Confusion matrix kontrol rasio 0% (skrip 67)
pada test set, INFERENSI SAJA (tanpa training).

Protokol identik bagian_2() di scripts/63_perbandingan_akurasi_dan_confusion_matrix.py:
    - device CPU, get_dataloaders(dataset_split), loader "test" (175 citra)
    - load_checkpoint() lalu forward pass, prediksi = argmax logit
    - confusion matrix per seed (sklearn), dirata-rata ketiga seed
    - error dipisah: within_family (tanaman sama menurut CFG.PLANT_MAP) dan
      cross_family (tanaman berbeda)

Checkpoint: checkpoints/baseline_kontrol_rasio0_30ep_seed{42,123,2024}.pth
Hasil: outputs/confusion_kontrol_rasio0.json

Jalankan:
    venv/Scripts/python.exe -u scripts/68_confusion_kontrol_rasio0.py > logs/68_confusion_kontrol_rasio0.log 2>&1
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint

SEEDS = ["42", "123", "2024"]
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
KONTROL_JSON = CFG.OUTPUT_DIR / "baseline_kontrol_rasio0.json"
OUTPUT_PATH = CFG.OUTPUT_DIR / "confusion_kontrol_rasio0.json"


def prediksi(model, loader, device):
    # Identik hitung_akurasi_dan_prediksi() di skrip 63
    model.eval()
    p, l = [], []
    with torch.no_grad():
        for x, y in loader:
            p.extend(model(x.to(device)).argmax(dim=1).cpu().tolist())
            l.extend(y.tolist())
    return np.array(p), np.array(l)


def pisah_error(cm, kelas):
    within, cross = 0.0, 0.0
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            if i == j:
                continue
            if CFG.PLANT_MAP[kelas[i]] == CFG.PLANT_MAP[kelas[j]]:
                within += cm[i, j]
            else:
                cross += cm[i, j]
    return within, cross


def main():
    device = torch.device("cpu")
    kelas = CFG.CLASS_NAMES
    n = CFG.NUM_CLASSES
    with open(KONTROL_JSON, encoding="utf-8") as f:
        kontrol = json.load(f)["per_seed"]

    test_loader = get_dataloaders(SPLIT_DIR)[0]["test"]
    per_seed, cms = {}, []
    for s in SEEDS:
        nama = kontrol[s]["checkpoint"]
        model, _ = load_checkpoint(CFG.CHECKPOINT_DIR / nama, device)
        preds, labels = prediksi(model, test_loader, device)
        cm = confusion_matrix(labels, preds, labels=list(range(n)))
        cms.append(cm)
        w, c = pisah_error(cm, kelas)
        acc = float((preds == labels).mean() * 100)
        # Cocokkan dengan akurasi test di JSON skrip 67 sebagai cek konsistensi
        acc_json = kontrol[s]["accuracy"] * 100
        assert abs(acc - acc_json) < 1e-6, (s, acc, acc_json)
        per_seed[s] = {"checkpoint": nama, "accuracy_persen": acc, "total_error": int(w + c),
                       "error_within_family": int(w), "error_cross_family": int(c),
                       "confusion_matrix": cm.tolist()}
        print(f"[OK] seed={s} acc={acc:.2f}% total_error={int(w + c)} "
              f"within={int(w)} cross={int(c)}", flush=True)

    cm_rata = np.mean(cms, axis=0)
    w, c = pisah_error(cm_rata, kelas)
    off = cm_rata.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    hasil = {
        "deskripsi": "Confusion matrix kontrol rasio 0% (skrip 67), test set 175 citra, rata-rata 3 seed. "
                     "Protokol identik skrip 63 bagian_2. Inferensi saja.",
        "device": str(device),
        "per_seed": per_seed,
        "rata2_3seed": {
            "total_error": float(w + c),
            "error_within_family": float(w),
            "error_cross_family": float(c),
            "pasangan_paling_sering_tertukar": f"{kelas[i]} -> {kelas[j]}",
            "nilai_pasangan": float(off[i, j]),
            "confusion_matrix": cm_rata.tolist(),
        },
        "kelas": kelas,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)
    r = hasil["rata2_3seed"]
    print(f"\nRata-rata 3 seed: total_error={r['total_error']:.2f}  within={r['error_within_family']:.2f}  "
          f"cross={r['error_cross_family']:.2f}")
    print(f"Pasangan paling sering tertukar: {r['pasangan_paling_sering_tertukar']} ({r['nilai_pasangan']:.2f})")
    print(f"[SELESAI] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
