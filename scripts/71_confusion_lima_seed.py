"""
71_confusion_lima_seed.py - Confusion matrix test set untuk Tabel IV naskah,
versi 5 seed (42, 123, 2024, 7, 99). INFERENSI SAJA, tanpa training.

Protokol identik scripts/68_confusion_kontrol_rasio0.py dan bagian_2() di
scripts/63_perbandingan_akurasi_dan_confusion_matrix.py:
    - device CPU, get_dataloaders(dataset_split), loader "test" (175 citra)
    - load_checkpoint() lalu forward pass, prediksi = argmax logit
    - confusion matrix per seed (sklearn), lalu dirata-rata kelima seed
    - error dipisah: dalam satu tanaman (CFG.PLANT_MAP sama) dan lintas tanaman
    - pasangan paling sering tertukar diambil dari confusion matrix rata-rata

Checkpoint per seed diambil dari kumpulan yang SAMA dengan agregat 5 seed
(fungsi kumpulkan() di scripts/70_agregat_lima_seed.py), termasuk seed 42 hasil
latih ulang (tahap A untuk formula aktif 20%, tahap E untuk kriteria tunggal).
Akurasi hasil forward pass dicocokkan dengan akurasi di JSON sebagai cek.

Grup: kontrol 0%, dan kelima metode (L1, GM, Entropi, seragam, formula aktif)
di rasio 20% dan 30%. Tabel IV memakai kontrol, kriteria tunggal terbaik
(mean test 5 seed) dan formula aktif di 20% dan 30%.

Hasil: outputs/confusion_lima_seed.json
Jalankan:
    venv/Scripts/python.exe -u scripts/71_confusion_lima_seed.py > logs/71_confusion_lima_seed.log 2>&1
"""

import sys
import os
import json
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint

_spec = importlib.util.spec_from_file_location(
    "_skrip_70", os.path.join(os.path.dirname(os.path.abspath(__file__)), "70_agregat_lima_seed.py"))
_mod70 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod70)

SEEDS = _mod70.SEEDS
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
OUTPUT_PATH = CFG.OUTPUT_DIR / "confusion_lima_seed.json"
GRUP = [("kontrol", 0)] + [(m, r) for r in (20, 30) for m in ("l1", "gm", "entropy", "seragam", "per_rasio")]


def prediksi(model, loader, device):
    # Identik prediksi() di skrip 68 dan hitung_akurasi_dan_prediksi() di skrip 63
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
            if i != j:
                if CFG.PLANT_MAP[kelas[i]] == CFG.PLANT_MAP[kelas[j]]:
                    within += cm[i, j]
                else:
                    cross += cm[i, j]
    return within, cross


def main():
    device = torch.device("cpu")
    kelas = CFG.CLASS_NAMES
    n = CFG.NUM_CLASSES
    data, _, hilang, _, _ = _mod70.kumpulkan(lengkap_wajib=True)
    test_loader = get_dataloaders(SPLIT_DIR)[0]["test"]

    hasil_grup = {}
    for metode, rasio in GRUP:
        per_seed, cms = {}, []
        for s in SEEDS:
            e = data[metode][rasio][s]
            nama = e["checkpoint"]
            model, _ = load_checkpoint(CFG.CHECKPOINT_DIR / nama, device)
            preds, labels = prediksi(model, test_loader, device)
            cm = confusion_matrix(labels, preds, labels=list(range(n)))
            cms.append(cm)
            w, c = pisah_error(cm, kelas)
            acc = float((preds == labels).mean() * 100)
            assert abs(acc - e["accuracy"] * 100) < 1e-6, (metode, rasio, s, acc, e["accuracy"])
            off = cm.copy()
            np.fill_diagonal(off, 0)
            i, j = np.unravel_index(np.argmax(off), off.shape)
            per_seed[s] = {"checkpoint": nama, "accuracy_persen": acc, "total_error": int(w + c),
                           "error_dalam_tanaman": int(w), "error_lintas_tanaman": int(c),
                           "pasangan_terbanyak": f"{kelas[i]} -> {kelas[j]}", "nilai_pasangan": int(off[i, j]),
                           "confusion_matrix": cm.tolist()}
            print(f"[OK] {metode} {rasio}% seed={s} acc={acc:.2f}% error={int(w + c)} "
                  f"dalam={int(w)} lintas={int(c)}", flush=True)
        cm_rata = np.mean(cms, axis=0)
        w, c = pisah_error(cm_rata, kelas)
        off = cm_rata.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(np.argmax(off), off.shape)
        hasil_grup[f"{metode} {rasio}%"] = {
            "metode": metode, "rasio_persen": rasio, "per_seed": per_seed,
            "rata2_5seed": {
                "akurasi_persen": float(np.mean([v["accuracy_persen"] for v in per_seed.values()])),
                "total_error": float(w + c), "error_dalam_tanaman": float(w), "error_lintas_tanaman": float(c),
                "pasangan_paling_sering_tertukar": f"{kelas[i]} -> {kelas[j]}", "nilai_pasangan": float(off[i, j]),
                "confusion_matrix": cm_rata.tolist(),
            },
        }

    # Kriteria tunggal terbaik per rasio menurut mean test 5 seed (sama dengan dasar label Tabel IV)
    terbaik = {}
    for r in (20, 30):
        acc = {k: hasil_grup[f"{k} {r}%"]["rata2_5seed"]["akurasi_persen"] for k in ("l1", "gm", "entropy")}
        terbaik[f"{r}%"] = max(acc, key=acc.get)

    keluaran = {
        "deskripsi": ("Confusion matrix test set (175 citra), rata-rata 5 seed (42, 123, 2024, 7, 99). Protokol "
                      "identik skrip 63 bagian_2 dan skrip 68_confusion. Checkpoint sama dengan agregat 5 seed "
                      "(skrip 70). Inferensi saja."),
        "seeds": SEEDS,
        "kelas": kelas,
        "kriteria_tunggal_terbaik_test_5seed": terbaik,
        "grup": hasil_grup,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(keluaran, f, indent=2, ensure_ascii=False)

    print(f"\n{'Grup':<16}{'Akurasi':>9}{'Error':>8}{'Dalam':>8}{'Lintas':>8}  Pasangan terbanyak")
    for g, v in hasil_grup.items():
        r = v["rata2_5seed"]
        print(f"{g:<16}{r['akurasi_persen']:9.2f}{r['total_error']:8.2f}{r['error_dalam_tanaman']:8.2f}"
              f"{r['error_lintas_tanaman']:8.2f}  {r['pasangan_paling_sering_tertukar']} ({r['nilai_pasangan']:.2f})")
    print(f"Kriteria tunggal terbaik (mean test 5 seed): {terbaik}")
    print(f"[SELESAI] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
