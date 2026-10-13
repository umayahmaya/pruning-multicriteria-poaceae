"""
69_multiseed_lima_seed.py - Menaikkan seluruh hasil test Tabel II dari 3 seed
(42, 123, 2024) menjadi 5 seed dengan seed tambahan 7 dan 99, plus pelatihan
ulang seed 42 yang sebelumnya berasal dari run berurutan.

Keputusan penulis (CLAUDE.md Bagian 8 butir 16, 2026-10-05). Seed 7 dan 99
ditetapkan sebelum training apa pun dimulai. Metode TIDAK berubah.

TAHAP (dijalankan berurutan dalam satu proses, tidak pernah bersamaan):
    A. Formula aktif (bobot per rasio), 7 rasio x seed 7, 99 = 14 run,
       ditambah seed 42 di rasio 20% dan 60% dengan seed di-reset = 2 run
       (nilai lamanya berasal dari run berurutan skrip 44).
    B. Kontrol rasio 0% (fine-tune tanpa pruning), seed 7, 99 = 2 run.
    C. Bobot seragam 1/3, rasio 20-70% x seed 7, 99 = 12 run.
    D. Kriteria tunggal L1, GM-Ekspansi, Entropi, 7 rasio x seed 7, 99 = 42 run.
    E. Kriteria tunggal L1, GM-Ekspansi, Entropi, 7 rasio x seed 42 di-reset
       = 21 run (seed 42 lama berasal dari run berurutan skrip 03, 11, 43).
    Total 93 run.

PROTOKOL (identik skrip 45/46/48/67/68):
    set_seed(seed) di awal SETIAP run -> get_dataloaders(dataset_split)
    -> model awal (apply_pruning(baseline, mask), atau baseline utuh untuk
    kontrol) -> train_model(30 epoch, LR CFG.FINETUNE_LR = 1e-4, Adam weight
    decay 1e-4, StepLR(10, 0.1), batch 32) -> evaluasi val dan test.
    Skor mentah L1 (depthwise), GM-Ekspansi (expansion conv, fungsi skrip 43)
    dan Entropi (20 citra train per kelas, transform evaluasi) dihitung SEKALI
    dari baseline_9class.pth. Mask per (metode, rasio) identik untuk semua seed.
    - Formula aktif : compute_importance_scores dengan bobot per rasio dari
      outputs/multicriteria_per_rasio.json (bobot_per_rasio), TIDAK dihitung
      ulang. Nilainya dicocokkan dengan BOBOT_TERVERIFIKASI di bawah, skrip
      berhenti bila berbeda.
    - Bobot seragam : compute_importance_scores dengan w1 = w2 = w3 = 1/3.
    - Kriteria tunggal : get_pruning_mask(normalize_min_max(skor)), seperti 48.
    - Kontrol 0% : baseline_9class.pth dimuat ulang tiap run, tanpa pruning, seperti 67.

Perangkat: CPU saja (torch.device("cpu")), sama dengan semua run lama.

Checkpoint baru (semua berakhiran _seed{seed}.pth, tidak ada yang sudah ada):
    multicriteria_per_rasio_{r}pct_30ep_seed{7,99}.pth, ..._{20,60}pct_30ep_seed42.pth
    baseline_kontrol_rasio0_30ep_seed{7,99}.pth
    ablasi_seragam_{r}pct_seed{7,99}.pth
    ablation_l1_{r}pct_30ep_seed{7,99,42}.pth
    ablation_gmexp_{r}pct_30ep_seed{7,99,42}.pth
    ablation_entropy_{r}pct_30ep_traincal_seed{7,99,42}.pth
Checkpoint lama (ablation_l1_{r}pct_30ep.pth dan sejenisnya, tanpa akhiran
seed) tidak disentuh. Bila checkpoint sebuah run sudah ada, run itu di-skip dan
hanya dievaluasi ulang, jadi skrip aman dijalankan ulang setelah terhenti.
train_model menyimpan checkpoint hanya di akhir training, sehingga run yang
terputus di tengah tidak meninggalkan checkpoint setengah jadi.

Hasil: outputs/multiseed_lima_seed_results.json (BARU, disimpan setiap satu
run selesai). JSON lama tidak diubah. Agregasi 5 seed dikerjakan terpisah.

Jalankan dari root proyek:
    venv/Scripts/python.exe -u scripts/69_multiseed_lima_seed.py > logs/69_multiseed_lima_seed.log 2>&1
Pilihan:
    --tahap A,B,C,D,E   tahap yang dijalankan, berurutan (bawaan semua)
    --daftar            hanya cetak rencana run dan nama file, tanpa training
    --uji DIR           mode uji: checkpoint dan JSON ditulis ke DIR, bukan ke
                        checkpoints/ dan outputs/
    --epochs N          jumlah epoch (bawaan 30, mode uji boleh lebih kecil)
    --hanya M:R:S       mode uji: jalankan satu run saja, mis. per_rasio:70:7
"""

import sys
import os
import json
import random
import time
import argparse
import platform
import importlib.util
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import train_model, evaluate_model, load_checkpoint, count_parameters
from src.pruning import (
    compute_l1_scores, compute_entropy_scores, compute_importance_scores,
    normalize_min_max, get_pruning_mask, apply_pruning,
)

# ----- Impor dinamis hitung_skor_gm_ekspansi_semua_layer dari skrip 43 (sama dengan 45/46/48/68) -----
_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

SEEDS_TAMBAHAN = [7, 99]
SEED_RESET = 42
RATIOS_PCT = [10, 20, 30, 40, 50, 60, 70]
RATIOS_SERAGAM_PCT = [20, 30, 40, 50, 60, 70]  # 10% identik dengan formula aktif (bobot 1/3)
RATIOS_SEED42_ULANG_PCT = [20, 60]  # seed 42 formula aktif yang berasal dari skrip 44
KRITERIA_TUNGGAL = ["l1", "gm", "entropy"]
DDOF_STD = 1
PERANGKAT = "cpu"

SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
BASELINE_CKPT = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
RESULTS_NAMA = "multiseed_lima_seed_results.json"

# Bobot per rasio yang sudah diverifikasi lintas sumber (Langkah 1, 2026-10-05).
# Skrip berhenti bila multicriteria_per_rasio.json tidak cocok dengan nilai ini.
BOBOT_TERVERIFIKASI = {
    "10%": (0.3333333333, 0.3333333333, 0.3333333333),
    "20%": (0.2797427653, 0.2797427653, 0.4405144695),
    "30%": (0.4549878345, 0.3333333333, 0.2116788321),
    "40%": (0.5443037975, 0.3333333333, 0.1223628692),
    "50%": (0.4655035686, 0.4655035686, 0.0689928628),
    "60%": (0.1702544031, 0.5616438356, 0.2681017613),
    "70%": (0.0860534125, 0.3827893175, 0.5311572700),
}


def set_seed(seed):
    # Identik set_seed() di scripts/45, 46, 48, 67, 68
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tahan_standby():
    """Minta Windows tidak tidur dan tidak mematikan layar selama proses ini hidup
    (SetThreadExecutionState, berlaku sampai proses berakhir). Tidak mengubah
    pengaturan daya. Uji 2026-10-05 menunjukkan Modern Standby menghentikan
    training saat laptop dibiarkan. Tidak mencegah standby karena lid ditutup
    atau baterai habis."""
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    ok = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    print(f"[DAYA] Penahan standby aktif selama proses berjalan: {'ya' if ok else 'GAGAL'}", flush=True)


def nama_checkpoint(metode, pct, seed, epochs):
    nama = {
        "per_rasio": f"multicriteria_per_rasio_{pct}pct_{epochs}ep_seed{seed}.pth",
        "kontrol": f"baseline_kontrol_rasio0_{epochs}ep_seed{seed}.pth",
        "seragam": f"ablasi_seragam_{pct}pct_seed{seed}.pth",
        "l1": f"ablation_l1_{pct}pct_{epochs}ep_seed{seed}.pth",
        "gm": f"ablation_gmexp_{pct}pct_{epochs}ep_seed{seed}.pth",
        "entropy": f"ablation_entropy_{pct}pct_{epochs}ep_traincal_seed{seed}.pth",
    }[metode]
    # Pengaman: setiap checkpoint yang ditulis skrip ini wajib berakhiran _seed{seed}.pth,
    # sehingga checkpoint lama tanpa akhiran seed (run berurutan) tidak mungkin tertimpa.
    assert nama.endswith(f"_seed{seed}.pth"), nama
    return nama


def rencana_tahap(tahap):
    if tahap == "A":
        return ([("A", "per_rasio", pct, s) for pct in RATIOS_PCT for s in SEEDS_TAMBAHAN] +
                [("A", "per_rasio", pct, SEED_RESET) for pct in RATIOS_SEED42_ULANG_PCT])
    if tahap == "B":
        return [("B", "kontrol", 0, s) for s in SEEDS_TAMBAHAN]
    if tahap == "C":
        return [("C", "seragam", pct, s) for pct in RATIOS_SERAGAM_PCT for s in SEEDS_TAMBAHAN]
    if tahap == "D":
        return [("D", k, pct, s) for k in KRITERIA_TUNGGAL for pct in RATIOS_PCT for s in SEEDS_TAMBAHAN]
    if tahap == "E":
        return [("E", k, pct, SEED_RESET) for k in KRITERIA_TUNGGAL for pct in RATIOS_PCT]
    raise ValueError(f"Tahap tidak dikenal: {tahap}")


def muat_bobot_terverifikasi():
    with open(PER_RASIO_PATH, encoding="utf-8") as f:
        bobot = json.load(f)["bobot_per_rasio"]
    print("\n[BOBOT] Dibaca dari outputs/multicriteria_per_rasio.json (bobot_per_rasio), tidak dihitung ulang:")
    print("        rasio |     w_L1     |     w_GM     |    w_Ent")
    for r, (e1, e2, e3) in BOBOT_TERVERIFIKASI.items():
        w = bobot[r]
        nilai = (w["w_l1"], w["w_gm"], w["w_entropi"])
        print(f"        {r:>4}  | {nilai[0]:.10f} | {nilai[1]:.10f} | {nilai[2]:.10f}")
        if any(abs(a - b) > 1e-10 for a, b in zip(nilai, (e1, e2, e3))):
            raise SystemExit(f"[BERHENTI] Bobot {r} di JSON tidak cocok dengan nilai terverifikasi. "
                             f"Tidak ada training yang dijalankan.")
    print("[BOBOT] Ketujuh set cocok dengan nilai terverifikasi (Langkah 1).")
    return bobot


def siapkan_mask(model_baseline, device, bobot):
    print("\n[SKOR] Menghitung skor L1, GM-Ekspansi, Entropi sekali dari baseline_9class.pth...")
    dataloaders_scoring, _ = get_dataloaders(SPLIT_DIR)
    l1 = compute_l1_scores(model_baseline)
    gm = hitung_skor_gm_ekspansi_semua_layer(model_baseline)
    ent = compute_entropy_scores(
        model_baseline, dataloaders_scoring["train"], device, samples_per_class=20, seed=CFG.SEED
    )
    masks = {}
    for pct in RATIOS_PCT:
        w = bobot[f"{pct}%"]
        imp = compute_importance_scores(l1, gm, ent, w1=w["w_l1"], w2=w["w_gm"], w3=w["w_entropi"])
        masks[("per_rasio", pct)] = get_pruning_mask(imp, pct / 100)
    imp_seragam = compute_importance_scores(l1, gm, ent, w1=1 / 3, w2=1 / 3, w3=1 / 3)
    for pct in RATIOS_SERAGAM_PCT:
        masks[("seragam", pct)] = get_pruning_mask(imp_seragam, pct / 100)
    for nama, skor in (("l1", l1), ("gm", gm), ("entropy", ent)):
        skor_norm = normalize_min_max(skor)
        for pct in RATIOS_PCT:
            masks[(nama, pct)] = get_pruning_mask(skor_norm, pct / 100)

    # Cek: pada rasio yang sama, jumlah channel dipangkas per lapisan identik untuk semua metode
    print("\n[CEK MASK] Jumlah channel dipangkas per rasio (harus sama untuk semua metode):")
    for pct in RATIOS_PCT:
        jumlah = {}
        for (metode, p), m in masks.items():
            if p == pct:
                jumlah[metode] = tuple(int((~m[i]).sum().item()) for i in sorted(m))
        semua_sama = len(set(jumlah.values())) == 1
        total = sum(next(iter(jumlah.values())))
        print(f"    {pct}%: {sorted(jumlah)} total dipangkas={total} per-lapisan identik={semua_sama}")
        if not semua_sama:
            raise SystemExit(f"[BERHENTI] Jumlah channel per lapisan berbeda antar metode di {pct}%.")
    return masks


def jalankan_run(metode, pct, seed, masks, device, model_baseline, ckpt_dir, epochs):
    ckpt_name = nama_checkpoint(metode, pct, seed, epochs)
    ckpt_path = ckpt_dir / ckpt_name

    set_seed(seed)
    dataloaders, dataset_sizes = get_dataloaders(SPLIT_DIR)

    t0 = time.time()
    if ckpt_path.exists():
        print(f"[SKIP] {metode} {pct}% seed={seed}: checkpoint sudah ada ({ckpt_name})", flush=True)
        model, _ = load_checkpoint(ckpt_path, device)
        dilatih = False
    else:
        if metode == "kontrol":
            # Seperti skrip 67: baseline dimuat ulang tiap run, tanpa pruning
            model_awal, _ = load_checkpoint(BASELINE_CKPT, device)
        else:
            model_awal = apply_pruning(model_baseline, masks[(metode, pct)])
        # Simpan dulu ke file sementara lalu ganti nama, supaya listrik mati saat
        # menyimpan tidak meninggalkan checkpoint rusak yang nanti dianggap lengkap.
        tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
        model, _ = train_model(
            model=model_awal,
            dataloaders=dataloaders,
            dataset_sizes=dataset_sizes,
            num_epochs=epochs,
            lr=CFG.FINETUNE_LR,
            device=device,
            checkpoint_path=tmp_path,
            phase_name=f"{metode} {pct}% seed={seed}",
        )
        os.replace(tmp_path, ckpt_path)
        print(f"[INFO] Checkpoint final: {ckpt_path}", flush=True)
        dilatih = True
    durasi = time.time() - t0

    metrics_val, _, _ = evaluate_model(model, dataloaders["val"], device)
    metrics_test, _, _ = evaluate_model(model, dataloaders["test"], device)
    cm = metrics_test["confusion_matrix"]
    print(f"[HASIL] {metode} {pct}% seed={seed}: val={metrics_val['accuracy'] * 100:.2f}%  "
          f"test={metrics_test['accuracy'] * 100:.2f}%  ({durasi / 60:.1f} menit)", flush=True)
    return {
        "accuracy": float(metrics_test["accuracy"]),
        "f1_score": float(metrics_test.get("f1_score", float("nan"))),
        "val_accuracy": float(metrics_val["accuracy"]),
        "correct": int(cm.trace()),
        "total": int(cm.sum()),
        "num_params": count_parameters(model),
        "checkpoint": ckpt_name,
        "dilatih_di_run_ini": dilatih,
        "durasi_detik": durasi,
        "seed_direset_per_run": True,
    }


def simpan(hasil, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tahap", default="A,B,C,D,E")
    p.add_argument("--daftar", action="store_true")
    p.add_argument("--uji", default=None)
    p.add_argument("--epochs", type=int, default=CFG.BASELINE_EPOCHS)
    p.add_argument("--hanya", default=None)
    args = p.parse_args()

    tahap_list = [t.strip().upper() for t in args.tahap.split(",") if t.strip()]
    rencana = [run for t in tahap_list for run in rencana_tahap(t)]
    if args.hanya:
        if not args.uji:
            raise SystemExit("--hanya hanya boleh dipakai bersama --uji")
        m, r, s = args.hanya.split(":")
        rencana = [x for x in rencana if (x[1], x[2], x[3]) == (m, int(r), int(s))]
    if args.uji is None and args.epochs != CFG.BASELINE_EPOCHS:
        raise SystemExit("Epoch selain 30 hanya boleh di mode --uji")

    ckpt_dir = Path(args.uji) if args.uji else CFG.CHECKPOINT_DIR
    out_path = (Path(args.uji) / RESULTS_NAMA) if args.uji else (CFG.OUTPUT_DIR / RESULTS_NAMA)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("5 SEED -- TAHAP " + ", ".join(tahap_list) + (f"  [MODE UJI -> {ckpt_dir}]" if args.uji else ""))
    print("=" * 78)
    print(f"  Seed tambahan : {SEEDS_TAMBAHAN}, seed 42 di-reset untuk A(20/60%) dan E")
    print(f"  Epoch         : {args.epochs}, LR {CFG.FINETUNE_LR}, batch {CFG.BATCH_SIZE}")
    print(f"  Device        : {PERANGKAT}  (torch {torch.__version__}, {torch.get_num_threads()} thread)")
    print(f"  Jumlah run    : {len(rencana)}")
    for i, (t, m, pct, s) in enumerate(rencana, 1):
        nama = nama_checkpoint(m, pct, s, args.epochs)
        ada = (ckpt_dir / nama).exists()
        print(f"    {i:3d}. [{t}] {m:<9} {pct:>2}% seed={s:<4} -> {nama}{'  (SUDAH ADA, skip)' if ada else ''}")
    if args.daftar:
        return

    tahan_standby()
    device = torch.device(PERANGKAT)
    for jalur in (BASELINE_CKPT, SPLIT_DIR, PER_RASIO_PATH):
        if not Path(jalur).exists():
            raise SystemExit(f"[ERROR] {jalur} tidak ditemukan.")

    bobot = muat_bobot_terverifikasi()
    model_baseline, _ = load_checkpoint(BASELINE_CKPT, device)
    model_baseline.eval()
    masks = siapkan_mask(model_baseline, device, bobot)

    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            hasil = json.load(f)
        print(f"\n[INFO] Melanjutkan dari hasil yang sudah ada: {out_path}")
    else:
        hasil = {
            "deskripsi": ("Seed tambahan 7 dan 99 untuk semua metode Tabel II, plus seed 42 di-reset "
                          "untuk formula aktif 20%/60% dan ketiga kriteria tunggal. Metode tidak berubah. "
                          "CLAUDE.md Bagian 8 butir 16."),
            "seed_tambahan": SEEDS_TAMBAHAN,
            "seed_tambahan_ditetapkan": "2026-10-05, sebelum training dimulai",
            "titik_awal": BASELINE_CKPT.name,
            "epochs": args.epochs,
            "lr": CFG.FINETUNE_LR,
            "weight_decay": CFG.WEIGHT_DECAY,
            "batch_size": CFG.BATCH_SIZE,
            "scheduler": "StepLR(step_size=10, gamma=0.1)",
            "bobot_per_rasio_dipakai": {r: {k: bobot[r][k] for k in ("w_l1", "w_gm", "w_entropi")}
                                        for r in BOBOT_TERVERIFIKASI},
            "sumber_bobot": "outputs/multicriteria_per_rasio.json (bobot_per_rasio), tidak dihitung ulang",
            "catatan_inferensi": ("Waktu inferensi yang dicetak evaluate_model di log run ini HANYA diagnostik "
                                  "dan sengaja tidak disimpan di JSON. Pengukuran di dalam run training tidak "
                                  "terkendali (Modern Standby, beban CPU, urutan model tidak diselang-seling). "
                                  "Angka inferensi untuk paper dan tesis: outputs/inferensi_ulang_satu_sesi.json "
                                  "(skrip 65) atau pengukuran ulang satu sesi setelah semua training selesai."),
            "perangkat": {
                "device": PERANGKAT,
                "prosesor": platform.processor() or platform.machine(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "num_threads": torch.get_num_threads(),
            },
            "runs": {},
            "status": "BERJALAN",
        }

    t_mulai = time.time()
    for i, (t, m, pct, s) in enumerate(rencana, 1):
        jalan = time.time() - t_mulai
        print(f"\n>>> Run {i}/{len(rencana)} | tahap {t} | {m} {pct}% seed={s} "
              f"| Waktu berjalan: {jalan / 60:.1f} menit ({jalan / 3600:.2f} jam)", flush=True)
        rekaman = jalankan_run(m, pct, s, masks, device, model_baseline, ckpt_dir, args.epochs)
        rekaman["tahap"] = t
        hasil["runs"].setdefault(m, {}).setdefault(f"{pct}%", {})[str(s)] = rekaman
        hasil["status"] = "BERJALAN"
        simpan(hasil, out_path)
        print(f"[INFO] Hasil sementara disimpan: {out_path}", flush=True)

    hasil["status"] = "SELESAI" if not args.hanya else "UJI"
    hasil["tahap_dijalankan_terakhir"] = tahap_list
    hasil["waktu_sesi_terakhir_detik"] = time.time() - t_mulai
    simpan(hasil, out_path)
    print(f"\n[SELESAI] {len(rencana)} run. Hasil: {out_path}")


if __name__ == "__main__":
    main()
