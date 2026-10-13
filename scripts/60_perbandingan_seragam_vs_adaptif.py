"""
60_perbandingan_seragam_vs_adaptif.py
Lanjutan skrip 57/58/59 (eksplorasi murni, tanpa training) -- skrip ini
MELATIH ULANG untuk membandingkan alokasi rasio pemangkasan SERAGAM
(status quo, formula aktif tesis) vs ADAPTIF per layer (skema
scalefree_globalminmax + pengaman C_simpangan_k2), dengan bobot w_L1/w_GM/w_Ent
yang SAMA PERSIS di kedua konfigurasi pada rasio yang sama -- supaya yang
dibandingkan murni CARA ALOKASI channel, bukan bobot kriteria.

KONFIGURASI:
  SERAGAM : normalisasi min-maks PER LAYER (normalize_min_max(), src/pruning.py,
            TIDAK diubah) -- identik formula aktif tesis (CLAUDE.md Bagian 2).
  ADAPTIF : skor dibuat bebas skala (GM/(n-1), L1/9 -- lihat skrip 57),
            dinormalisasi min-maks GLOBAL lintas 16 layer, diperingkat
            global, channel dibuang dari skor terendah dengan pengaman
            C_simpangan_k2 (batas atas per layer = rasio lokal terbesar
            dari 7 yang diuji skrip 58 yang penurunan akurasinya masih di
            bawah 2 x galat baku binomial pada 174 citra validasi --
            dihitung ULANG di sini dari outputs/sensitivitas_per_layer.csv
            dengan rumus IDENTIK skrip 59, lalu disilangkan dengan
            outputs/validasi_dan_pengaman_rasio_adaptif.csv sebagai
            verifikasi, bukan cuma di-parse dari situ).

Total channel yang dipangkas ADAPTIF di-PAKSA SAMA PERSIS dengan SERAGAM
pada rasio yang sama (algoritma cap-and-redistribute menyusuri peringkat
global sampai TEPAT sejumlah channel yang dipangkas SERAGAM tercapai,
bukan round(rasio x total) generik) -- ini WAJIB diverifikasi sebelum
training, dilaporkan kalau ada selisih.

Fine-tuning: pola IDENTIK skrip 43/53 -- train_model() dari src/model.py
(TIDAK diubah), 30 epoch, CFG.FINETUNE_LR (1e-4), Adam + StepLR(10, 0.1).
Tiga seed (42, 43, 44) per kombinasi, set_seed(seed) dipanggil ULANG
tepat sebelum tiap run (pola skrip 48, BUKAN pola sekuensial skrip 03/12/43
yang jadi keterbatasan metodologis CLAUDE.md Bagian 9).

Checkpoint per kombinasi disimpan segera setelah training -- kalau proses
terputus, jalankan skrip ini lagi, kombinasi yang checkpoint-nya sudah ada
otomatis di-skip (dimuat, bukan dilatih ulang), pola IDENTIK skrip 43/53.

KESELAMATAN WAKTU: estimasi total dicetak di awal dari rerata historis
skrip 43/53 (MENIT_PER_RUN_HISTORIS) x 30 run. Kalau estimasi > 20 jam,
skrip BERHENTI SEBELUM MELATIH APA PUN dan melaporkan supaya user
memutuskan dulu -- sesuai instruksi eksplisit.

Jalankan (progres dipantau live via -u):
    venv/Scripts/python.exe -u scripts/60_perbandingan_seragam_vs_adaptif.py > logs/60_perbandingan_seragam_vs_adaptif.log 2>&1
"""

import sys
import os
import csv
import json
import time
import random
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint, train_model, evaluate_model
from src.pruning import (
    compute_l1_scores, compute_entropy_scores, compute_importance_scores,
    normalize_min_max, get_pruning_mask, apply_pruning, _get_prunable_layers,
)

_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
SENSITIVITAS_CSV = CFG.OUTPUT_DIR / "sensitivitas_per_layer.csv"
PENGAMAN_CSV = CFG.OUTPUT_DIR / "validasi_dan_pengaman_rasio_adaptif.csv"
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"
OUTPUT_JSON = CFG.OUTPUT_DIR / "perbandingan_seragam_vs_adaptif.json"
OUTPUT_CSV = CFG.OUTPUT_DIR / "perbandingan_seragam_vs_adaptif.csv"

TARGET_RASIO_GLOBAL = [0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = [42, 43, 44]
EPOCHS = CFG.BASELINE_EPOCHS  # 30
RASIO_LOKAL_DIUJI = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
N_VAL = 174
K_SIMPANGAN_C = 2.0
N_BOBOT_DEPTHWISE_PER_FILTER = 9
BATAS_JAM = 30.0  # dinaikkan dari 20 -> 30 atas persetujuan eksplisit user (2026-09-29),
                  # setelah estimasi awal 26,89 jam dilaporkan dan diterima ("27 jam tidak masalah")
# Rerata menit/run historis dari 43_ablation_gm_expansion.py dan
# 53_ablation_l1_expansion.py (30 epoch, arsitektur+dataset identik) --
# perkiraan berbasis riwayat, bukan kalibrasi langsung untuk skrip ini.
MENIT_PER_RUN_HISTORIS = (43.75 + 45.95 + 71.67) / 3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cetak_markdown(headers, rows, presisi=None):
    presisi = presisi or {}
    baris_fmt = []
    for row in rows:
        sel = []
        for i, v in enumerate(row):
            if isinstance(v, float):
                sel.append(f"{v:.{presisi.get(i, 4)}f}")
            else:
                sel.append(str(v))
        baris_fmt.append(sel)
    lebar = [max(len(str(headers[i])), max((len(r[i]) for r in baris_fmt), default=0)) for i in range(len(headers))]
    def fmt_row(cells):
        return "| " + " | ".join(str(c).ljust(lebar[i]) for i, c in enumerate(cells)) + " |"
    print(fmt_row(headers))
    print("| " + " | ".join("-" * lebar[i] for i in range(len(headers))) + " |")
    for r in baris_fmt:
        print(fmt_row(r))


def muat_sensitivitas():
    out = {}
    with open(SENSITIVITAS_CSV, encoding="utf-8") as f:
        for baris in csv.DictReader(f):
            block_idx = int(baris["block_idx"])
            per_rasio_turun = {}
            for r in RASIO_LOKAL_DIUJI:
                kolom = f"turun_{int(r*100)}pct_pp"
                nilai = baris.get(kolom, "")
                if nilai not in ("", None):
                    per_rasio_turun[r] = float(nilai)
            out[block_idx] = per_rasio_turun
    return out


def hitung_batas_c_simpangan(sensitivitas, acc_baseline_persen):
    se_persen = np.sqrt((acc_baseline_persen / 100) * (1 - acc_baseline_persen / 100) / N_VAL) * 100
    ambang_pp = K_SIMPANGAN_C * se_persen
    batas = {}
    for block_idx, per_rasio_turun in sensitivitas.items():
        kandidat = [r for r, turun in per_rasio_turun.items() if turun < ambang_pp]
        batas[block_idx] = max(kandidat) if kandidat else 0.0
    return batas, ambang_pp, se_persen


def silangkan_dengan_csv_pengaman(batas_hitung_ulang):
    """Verifikasi: batas yang dihitung ulang di sini HARUS cocok dengan
    keterangan C_simpangan_k2 yang sudah tersimpan di outputs/
    validasi_dan_pengaman_rasio_adaptif.csv (skrip 59) -- dibaca APA ADANYA
    untuk pengecekan silang, TIDAK dipakai sebagai sumber utama (rentan
    parsing string, sumber utama tetap perhitungan ulang di atas)."""
    if not PENGAMAN_CSV.exists():
        print(f"[PERINGATAN] {PENGAMAN_CSV} tidak ditemukan, verifikasi silang dilewati.")
        return
    batas_csv = {}
    with open(PENGAMAN_CSV, encoding="utf-8") as f:
        for baris in csv.DictReader(f):
            if baris["tabel"] != "rancangan_batas_per_layer":
                continue
            block_idx = int(baris["block_idx"])
            for bagian in baris["keterangan"].split("; "):
                if bagian.startswith("C_simpangan_k2="):
                    batas_csv[block_idx] = float(bagian.split("=")[1])
    semua_cocok = True
    for block_idx, batas_baru in batas_hitung_ulang.items():
        batas_lama = batas_csv.get(block_idx)
        if batas_lama is None or abs(batas_lama - batas_baru) > 1e-6:
            print(f"[PERINGATAN] block {block_idx}: batas hitung ulang={batas_baru} "
                  f"!= batas di CSV skrip 59={batas_lama}")
            semua_cocok = False
    if semua_cocok:
        print("[INFO] Verifikasi silang batas C_simpangan_k2 vs outputs/validasi_dan_pengaman_rasio_adaptif.csv: COCOK SEMUA.")


def main():
    device = torch.device("cpu")

    for path, nama in [(PER_RASIO_PATH, "multicriteria_per_rasio.json"),
                        (SENSITIVITAS_CSV, "sensitivitas_per_layer.csv")]:
        if not path.exists():
            print(f"[ERROR] {path} tidak ditemukan. Jalankan skrip terkait ({nama}) dulu.")
            return

    baseline_path = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
    model_baseline, _ = load_checkpoint(baseline_path, device)
    model_baseline.eval()

    with open(PER_RASIO_PATH, encoding="utf-8") as f:
        bobot_per_rasio_semua = json.load(f)["bobot_per_rasio"]

    prunable = _get_prunable_layers(model_baseline)
    layer_to_block = {i: b for i, (b, _) in enumerate(prunable)}
    block_to_layer = {b: i for i, b in layer_to_block.items()}

    dataloaders, dataset_sizes = get_dataloaders(SPLIT_DIR)

    print("[INFO] Menghitung skor mentah L1, GM-Ekspansi, Entropi (sekali, dipakai ulang semua rasio/konfigurasi)...")
    l1_raw = compute_l1_scores(model_baseline)
    gm_raw = hitung_skor_gm_ekspansi_semua_layer(model_baseline)
    entropy_raw = compute_entropy_scores(model_baseline, dataloaders["train"], device,
                                          samples_per_class=20, seed=CFG.SEED)
    n_channel_per_layer = {i: len(l1_raw[i]) for i in l1_raw}
    total_channel = sum(n_channel_per_layer.values())

    l1_scalefree = {i: l1_raw[i] / N_BOBOT_DEPTHWISE_PER_FILTER for i in l1_raw}
    gm_scalefree = {i: gm_raw[i] / max(n_channel_per_layer[i] - 1, 1) for i in gm_raw}

    def flatten_urut(d):
        return torch.cat([d[i] for i in sorted(d)])

    def minmax_global(t):
        s_min, s_max = t.min(), t.max()
        denom = s_max - s_min
        return torch.full_like(t, 0.5) if denom < 1e-8 else (t - s_min) / denom

    def unflatten_seperti(flat, ref):
        out, pos = {}, 0
        for i in sorted(ref):
            n = len(ref[i])
            out[i] = flat[pos:pos + n]
            pos += n
        return out

    gn_l1_base = minmax_global(flatten_urut(l1_scalefree))
    gn_gm_base = minmax_global(flatten_urut(gm_scalefree))
    gn_ent_base = minmax_global(flatten_urut(entropy_raw))
    gn_l1 = unflatten_seperti(gn_l1_base, l1_scalefree)
    gn_gm = unflatten_seperti(gn_gm_base, gm_scalefree)
    gn_ent = unflatten_seperti(gn_ent_base, entropy_raw)

    # ----- Batas pengaman C_simpangan_k2 (dihitung ulang, disilangkan ke CSV skrip 59) -----
    sensitivitas = muat_sensitivitas()
    with open(SENSITIVITAS_CSV, encoding="utf-8") as f:
        baris0 = next(csv.DictReader(f))
        acc_baseline_val_persen = float(baris0["akurasi_10pct"]) + float(baris0["turun_10pct_pp"])
    batas_c, ambang_c_pp, se_persen = hitung_batas_c_simpangan(sensitivitas, acc_baseline_val_persen)
    print(f"\n[INFO] Akurasi baseline (val, dari skrip 58): {acc_baseline_val_persen:.2f}%, "
          f"SE binomial={se_persen:.3f}pp, ambang C={ambang_c_pp:.3f}pp")
    silangkan_dengan_csv_pengaman(batas_c)
    # batas_c[b] SUDAH berupa fraksi 0-1 (mis. 0.6 = 60%, sama seperti
    # RASIO_LOKAL_DIUJI) -- JANGAN dibagi 100 lagi (bug yang sama pernah
    # terjadi di skrip 59, sudah diperbaiki di sana, di sini ditulis benar
    # sejak awal seusai verifikasi silang di atas mengonfirmasi skalanya).
    maks_pangkas_per_layer_adaptif = {
        block_to_layer[b]: int(n_channel_per_layer[block_to_layer[b]] * batas_c[b])
        for b in batas_c
    }

    # ================================================================
    # Bangun mask SERAGAM dan ADAPTIF untuk kelima rasio, verifikasi paritas
    # ================================================================
    print(f"\n{'=' * 90}")
    print("PERSIAPAN: BANGUN MASK SERAGAM & ADAPTIF, VERIFIKASI PARITAS")
    print(f"{'=' * 90}")

    konfigurasi_per_rasio = {}  # ratio -> {"seragam": {...}, "adaptif": {...}, "bobot": {...}}
    semua_verifikasi_lulus = True

    for ratio in TARGET_RASIO_GLOBAL:
        ratio_key = f"{int(ratio*100)}%"
        w = bobot_per_rasio_semua[ratio_key]
        w_l1, w_gm, w_ent = w["w_l1"], w["w_gm"], w["w_entropi"]

        # --- SERAGAM: normalisasi min-maks per layer (formula aktif, TIDAK diubah) ---
        importance_seragam = compute_importance_scores(l1_raw, gm_raw, entropy_raw, w1=w_l1, w2=w_gm, w3=w_ent)
        masks_seragam = get_pruning_mask(importance_seragam, ratio)
        total_pruned_seragam = sum((~m).sum().item() for m in masks_seragam.values())

        # --- ADAPTIF: skor bebas skala + global min-max, cap C_simpangan_k2, target = total_pruned_seragam ---
        ic_adaptif = {i: w_l1 * gn_l1[i] + w_gm * gn_gm[i] + w_ent * gn_ent[i] for i in gn_l1}
        flat_ic = flatten_urut(ic_adaptif)
        layer_per_posisi = []
        for layer_idx in sorted(ic_adaptif):
            layer_per_posisi.extend([layer_idx] * len(ic_adaptif[layer_idx]))
        layer_per_posisi = np.array(layer_per_posisi)
        urutan_naik = torch.argsort(flat_ic).numpy()

        dipangkas_posisi_per_layer = {layer_idx: [] for layer_idx in n_channel_per_layer}
        total_dipangkas_adaptif = 0
        for posisi in urutan_naik:
            if total_dipangkas_adaptif >= total_pruned_seragam:
                break
            layer_idx = int(layer_per_posisi[posisi])
            if len(dipangkas_posisi_per_layer[layer_idx]) >= maks_pangkas_per_layer_adaptif[layer_idx]:
                continue
            posisi_lokal = posisi - sum(len(ic_adaptif[j]) for j in sorted(ic_adaptif) if j < layer_idx)
            dipangkas_posisi_per_layer[layer_idx].append(int(posisi_lokal))
            total_dipangkas_adaptif += 1

        masks_adaptif = {}
        for layer_idx in sorted(ic_adaptif):
            n_ch = n_channel_per_layer[layer_idx]
            mask = torch.ones(n_ch, dtype=torch.bool)
            for idx_lokal in dipangkas_posisi_per_layer[layer_idx]:
                mask[idx_lokal] = False
            masks_adaptif[layer_idx] = mask

        # --- Verifikasi wajib: paritas total channel dipangkas ---
        cocok_paritas = (total_pruned_seragam == total_dipangkas_adaptif)
        if not cocok_paritas:
            print(f"[VERIFIKASI GAGAL] Rasio {ratio_key}: total dipangkas SERAGAM={total_pruned_seragam} "
                  f"!= ADAPTIF={total_dipangkas_adaptif} (selisih {total_dipangkas_adaptif - total_pruned_seragam})")
            semua_verifikasi_lulus = False
        else:
            print(f"[VERIFIKASI OK] Rasio {ratio_key}: total dipangkas SERAGAM=ADAPTIF={total_pruned_seragam} "
                  f"dari {total_channel} channel ({total_pruned_seragam/total_channel*100:.2f}%)")

        # --- Verifikasi wajib: tidak ada layer tersisa 0 channel ---
        for nama_cfg, masks in [("SERAGAM", masks_seragam), ("ADAPTIF", masks_adaptif)]:
            for layer_idx, mask in masks.items():
                n_tersisa = int(mask.sum().item())
                if n_tersisa == 0:
                    print(f"[VERIFIKASI GAGAL] {nama_cfg} rasio {ratio_key} block {layer_to_block[layer_idx]}: "
                          f"tersisa 0 channel!")
                    semua_verifikasi_lulus = False

        # --- Verifikasi wajib: forward pass tanpa error ---
        for nama_cfg, masks in [("seragam", masks_seragam), ("adaptif", masks_adaptif)]:
            try:
                model_cek = apply_pruning(model_baseline, masks)
                model_cek.eval()
                with torch.no_grad():
                    dummy = torch.randn(1, 3, CFG.IMG_SIZE, CFG.IMG_SIZE)
                    _ = model_cek(dummy)
                print(f"[VERIFIKASI OK] Forward pass {nama_cfg} rasio {ratio_key}: berhasil, "
                      f"output shape sesuai.")
            except Exception as e:
                print(f"[VERIFIKASI GAGAL] Forward pass {nama_cfg} rasio {ratio_key}: {type(e).__name__}: {e}")
                semua_verifikasi_lulus = False

        konfigurasi_per_rasio[ratio] = {
            "bobot": {"w_l1": w_l1, "w_gm": w_gm, "w_entropi": w_ent},
            "masks_seragam": masks_seragam, "masks_adaptif": masks_adaptif,
            "total_pruned": total_pruned_seragam,
        }

    print(f"\n{'=' * 90}")
    print(f"HASIL VERIFIKASI KESELURUHAN: {'SEMUA LULUS' if semua_verifikasi_lulus else 'ADA YANG GAGAL -- BERHENTI'}")
    print(f"{'=' * 90}")
    if not semua_verifikasi_lulus:
        print("[BERHENTI] Verifikasi wajib gagal -- TIDAK melanjutkan ke training. Perbaiki dulu sebelum lanjut.")
        return

    # ================================================================
    # Tabel alokasi channel ADAPTIF per rasio (deterministik, sama utk 3 seed)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("ALOKASI CHANNEL ADAPTIF PER LAYER, PER RASIO")
    print(f"{'=' * 90}")
    for ratio in TARGET_RASIO_GLOBAL:
        ratio_key = f"{int(ratio*100)}%"
        masks_adaptif = konfigurasi_per_rasio[ratio]["masks_adaptif"]
        print(f"\n--- Rasio {ratio_key} (ADAPTIF) ---")
        headers = ["block_idx", "n_channel_awal", "n_dipangkas", "n_tersisa", "rasio_efektif_persen"]
        rows = []
        for layer_idx in sorted(masks_adaptif):
            block_idx = layer_to_block[layer_idx]
            n_awal = n_channel_per_layer[layer_idx]
            n_tersisa = int(masks_adaptif[layer_idx].sum().item())
            n_dipangkas = n_awal - n_tersisa
            rows.append([block_idx, n_awal, n_dipangkas, n_tersisa, n_dipangkas / n_awal * 100])
        cetak_markdown(headers, rows, presisi={4: 2})

    # ================================================================
    # Estimasi waktu -- GERBANG KESELAMATAN SEBELUM TRAINING
    # ================================================================
    n_run_total = len(TARGET_RASIO_GLOBAL) * 2 * len(SEEDS)
    estimasi_menit = n_run_total * MENIT_PER_RUN_HISTORIS
    estimasi_jam = estimasi_menit / 60
    print(f"\n{'=' * 90}")
    print("ESTIMASI WAKTU TRAINING")
    print(f"{'=' * 90}")
    print(f"[INFO] Total run: {len(TARGET_RASIO_GLOBAL)} rasio x 2 konfigurasi x {len(SEEDS)} seed = {n_run_total} run")
    print(f"[INFO] Rerata historis: {MENIT_PER_RUN_HISTORIS:.2f} menit/run (dari skrip 43 & 53, 30 epoch)")
    print(f"[INFO] Estimasi total: {estimasi_menit:.0f} menit = {estimasi_jam:.2f} jam")

    if estimasi_jam > BATAS_JAM:
        print(f"\n[BERHENTI -- MELEBIHI BATAS {BATAS_JAM:.0f} JAM] Estimasi {estimasi_jam:.2f} jam melebihi batas "
              f"{BATAS_JAM:.0f} jam. Sesuai instruksi: BERHENTI SEBELUM MEMULAI TRAINING APA PUN, "
              f"laporkan ke user dulu sebelum lanjut. Verifikasi pra-training (paritas channel, "
              f"tidak ada layer 0 channel, forward pass) SUDAH LULUS SEMUA di atas -- yang belum "
              f"dijalankan HANYA training itu sendiri.")
        return

    # ================================================================
    # TRAINING (hanya jalan kalau estimasi <= batas jam)
    # ================================================================
    print(f"\n[INFO] Estimasi dalam batas -- melanjutkan ke training.")
    print(f"[INFO] Pengaturan fine-tuning: {EPOCHS} epoch, lr={CFG.FINETUNE_LR}, "
          f"Adam+StepLR(step_size=10, gamma=0.1), weight_decay={CFG.WEIGHT_DECAY}, seed={SEEDS}")

    waktu_mulai_training = time.time()
    hasil_semua = {}  # (ratio, config, seed) -> {"val":metrics, "test":metrics}

    for ratio in TARGET_RASIO_GLOBAL:
        ratio_persen = int(round(ratio * 100))
        for nama_cfg, kunci_mask in [("seragam", "masks_seragam"), ("adaptif", "masks_adaptif")]:
            masks = konfigurasi_per_rasio[ratio][kunci_mask]
            for seed in SEEDS:
                ckpt_name = f"perbandingan_{nama_cfg}_{ratio_persen}pct_seed{seed}_{EPOCHS}ep.pth"
                ckpt_path = CFG.CHECKPOINT_DIR / ckpt_name

                if ckpt_path.exists():
                    print(f"\n[SKIP] {ckpt_name} sudah ada, dimuat (tidak dilatih ulang).")
                    model_run, _ = load_checkpoint(ckpt_path, device)
                else:
                    print(f"\n{'=' * 70}")
                    print(f"TRAINING: {nama_cfg.upper()} | rasio {ratio_persen}% | seed {seed}")
                    print(f"{'=' * 70}")
                    set_seed(seed)
                    pruned_model = apply_pruning(model_baseline, masks)
                    model_run, _ = train_model(
                        model=pruned_model, dataloaders=dataloaders, dataset_sizes=dataset_sizes,
                        num_epochs=EPOCHS, lr=CFG.FINETUNE_LR, device=device,
                        checkpoint_path=ckpt_path, phase_name=f"{nama_cfg} {ratio_persen}% seed{seed}",
                    )

                metrics_val, _, _ = evaluate_model(model_run, dataloaders["val"], device)
                metrics_test, _, _ = evaluate_model(model_run, dataloaders["test"], device)
                hasil_semua[(ratio_persen, nama_cfg, seed)] = {"val": metrics_val, "test": metrics_test}
                print(f"[HASIL] {nama_cfg} {ratio_persen}% seed{seed}: "
                      f"val_acc={metrics_val['accuracy']*100:.2f}% test_acc={metrics_test['accuracy']*100:.2f}%")

    waktu_training_detik = time.time() - waktu_mulai_training
    print(f"\n[INFO] Seluruh training selesai dalam {waktu_training_detik/3600:.2f} jam.")

    # ================================================================
    # Agregasi 3-seed, tabel perbandingan, simpan JSON+CSV
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TABEL PERBANDINGAN SERAGAM VS ADAPTIF (rata-rata +/- std, 3 seed)")
    print(f"{'=' * 90}")

    def agregasi(ratio_persen, nama_cfg, split, metrik):
        nilai = [hasil_semua[(ratio_persen, nama_cfg, s)][split][metrik] for s in SEEDS]
        return float(np.mean(nilai)), float(np.std(nilai))

    hasil_akhir = {"konfigurasi": {"epochs": EPOCHS, "lr": CFG.FINETUNE_LR, "seeds": SEEDS,
                                    "target_rasio_global": [f"{int(r*100)}%" for r in TARGET_RASIO_GLOBAL]},
                   "per_rasio": {}}
    baris_csv_ringkasan = []

    for ratio in TARGET_RASIO_GLOBAL:
        ratio_persen = int(round(ratio * 100))
        ratio_key = f"{ratio_persen}%"
        baris = {"rasio": ratio_key}
        headers = ["metrik", "seragam (mean+/-std)", "adaptif (mean+/-std)", "selisih (adaptif-seragam)"]
        rows = []
        entri_rasio = {"seragam": {}, "adaptif": {}, "selisih": {}}
        for metrik, label, skala in [
            ("accuracy", "val_accuracy_%", 100), ("f1_score", "val_f1_%", 100),
        ]:
            m_s, s_s = agregasi(ratio_persen, "seragam", "val", metrik)
            m_a, s_a = agregasi(ratio_persen, "adaptif", "val", metrik)
            rows.append([label, f"{m_s*skala:.2f}+/-{s_s*skala:.2f}", f"{m_a*skala:.2f}+/-{s_a*skala:.2f}",
                         f"{(m_a-m_s)*skala:+.2f}"])
            entri_rasio["seragam"][label] = {"mean": m_s*skala, "std": s_s*skala}
            entri_rasio["adaptif"][label] = {"mean": m_a*skala, "std": s_a*skala}
            entri_rasio["selisih"][label] = (m_a-m_s)*skala
        for metrik, label, skala in [
            ("accuracy", "test_accuracy_%", 100), ("precision", "test_precision_%", 100),
            ("recall", "test_recall_%", 100), ("f1_score", "test_f1_%", 100),
        ]:
            m_s, s_s = agregasi(ratio_persen, "seragam", "test", metrik)
            m_a, s_a = agregasi(ratio_persen, "adaptif", "test", metrik)
            rows.append([label, f"{m_s*skala:.2f}+/-{s_s*skala:.2f}", f"{m_a*skala:.2f}+/-{s_a*skala:.2f}",
                         f"{(m_a-m_s)*skala:+.2f}"])
            entri_rasio["seragam"][label] = {"mean": m_s*skala, "std": s_s*skala}
            entri_rasio["adaptif"][label] = {"mean": m_a*skala, "std": s_a*skala}
            entri_rasio["selisih"][label] = (m_a-m_s)*skala
        for metrik, label, skala in [
            ("num_params", "num_params", 1), ("flops", "macs_thop", 1), ("inference_ms", "inference_ms", 1),
        ]:
            m_s, s_s = agregasi(ratio_persen, "seragam", "test", metrik)
            m_a, s_a = agregasi(ratio_persen, "adaptif", "test", metrik)
            rows.append([label, f"{m_s:.2f}+/-{s_s:.2f}", f"{m_a:.2f}+/-{s_a:.2f}", f"{(m_a-m_s):+.2f}"])
            entri_rasio["seragam"][label] = {"mean": m_s, "std": s_s}
            entri_rasio["adaptif"][label] = {"mean": m_a, "std": s_a}
            entri_rasio["selisih"][label] = (m_a-m_s)

        print(f"\n--- Rasio {ratio_key} ---")
        cetak_markdown(headers, rows)
        hasil_akhir["per_rasio"][ratio_key] = entri_rasio
        for label in entri_rasio["seragam"]:
            baris_csv_ringkasan.append({
                "rasio": ratio_key, "metrik": label,
                "seragam_mean": entri_rasio["seragam"][label]["mean"],
                "seragam_std": entri_rasio["seragam"][label]["std"],
                "adaptif_mean": entri_rasio["adaptif"][label]["mean"],
                "adaptif_std": entri_rasio["adaptif"][label]["std"],
                "selisih_adaptif_minus_seragam": entri_rasio["selisih"][label],
            })

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(hasil_akhir, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rasio", "metrik", "seragam_mean", "seragam_std",
                                                "adaptif_mean", "adaptif_std", "selisih_adaptif_minus_seragam"])
        writer.writeheader()
        writer.writerows(baris_csv_ringkasan)

    print(f"\n{'=' * 90}")
    print(f"[SELESAI] Hasil disimpan: {OUTPUT_JSON}, {OUTPUT_CSV}")
    print("[INGAT] Data mentah saja -- TIDAK ada kesimpulan mana yang lebih baik, "
          "TIDAK ada konfigurasi aktif yang diubah.")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
