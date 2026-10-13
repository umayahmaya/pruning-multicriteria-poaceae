"""
58_sensitivitas_per_layer.py
Pengukuran sensitivitas LANGSUNG tiap layer terhadap pemangkasan, sebagai
dasar alokasi rasio ADAPTIF per layer -- pendekatan baru menggantikan
pemeringkatan skor lintas-layer (skrip 57), yang terbukti tercemar artefak
skala (L1 mentah rho=-0,92 dengan jumlah channel, lihat CLAUDE.md/skrip 57).

TIDAK ADA fine-tuning, TIDAK mengubah skrip/konfigurasi/bobot apa pun. Murni
pengukuran: pangkas SATU layer saja (16 layer lain dibiarkan utuh), evaluasi
forward-pass di VALIDASI, ulangi untuk 7 rasio lokal x 16 layer = 112
percobaan.

TAHAP A -- Pengukuran sensitivitas
    Untuk tiap layer, tiap rasio lokal (10-70%): skor I(c) yang SUDAH ADA
    (bobot rasio 20% dari multicriteria_per_rasio.json, normalisasi
    min-maks PER LAYER seperti biasa -- sah di sini karena hanya SATU layer
    yang dipangkas, tidak ada perbandingan lintas layer). Rekonstruksi
    model: pola IDENTIK skrip 49 -- get_pruning_mask() lalu apply_pruning()
    dari src/pruning.py, TIDAK diubah. apply_pruning() men-deepcopy model
    di dalam dirinya sendiri (src/pruning.py:403), jadi model baseline
    otomatis tidak tercemar tanpa perlu penyalinan manual tambahan --
    dipakai ulang apa adanya untuk seluruh 112 percobaan.

    Mask HANYA berisi satu layer (bukan 16): get_pruning_mask({layer_idx:
    skor}, rasio) menghasilkan {layer_idx: mask}, lalu apply_pruning()
    men-skip layer mana pun yang TIDAK ada di dalam dict mask (lihat
    src/pruning.py:431-433) -- inilah mekanisme "layer lain dibiarkan
    utuh", bukan logika baru yang ditulis skrip ini.

    Evaluasi akurasi: forward-pass murni (bukan evaluate_model() di
    src/model.py -- fungsi itu MEMANGGIL measure_flops() dan
    measure_inference_time() yang jauh lebih lambat dan tidak relevan di
    sini, akan memperlambat 112 evaluasi tanpa guna). Skrip ini pakai
    helper akurasi-saja lokal.

    Estimasi waktu dicetak di awal dari waktu satu evaluasi baseline.
    Kalau elapsed time melebihi 30 menit di tengah jalan, skrip BERHENTI
    (tidak melanjutkan sisa percobaan), menyimpan hasil PARSIAL yang sudah
    ada, dan mencetak peringatan jelas -- sesuai instruksi eksplisit.

TAHAP B -- Tabel sensitivitas
    block_idx, jumlah channel, akurasi validasi + penurunan (poin
    persentase) di ketujuh rasio, kolom ringkasan rata-rata penurunan
    (ukuran sensitivitas), diurutkan dari PALING TAHAN ke PALING SENSITIF.

TAHAP C -- Pemeriksaan hubungan
    Korelasi Spearman: sensitivitas vs jumlah channel, sensitivitas vs
    block_idx (posisi/kedalaman). Juga korelasi Spearman antara urutan
    sensitivitas dan urutan rasio_efektif_persen (target 30%) dari KELIMA
    skema di outputs/eksplorasi_rasio_adaptif.csv (skrip 57) -- bukan
    dipilih satu, seluruh lima dilaporkan supaya tidak menebak skema mana
    yang dimaksud "skema global".

OUTPUT: outputs/sensitivitas_per_layer.csv + tabel markdown ke terminal.
Data mentah saja -- TIDAK ada penilaian layer mana sebaiknya dipangkas
lebih banyak, TIDAK ada usulan rumus alokasi.

Jalankan:
    venv/Scripts/python.exe scripts/58_sensitivitas_per_layer.py
"""

import sys
import os
import csv
import json
import time
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from scipy.stats import spearmanr

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint
from src.pruning import (
    compute_l1_scores, compute_entropy_scores, compute_importance_scores,
    get_pruning_mask, apply_pruning, _get_prunable_layers,
)

# ----- Impor dinamis hitung_skor_gm_ekspansi_semua_layer dari skrip 43 -----
# (pola identik skrip 44/45/46/48/49/51/52/54/55/57, src/pruning.py TIDAK diubah)
_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
ALOKASI_SKEMA_PATH = CFG.OUTPUT_DIR / "eksplorasi_rasio_adaptif.csv"
OUTPUT_CSV = CFG.OUTPUT_DIR / "sensitivitas_per_layer.csv"
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"

RASIO_ACUAN_BOBOT = "20%"
RASIO_LOKAL = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
BATAS_WAKTU_DETIK = 30 * 60
RASIO_ACUAN_PERBANDINGAN_ALOKASI = "30%"


def hitung_akurasi_validasi(model, dataloader, device):
    """Forward-pass murni, akurasi saja -- BUKAN evaluate_model() (yang juga
    mengukur FLOPs/waktu inferensi, tidak relevan dan jauh lebih lambat
    untuk 112 percobaan)."""
    model.eval()
    benar, total = 0, 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu()
            benar += (preds == labels).sum().item()
            total += labels.size(0)
    return benar / total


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


def main():
    device = torch.device("cpu")

    baseline_path = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
    if not baseline_path.exists():
        print(f"[ERROR] {baseline_path} tidak ditemukan.")
        return
    if not PER_RASIO_PATH.exists():
        print(f"[ERROR] {PER_RASIO_PATH} tidak ditemukan.")
        return

    model, _ = load_checkpoint(baseline_path, device)
    model.eval()

    with open(PER_RASIO_PATH, encoding="utf-8") as f:
        bobot_per_rasio = json.load(f)["bobot_per_rasio"]
    w = bobot_per_rasio[RASIO_ACUAN_BOBOT]
    w_l1, w_gm, w_ent = w["w_l1"], w["w_gm"], w["w_entropi"]
    print(f"[INFO] Bobot dipakai (rasio acuan {RASIO_ACUAN_BOBOT}): "
          f"w_L1={w_l1:.4f}, w_GM={w_gm:.4f}, w_Ent={w_ent:.4f}")

    prunable = _get_prunable_layers(model)
    layer_to_block = {i: b for i, (b, _) in enumerate(prunable)}

    dataloaders, _ = get_dataloaders(SPLIT_DIR)
    val_loader = dataloaders["val"]

    print("\n[INFO] Menghitung skor mentah L1, GM-Ekspansi, Entropi, dan I(c) (sekali, dipakai ulang)...")
    l1_scores = compute_l1_scores(model)
    gm_scores = hitung_skor_gm_ekspansi_semua_layer(model)
    entropy_scores = compute_entropy_scores(model, dataloaders["train"], device,
                                             samples_per_class=20, seed=CFG.SEED)
    importance = compute_importance_scores(l1_scores, gm_scores, entropy_scores,
                                            w1=w_l1, w2=w_gm, w3=w_ent)
    n_channel_per_layer = {i: len(importance[i]) for i in importance}

    print("\n[INFO] Menghitung akurasi baseline (TANPA pemangkasan) di validasi...")
    t0 = time.time()
    acc_baseline = hitung_akurasi_validasi(model, val_loader, device)
    waktu_satu_eval = time.time() - t0
    print(f"[INFO] Akurasi baseline (val): {acc_baseline*100:.2f}% "
          f"(satu evaluasi ~{waktu_satu_eval:.2f} detik)")

    estimasi_detik = waktu_satu_eval * len(importance) * len(RASIO_LOKAL)
    print(f"[INFO] Estimasi kasar waktu {len(importance)} layer x {len(RASIO_LOKAL)} rasio "
          f"= {len(importance)*len(RASIO_LOKAL)} evaluasi: ~{estimasi_detik/60:.1f} menit "
          f"(model terpangkas biasanya SAMA cepat atau lebih cepat dari baseline, jadi ini "
          f"perkiraan batas ATAS, bukan pasti)")

    # ================================================================
    # TAHAP A -- pengukuran sensitivitas (112 percobaan)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP A -- PENGUKURAN SENSITIVITAS (satu layer dipangkas, 16 layer lain utuh)")
    print(f"{'=' * 90}")

    hasil = {}  # layer_idx -> {ratio: accuracy}
    # ----- Lanjutkan (resume) dari CSV yang sudah ada, kalau ada -----
    # Baris/kolom yang sudah terisi di run sebelumnya (mis. berhenti karena
    # batas 30 menit) DIPAKAI ULANG apa adanya, TIDAK dihitung ulang --
    # supaya melanjutkan sisa percobaan tidak membuang hasil yang sudah ada.
    hasil_sebelumnya = {}  # block_idx -> {ratio: akurasi (0-1)}
    if OUTPUT_CSV.exists():
        block_to_layer = {b: i for i, b in layer_to_block.items()}
        with open(OUTPUT_CSV, encoding="utf-8") as f:
            for baris in csv.DictReader(f):
                block_idx_csv = int(baris["block_idx"])
                if block_idx_csv not in block_to_layer:
                    continue
                hasil_sebelumnya[block_idx_csv] = {}
                for ratio in RASIO_LOKAL:
                    kolom = f"akurasi_{int(ratio*100)}pct"
                    nilai = baris.get(kolom, "")
                    if nilai not in ("", None):
                        hasil_sebelumnya[block_idx_csv][ratio] = float(nilai) / 100.0
        n_sebelumnya = sum(len(v) for v in hasil_sebelumnya.values())
        if n_sebelumnya:
            print(f"\n[INFO] Melanjutkan dari {OUTPUT_CSV.name}: {n_sebelumnya} percobaan sudah ada, "
                  f"DIPAKAI ULANG (tidak dihitung ulang).")

    waktu_mulai = time.time()
    berhenti_karena_waktu = False
    n_selesai = 0
    n_dipakai_ulang = 0
    n_total = len(importance) * len(RASIO_LOKAL)

    for layer_idx in sorted(importance):
        hasil[layer_idx] = {}
        block_idx = layer_to_block[layer_idx]
        akurasi_lama_block = hasil_sebelumnya.get(block_idx, {})
        for ratio in RASIO_LOKAL:
            if ratio in akurasi_lama_block:
                hasil[layer_idx][ratio] = akurasi_lama_block[ratio]
                n_dipakai_ulang += 1
                continue

            elapsed = time.time() - waktu_mulai
            if elapsed > BATAS_WAKTU_DETIK:
                print(f"\n[PERINGATAN -- BERHENTI] Sudah {elapsed/60:.1f} menit berlalu, "
                      f"melebihi batas {BATAS_WAKTU_DETIK/60:.0f} menit. Berhenti sesuai instruksi "
                      f"({n_selesai} percobaan BARU selesai, {n_dipakai_ulang} dipakai ulang dari run "
                      f"sebelumnya) -- TIDAK melanjutkan sisanya, laporkan dulu sebelum lanjut. "
                      f"Hasil PARSIAL tetap disimpan di bawah.")
                berhenti_karena_waktu = True
                break

            skor_satu_layer = {layer_idx: importance[layer_idx]}
            mask = get_pruning_mask(skor_satu_layer, ratio)
            pruned_model = apply_pruning(model, mask)
            pruned_model.eval()
            acc = hitung_akurasi_validasi(pruned_model, val_loader, device)
            hasil[layer_idx][ratio] = acc
            n_selesai += 1
            print(f"[PROGRES] layer_idx={layer_idx} block_idx={block_idx} rasio={int(ratio*100)}% "
                  f"-> akurasi={acc*100:.2f}% ({n_selesai} baru selesai, {n_dipakai_ulang} dipakai ulang, "
                  f"{n_selesai + n_dipakai_ulang}/{n_total} total)")

        if berhenti_karena_waktu:
            break

    waktu_total = time.time() - waktu_mulai
    print(f"\n[INFO] {n_selesai} percobaan BARU selesai + {n_dipakai_ulang} dipakai ulang dari run "
          f"sebelumnya = {n_selesai + n_dipakai_ulang}/{n_total} total, dalam {waktu_total/60:.1f} menit "
          f"(hanya menghitung waktu percobaan BARU).")
    if berhenti_karena_waktu:
        print("[INFO] HASIL DI BAWAH INI PARSIAL -- layer yang belum sempat diuji tidak muncul di tabel.")
    else:
        print("[INFO] SELURUH 16 layer lengkap.")

    # ================================================================
    # TAHAP B -- tabel sensitivitas
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP B -- TABEL SENSITIVITAS (diurutkan: paling tahan -> paling sensitif)")
    print(f"{'=' * 90}")

    baris_sensitivitas = []
    for layer_idx in hasil:
        block_idx = layer_to_block[layer_idx]
        n_ch = n_channel_per_layer[layer_idx]
        akurasi = hasil[layer_idx]
        penurunan = {r: (acc_baseline - akurasi[r]) * 100 for r in akurasi}
        if len(penurunan) == len(RASIO_LOKAL):
            rata2_penurunan = float(np.mean(list(penurunan.values())))
        else:
            rata2_penurunan = float(np.mean(list(penurunan.values())))  # rata-rata dari rasio yang tersedia saja (kasus parsial)
        baris_sensitivitas.append({
            "layer_idx": layer_idx, "block_idx": block_idx, "n_channel": n_ch,
            "akurasi": akurasi, "penurunan": penurunan, "rata2_penurunan_pp": rata2_penurunan,
        })

    baris_sensitivitas.sort(key=lambda b: b["rata2_penurunan_pp"])

    headers = ["block_idx", "n_channel"]
    for r in RASIO_LOKAL:
        headers.append(f"akurasi_{int(r*100)}%")
    for r in RASIO_LOKAL:
        headers.append(f"turun_{int(r*100)}%_pp")
    headers.append("rata2_turun_pp")

    rows = []
    for b in baris_sensitivitas:
        row = [b["block_idx"], b["n_channel"]]
        for r in RASIO_LOKAL:
            row.append(b["akurasi"].get(r, float("nan")) * 100 if r in b["akurasi"] else float("nan"))
        for r in RASIO_LOKAL:
            row.append(b["penurunan"].get(r, float("nan")))
        row.append(b["rata2_penurunan_pp"])
        rows.append(row)
    cetak_markdown(headers, rows, presisi={i: 2 for i in range(2, len(headers))})

    # ================================================================
    # TAHAP C -- pemeriksaan hubungan
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP C -- PEMERIKSAAN HUBUNGAN (Spearman)")
    print(f"{'=' * 90}")

    layer_idx_urut = [b["layer_idx"] for b in baris_sensitivitas]
    block_idx_urut = [b["block_idx"] for b in baris_sensitivitas]
    n_channel_urut = [b["n_channel"] for b in baris_sensitivitas]
    sensitivitas_urut = [b["rata2_penurunan_pp"] for b in baris_sensitivitas]

    rho_n_channel, p_n_channel = spearmanr(sensitivitas_urut, n_channel_urut)
    rho_posisi, p_posisi = spearmanr(sensitivitas_urut, block_idx_urut)
    print(f"\nSensitivitas vs jumlah channel per layer : rho={rho_n_channel:.4f} (p={p_n_channel:.2e})")
    print(f"Sensitivitas vs posisi (block_idx)        : rho={rho_posisi:.4f} (p={p_posisi:.2e})")

    korelasi_alokasi_rows = []
    if ALOKASI_SKEMA_PATH.exists() and not berhenti_karena_waktu:
        print(f"\n--- Korelasi sensitivitas vs rasio_efektif_persen (target {RASIO_ACUAN_PERBANDINGAN_ALOKASI}) "
              f"per skema, outputs/eksplorasi_rasio_adaptif.csv (skrip 57) ---")
        with open(ALOKASI_SKEMA_PATH, encoding="utf-8") as f:
            baris_alokasi = list(csv.DictReader(f))
        skema_list = sorted(set(r["skema"] for r in baris_alokasi
                                 if r["tahap"] == "C" and r["target_rasio_global"] == RASIO_ACUAN_PERBANDINGAN_ALOKASI))
        headers2 = ["skema", "spearman_rho", "p_value"]
        rows2 = []
        for skema in skema_list:
            rasio_efektif_by_block = {
                int(r["block_idx"]): float(r["rasio_efektif_persen"])
                for r in baris_alokasi
                if r["tahap"] == "C" and r["skema"] == skema and r["target_rasio_global"] == RASIO_ACUAN_PERBANDINGAN_ALOKASI
            }
            rasio_efektif_urut = [rasio_efektif_by_block[b] for b in block_idx_urut if b in rasio_efektif_by_block]
            sensitivitas_cocok = [s for b, s in zip(block_idx_urut, sensitivitas_urut) if b in rasio_efektif_by_block]
            if len(rasio_efektif_urut) < 3:
                continue
            rho, pval = spearmanr(sensitivitas_cocok, rasio_efektif_urut)
            rows2.append([skema, rho, pval])
            korelasi_alokasi_rows.append({"skema": skema, "rho": rho, "pval": pval})
        cetak_markdown(headers2, rows2, presisi={1: 4, 2: 2})
    elif berhenti_karena_waktu:
        print("\n[DILEWATI] Perbandingan dengan outputs/eksplorasi_rasio_adaptif.csv dilewati "
              "karena Tahap A berhenti di tengah jalan (data sensitivitas belum lengkap).")
    else:
        print(f"\n[PERINGATAN] {ALOKASI_SKEMA_PATH} tidak ditemukan, perbandingan alokasi dilewati. "
              f"Jalankan scripts/57_eksplorasi_rasio_adaptif.py terlebih dahulu untuk itu.")

    # ----- Simpan CSV -----
    fieldnames = ["block_idx", "layer_idx", "n_channel"] + \
                 [f"akurasi_{int(r*100)}pct" for r in RASIO_LOKAL] + \
                 [f"turun_{int(r*100)}pct_pp" for r in RASIO_LOKAL] + \
                 ["rata2_turun_pp"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in baris_sensitivitas:
            row = {"block_idx": b["block_idx"], "layer_idx": b["layer_idx"], "n_channel": b["n_channel"]}
            for r in RASIO_LOKAL:
                row[f"akurasi_{int(r*100)}pct"] = round(b["akurasi"][r] * 100, 4) if r in b["akurasi"] else ""
            for r in RASIO_LOKAL:
                row[f"turun_{int(r*100)}pct_pp"] = round(b["penurunan"][r], 4) if r in b["penurunan"] else ""
            row["rata2_turun_pp"] = round(b["rata2_penurunan_pp"], 4)
            writer.writerow(row)

    print(f"\n{'=' * 90}")
    print(f"[INFO] Akurasi baseline (val, tanpa pemangkasan): {acc_baseline*100:.2f}%")
    print(f"[INFO] Korelasi sensitivitas vs n_channel: rho={rho_n_channel:.4f} (p={p_n_channel:.2e})")
    print(f"[INFO] Korelasi sensitivitas vs posisi (block_idx): rho={rho_posisi:.4f} (p={p_posisi:.2e})")
    for r in korelasi_alokasi_rows:
        print(f"[INFO] Korelasi sensitivitas vs alokasi skema '{r['skema']}' "
              f"(target {RASIO_ACUAN_PERBANDINGAN_ALOKASI}): rho={r['rho']:.4f} (p={r['pval']:.2e})")
    print(f"[SELESAI] Tabel disimpan: {OUTPUT_CSV} ({len(baris_sensitivitas)} baris)")
    print("[INGAT] Skrip ini TIDAK melakukan fine-tuning apa pun -- murni forward-pass "
          "di data validasi, tanpa mengubah bobot model.")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
