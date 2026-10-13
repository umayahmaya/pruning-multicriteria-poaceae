"""
57_eksplorasi_rasio_adaptif.py
Eksplorasi MURNI (skor + simulasi alokasi) untuk ide rasio pemangkasan ADAPTIF
per layer, sebagai pembanding rasio SERAGAM yang dipakai formula aktif saat
ini. TIDAK ADA training, TIDAK memanggil apply_pruning(), TIDAK mengubah
konfigurasi apa pun -- murni menghitung skor mentah dan mensimulasikan
alokasi pemangkasan di atas kertas.

Masalah yang dieksplorasi: normalize_min_max() di src/pruning.py (dipakai
compute_importance_scores(), TIDAK diubah oleh skrip ini) menormalisasi
PER LAYER, sehingga tiap layer selalu punya skor tertinggi 1 dan terendah 0.
Akibatnya skor I(c) antar layer tidak bisa dibandingkan secara langsung, dan
rasio pemangkasan SELALU seragam per layer (ditentukan dari luar via
argumen pruning_ratio di get_pruning_mask(), bukan dari data).

Empat tahap:
  A. Diagnosa skala skor MENTAH antar layer (L1, GM-Ekspansi, Entropi) --
     termasuk pembanding GM mentah (jumlah jarak) vs GM/(n-1) (rata-rata
     jarak), dan L1 mentah vs L1/9 (9 = jumlah bobot per filter depthwise
     3x3, KONSTAN di semua layer MobileNetV2 -- lihat catatan di TAHAP A).
  B. Lima skema normalisasi lintas-layer (3 wajib diminta + 2 tambahan
     dengan alasan matematis -- lihat SKEMA di bawah), masing-masing
     menghasilkan I(c) untuk PERINGKAT GLOBAL 7.104 channel dari 16 layer
     sekaligus, memakai bobot rasio 20% dari multicriteria_per_rasio.json.
  C. Simulasi alokasi: untuk target rasio global 20/30/40/50%, buang
     channel skor-global-terendah sampai target terpenuhi, tabulasikan
     berapa banyak per layer.
  D. Pemeriksaan keamanan alokasi (rasio efektif tertinggi/terendah per
     layer, layer yang tersisa <10% atau mendekati nol) -- TANPA batas
     minimum apa pun, murni melaporkan perilaku asli.

SKEMA (Tahap B):
  1. minmax_per_layer   -- min-max PER LAYER (status quo, dari
                            normalize_min_max() src/pruning.py, TIDAK diubah,
                            dipakai apa adanya sebagai pembanding).
  2. zscore_per_layer   -- (x - mean_layer) / std_layer, PER LAYER.
  3. scalefree_globalminmax -- skor dibuat bebas skala dulu (GM/(n-1), L1/9;
                            Entropi TIDAK diskalakan ulang -- sudah bebas
                            skala secara alami karena entropi Shannon
                            bersatuan bit, terbatas oleh log2(256 bin) = 8
                            bit, TIDAK bertambah dengan jumlah channel),
                            lalu dinormalisasi min-maks SEKALI secara GLOBAL
                            lintas seluruh 7.104 channel.
  4. scalefree_globalzscore -- skor bebas skala yang SAMA seperti skema 3,
                            tapi z-score GLOBAL, bukan min-maks GLOBAL.
                            Alasan ditambahkan: min-maks global sangat
                            sensitif terhadap satu channel outlier ekstrem
                            (nilai itu jadi patokan 0 atau 1 untuk SEMUA
                            channel lain) -- z-score global tidak punya
                            masalah itu karena berpatokan pada rata-rata
                            dan simpangan baku, bukan nilai ekstrem tunggal.
  5. scalefree_globalrobust -- skor bebas skala yang SAMA, tapi robust
                            scaling GLOBAL: (x - median) / IQR (IQR = Q75 -
                            Q25). Alasan ditambahkan: GM-Ekspansi dibentuk
                            dari PENJUMLAHAN jarak berpasangan, secara
                            matematis rawan berdistribusi menjulur (skewed)
                            dengan ekor panjang -- median/IQR tahan
                            terhadap itu, sedangkan mean/std (skema 4) dan
                            min/maks (skema 3) sama-sama masih bisa
                            terdistorsi oleh ekor tersebut walau z-score
                            global lebih tahan daripada min-maks global.

Bobot kombinasi w_L1/w_GM/w_Ent SAMA untuk kelima skema (bobot rasio 20%
dari multicriteria_per_rasio.json, TIDAK dihitung ulang) -- yang berbeda
HANYA cara ketiga skor dinormalisasi sebelum digabung. Untuk skema global
(3/4/5), I(c) hasil kombinasi TIDAK dijamin berada di [0,1] (z-score dan
robust scaling bisa negatif/besar) -- ini tidak masalah karena Tahap C
hanya memakai I(c) untuk PERINGKAT (ranking), bukan sebagai probabilitas.

Jalankan:
    venv/Scripts/python.exe scripts/57_eksplorasi_rasio_adaptif.py
"""

import sys
import os
import csv
import json
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from scipy.stats import spearmanr

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import load_checkpoint
from src.pruning import compute_l1_scores, compute_entropy_scores, normalize_min_max, _get_prunable_layers

# ----- Impor dinamis hitung_skor_gm_ekspansi_semua_layer dari skrip 43 -----
# (pola identik skrip 44/45/46/48/49/51/52/54/55, src/pruning.py TIDAK diubah)
_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
OUTPUT_CSV = CFG.OUTPUT_DIR / "eksplorasi_rasio_adaptif.csv"
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"

RASIO_ACUAN_BOBOT = "20%"
TARGET_RASIO_GLOBAL = [0.20, 0.30, 0.40, 0.50]
N_BOBOT_DEPTHWISE_PER_FILTER = 9  # kernel depthwise 3x3, groups=in_channels -> selalu 1*3*3=9, KONSTAN semua layer
AMBANG_RENDAH_PERSEN = 10.0  # "tersisa kurang dari 10% dari semula" (Tahap D)
AMBANG_MENDEKATI_NOL = 2  # "tersisa nol atau mendekati nol" didefinisikan sebagai <=2 channel tersisa


# ================================================================
# UTILITAS
# ================================================================

def cetak_markdown(headers, rows, presisi=None):
    """Cetak tabel markdown ke terminal. presisi: dict opsional {kolom_idx: n_desimal}."""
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


def statistik(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "n": len(arr),
        "min": float(arr.min()),
        "maks": float(arr.max()),
        "rata2": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
    }


def zscore_global(concat_tensor):
    mean = concat_tensor.mean()
    std = concat_tensor.std()
    if std < 1e-8:
        return torch.zeros_like(concat_tensor)
    return (concat_tensor - mean) / std


def minmax_global(concat_tensor):
    s_min = concat_tensor.min()
    s_max = concat_tensor.max()
    denom = s_max - s_min
    if denom < 1e-8:
        return torch.full_like(concat_tensor, 0.5)
    return (concat_tensor - s_min) / denom


def robust_global(concat_tensor):
    arr = concat_tensor.numpy()
    median = np.median(arr)
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = q75 - q25
    if iqr < 1e-8:
        return torch.zeros_like(concat_tensor)
    return torch.from_numpy((arr - median) / iqr).float()


def zscore_per_layer(scores_dict):
    out = {}
    for idx, scores in scores_dict.items():
        mean = scores.mean()
        std = scores.std()
        out[idx] = torch.zeros_like(scores) if std < 1e-8 else (scores - mean) / std
    return out


def flatten_urut(scores_dict):
    return torch.cat([scores_dict[i] for i in sorted(scores_dict)])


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

    print("\n[INFO] Menghitung skor mentah L1, GM-Ekspansi, Entropi (16 layer)...")
    dataloaders, _ = get_dataloaders(SPLIT_DIR)
    l1_raw = compute_l1_scores(model)
    gm_raw = hitung_skor_gm_ekspansi_semua_layer(model)
    entropy_raw = compute_entropy_scores(model, dataloaders["train"], device,
                                          samples_per_class=20, seed=CFG.SEED)

    n_channel_per_layer = {i: len(l1_raw[i]) for i in l1_raw}
    total_channel = sum(n_channel_per_layer.values())
    print(f"[INFO] Total channel intermediate: {total_channel} ({len(l1_raw)} lapisan)")

    l1_scalefree = {i: l1_raw[i] / N_BOBOT_DEPTHWISE_PER_FILTER for i in l1_raw}
    gm_scalefree = {i: gm_raw[i] / max(n_channel_per_layer[i] - 1, 1) for i in gm_raw}

    semua_baris_csv = []

    # ================================================================
    # TAHAP A -- diagnosa skala skor mentah antar layer
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP A -- DIAGNOSA SKALA SKOR MENTAH ANTAR LAYER")
    print(f"{'=' * 90}")

    tahap_a_sumber = [
        ("L1_mentah", l1_raw),
        ("L1_dibagi_9", l1_scalefree),
        ("GM_mentah", gm_raw),
        ("GM_dibagi_n-1", gm_scalefree),
        ("Entropi", entropy_raw),
    ]

    for nama_kriteria, sumber in tahap_a_sumber:
        print(f"\n--- {nama_kriteria} ---")
        headers = ["layer_idx", "block_idx", "n_channel", "min", "maks", "rata2", "median", "std"]
        rows = []
        for layer_idx in sorted(sumber):
            st = statistik(sumber[layer_idx].numpy())
            block_idx = layer_to_block[layer_idx]
            row = [layer_idx, block_idx, st["n"], st["min"], st["maks"], st["rata2"], st["median"], st["std"]]
            rows.append(row)
            semua_baris_csv.append({
                "tahap": "A", "tabel": nama_kriteria, "skema": "", "target_rasio_global": "",
                "layer_idx": layer_idx, "block_idx": block_idx, "n_channel": st["n"],
                "min": round(st["min"], 6), "maks": round(st["maks"], 6), "rata2": round(st["rata2"], 6),
                "median": round(st["median"], 6), "std": round(st["std"], 6),
                "n_channel_awal": "", "n_dipangkas": "", "n_tersisa": "", "rasio_efektif_persen": "",
                "keterangan": "",
            })
        cetak_markdown(headers, rows, presisi={3: 4, 4: 4, 5: 4, 6: 4, 7: 4})

    # Korelasi n_channel vs skala (mean skor mentah) per kriteria -- FAKTA, bukan opini
    print(f"\n--- Korelasi jumlah channel per layer vs skala skor mentah (Spearman) ---")
    n_ch_list = [n_channel_per_layer[i] for i in sorted(n_channel_per_layer)]
    for nama_kriteria, sumber in [("L1_mentah", l1_raw), ("GM_mentah", gm_raw), ("Entropi", entropy_raw)]:
        mean_list = [float(sumber[i].mean()) for i in sorted(sumber)]
        rho, pval = spearmanr(n_ch_list, mean_list)
        print(f"  {nama_kriteria}: rho={rho:.4f} (p={pval:.2e})  -- korelasi rata-rata skor per layer vs n_channel layer itu")

    print(f"\n[CATATAN FAKTA] Pembagi L1 (9 = ukuran kernel depthwise 3x3) KONSTAN di seluruh "
          f"16 layer MobileNetV2 (dw_module.weight shape selalu (C,1,3,3), sum dim=[1,2,3] "
          f"selalu menjumlah 9 elemen) -- pembagian ini adalah SKALA KONSTAN untuk semua layer, "
          f"tidak mengubah bentuk relatif distribusi L1 antar layer sama sekali (L1_dibagi_9 "
          f"= L1_mentah / 9 persis, korelasi Spearman keduanya = 1.0000 by construction).")

    # ================================================================
    # TAHAP B -- lima skema normalisasi lintas-layer + peringkat global
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP B -- SKEMA NORMALISASI LINTAS-LAYER + PERINGKAT GLOBAL")
    print(f"{'=' * 90}")

    def gabung(norm_l1, norm_gm, norm_ent):
        common = sorted(set(norm_l1) & set(norm_gm) & set(norm_ent))
        return {i: w_l1 * norm_l1[i] + w_gm * norm_gm[i] + w_ent * norm_ent[i] for i in common}

    skema_ic = {}

    # Skema 1: minmax per layer (status quo, fungsi src/pruning.py APA ADANYA)
    n_l1 = normalize_min_max(l1_raw)
    n_gm = normalize_min_max(gm_raw)
    n_ent = normalize_min_max(entropy_raw)
    skema_ic["minmax_per_layer"] = gabung(n_l1, n_gm, n_ent)

    # Skema 2: z-score per layer
    z_l1 = zscore_per_layer(l1_raw)
    z_gm = zscore_per_layer(gm_raw)
    z_ent = zscore_per_layer(entropy_raw)
    skema_ic["zscore_per_layer"] = gabung(z_l1, z_gm, z_ent)

    # Skor bebas skala, dipakai skema 3/4/5
    flat_l1_sf = flatten_urut(l1_scalefree)
    flat_gm_sf = flatten_urut(gm_scalefree)
    flat_ent_sf = flatten_urut(entropy_raw)  # entropi sudah bebas skala secara alami

    def unflatten_seperti(flat, referensi_dict):
        out = {}
        pos = 0
        for i in sorted(referensi_dict):
            n = len(referensi_dict[i])
            out[i] = flat[pos:pos + n]
            pos += n
        return out

    # Skema 3: scalefree + global min-max
    gn_l1 = unflatten_seperti(minmax_global(flat_l1_sf), l1_scalefree)
    gn_gm = unflatten_seperti(minmax_global(flat_gm_sf), gm_scalefree)
    gn_ent = unflatten_seperti(minmax_global(flat_ent_sf), entropy_raw)
    skema_ic["scalefree_globalminmax"] = gabung(gn_l1, gn_gm, gn_ent)

    # Skema 4: scalefree + global z-score
    gz_l1 = unflatten_seperti(zscore_global(flat_l1_sf), l1_scalefree)
    gz_gm = unflatten_seperti(zscore_global(flat_gm_sf), gm_scalefree)
    gz_ent = unflatten_seperti(zscore_global(flat_ent_sf), entropy_raw)
    skema_ic["scalefree_globalzscore"] = gabung(gz_l1, gz_gm, gz_ent)

    # Skema 5: scalefree + global robust (median/IQR)
    gr_l1 = unflatten_seperti(robust_global(flat_l1_sf), l1_scalefree)
    gr_gm = unflatten_seperti(robust_global(flat_gm_sf), gm_scalefree)
    gr_ent = unflatten_seperti(robust_global(flat_ent_sf), entropy_raw)
    skema_ic["scalefree_globalrobust"] = gabung(gr_l1, gr_gm, gr_ent)

    print("\n--- Distribusi I(c) global per skema (seluruh 7.104 channel) ---")
    headers = ["skema", "n", "min", "maks", "rata2", "median", "std"]
    rows = []
    for nama_skema, ic in skema_ic.items():
        flat = flatten_urut(ic).numpy()
        st = statistik(flat)
        rows.append([nama_skema, st["n"], st["min"], st["maks"], st["rata2"], st["median"], st["std"]])
        semua_baris_csv.append({
            "tahap": "B", "tabel": "distribusi_Ic_global", "skema": nama_skema, "target_rasio_global": "",
            "layer_idx": "", "block_idx": "", "n_channel": st["n"],
            "min": round(st["min"], 6), "maks": round(st["maks"], 6), "rata2": round(st["rata2"], 6),
            "median": round(st["median"], 6), "std": round(st["std"], 6),
            "n_channel_awal": "", "n_dipangkas": "", "n_tersisa": "", "rasio_efektif_persen": "",
            "keterangan": "",
        })
    cetak_markdown(headers, rows, presisi={2: 4, 3: 4, 4: 4, 5: 4, 6: 4})

    print("\n--- Korelasi Spearman peringkat GLOBAL antar skema (seluruh 7.104 channel) ---")
    nama_skema_list = list(skema_ic.keys())
    flat_by_skema = {n: flatten_urut(skema_ic[n]).numpy() for n in nama_skema_list}
    headers = ["skema_A", "skema_B", "spearman_rho"]
    rows = []
    for i in range(len(nama_skema_list)):
        for j in range(i + 1, len(nama_skema_list)):
            a, b = nama_skema_list[i], nama_skema_list[j]
            rho, _ = spearmanr(flat_by_skema[a], flat_by_skema[b])
            rows.append([a, b, rho])
            semua_baris_csv.append({
                "tahap": "B", "tabel": "korelasi_antar_skema", "skema": f"{a}_vs_{b}", "target_rasio_global": "",
                "layer_idx": "", "block_idx": "", "n_channel": "", "min": "", "maks": "", "rata2": "",
                "median": "", "std": "", "n_channel_awal": "", "n_dipangkas": "", "n_tersisa": "",
                "rasio_efektif_persen": "", "keterangan": f"spearman_rho={rho:.4f}",
            })
    cetak_markdown(headers, rows, presisi={2: 4})

    # ================================================================
    # TAHAP C -- simulasi alokasi pemangkasan per layer, per skema, per target rasio
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP C -- SIMULASI ALOKASI PEMANGKASAN (GLOBAL RANKING -> PER LAYER)")
    print(f"{'=' * 90}")

    alokasi = {}  # (skema, rasio) -> {block_idx: {"awal":n, "dipangkas":n, "tersisa":n, "rasio_efektif":pct}}

    for nama_skema, ic in skema_ic.items():
        flat_ic = flatten_urut(ic)
        idx_layer_untuk_posisi = []
        for layer_idx in sorted(ic):
            idx_layer_untuk_posisi.extend([layer_idx] * len(ic[layer_idx]))
        idx_layer_untuk_posisi = np.array(idx_layer_untuk_posisi)

        urutan_naik = torch.argsort(flat_ic).numpy()  # posisi channel skor terendah -> tertinggi

        for target in TARGET_RASIO_GLOBAL:
            n_pangkas_total = round(target * total_channel)
            posisi_dipangkas = urutan_naik[:n_pangkas_total]
            layer_dipangkas = idx_layer_untuk_posisi[posisi_dipangkas]

            hasil_per_block = {}
            for layer_idx in sorted(ic):
                block_idx = layer_to_block[layer_idx]
                n_awal = n_channel_per_layer[layer_idx]
                n_dipangkas = int((layer_dipangkas == layer_idx).sum())
                n_tersisa = n_awal - n_dipangkas
                rasio_efektif = n_dipangkas / n_awal * 100
                hasil_per_block[block_idx] = {
                    "n_awal": n_awal, "n_dipangkas": n_dipangkas,
                    "n_tersisa": n_tersisa, "rasio_efektif": rasio_efektif,
                }
            alokasi[(nama_skema, target)] = hasil_per_block

            print(f"\n--- Skema: {nama_skema} | Target rasio global: {int(target*100)}% "
                  f"({n_pangkas_total}/{total_channel} channel) ---")
            headers = ["block_idx", "n_channel_awal", "n_dipangkas", "n_tersisa", "rasio_efektif_persen"]
            rows = []
            for block_idx in sorted(hasil_per_block):
                h = hasil_per_block[block_idx]
                rows.append([block_idx, h["n_awal"], h["n_dipangkas"], h["n_tersisa"], h["rasio_efektif"]])
                semua_baris_csv.append({
                    "tahap": "C", "tabel": "alokasi_per_layer", "skema": nama_skema,
                    "target_rasio_global": f"{int(target*100)}%",
                    "layer_idx": "", "block_idx": block_idx, "n_channel": "", "min": "", "maks": "",
                    "rata2": "", "median": "", "std": "",
                    "n_channel_awal": h["n_awal"], "n_dipangkas": h["n_dipangkas"],
                    "n_tersisa": h["n_tersisa"], "rasio_efektif_persen": round(h["rasio_efektif"], 4),
                    "keterangan": "",
                })
            cetak_markdown(headers, rows, presisi={4: 2})

    # ================================================================
    # TAHAP D -- pemeriksaan keamanan alokasi (TANPA batas minimum apa pun)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TAHAP D -- PEMERIKSAAN KEAMANAN ALOKASI (data mentah, TANPA pengaman apa pun)")
    print(f"{'=' * 90}")

    headers = ["skema", "target_rasio", "block_rasio_tertinggi", "rasio_tertinggi_%",
               "block_rasio_terendah", "rasio_terendah_%", "block_dibawah_10%_tersisa",
               "block_mendekati_nol_tersisa"]
    rows = []
    for (nama_skema, target), hasil_per_block in alokasi.items():
        items = list(hasil_per_block.items())
        block_maks = max(items, key=lambda kv: kv[1]["rasio_efektif"])
        block_min = min(items, key=lambda kv: kv[1]["rasio_efektif"])

        blok_dibawah_10persen_tersisa = [
            b for b, h in items
            if (h["n_tersisa"] / h["n_awal"] * 100) < AMBANG_RENDAH_PERSEN
        ]
        blok_mendekati_nol = [b for b, h in items if h["n_tersisa"] <= AMBANG_MENDEKATI_NOL]

        rows.append([
            nama_skema, f"{int(target*100)}%",
            block_maks[0], block_maks[1]["rasio_efektif"],
            block_min[0], block_min[1]["rasio_efektif"],
            ",".join(map(str, blok_dibawah_10persen_tersisa)) if blok_dibawah_10persen_tersisa else "(tidak ada)",
            ",".join(map(str, blok_mendekati_nol)) if blok_mendekati_nol else "(tidak ada)",
        ])
        semua_baris_csv.append({
            "tahap": "D", "tabel": "pemeriksaan_keamanan", "skema": nama_skema,
            "target_rasio_global": f"{int(target*100)}%",
            "layer_idx": "", "block_idx": "", "n_channel": "", "min": "", "maks": "", "rata2": "",
            "median": "", "std": "", "n_channel_awal": "", "n_dipangkas": "", "n_tersisa": "",
            "rasio_efektif_persen": "",
            "keterangan": (
                f"block_rasio_tertinggi={block_maks[0]} ({block_maks[1]['rasio_efektif']:.2f}%); "
                f"block_rasio_terendah={block_min[0]} ({block_min[1]['rasio_efektif']:.2f}%); "
                f"dibawah_10%_tersisa=[{','.join(map(str, blok_dibawah_10persen_tersisa)) or '-'}]; "
                f"mendekati_nol_tersisa(<={AMBANG_MENDEKATI_NOL})=[{','.join(map(str, blok_mendekati_nol)) or '-'}]"
            ),
        })
    cetak_markdown(headers, rows, presisi={3: 2, 5: 2})

    # ================================================================
    # Ringkasan FAKTA per skema (tanpa penilaian mana yang lebih baik)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("RINGKASAN FAKTA POLA ALOKASI PER SKEMA (tanpa penilaian)")
    print(f"{'=' * 90}")

    for nama_skema in skema_ic:
        target_acuan = 0.30
        hasil = alokasi[(nama_skema, target_acuan)]
        items = sorted(hasil.items(), key=lambda kv: -kv[1]["rasio_efektif"])
        tiga_tertinggi = items[:3]
        tiga_terendah = items[-3:]
        rasio_list = [h["rasio_efektif"] for _, h in items]
        rentang = max(rasio_list) - min(rasio_list)
        print(f"\n[{nama_skema}] Pada target rasio global 30%: rentang rasio efektif antar block "
              f"= {min(rasio_list):.2f}% sampai {max(rasio_list):.2f}% (selisih {rentang:.2f} poin persentase). "
              f"Tiga block dengan rasio efektif TERTINGGI: " +
              ", ".join(f"block {b} ({h['rasio_efektif']:.2f}%)" for b, h in tiga_tertinggi) +
              ". Tiga block dengan rasio efektif TERENDAH: " +
              ", ".join(f"block {b} ({h['rasio_efektif']:.2f}%)" for b, h in tiga_terendah) + ".")

    # ----- Simpan CSV (satu berkas, seluruh tabel, kolom "tahap"/"tabel" membedakan) -----
    fieldnames = ["tahap", "tabel", "skema", "target_rasio_global", "layer_idx", "block_idx",
                  "n_channel", "min", "maks", "rata2", "median", "std",
                  "n_channel_awal", "n_dipangkas", "n_tersisa", "rasio_efektif_persen", "keterangan"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(semua_baris_csv)

    print(f"\n{'=' * 90}")
    print(f"[SELESAI] Seluruh tabel (Tahap A-D) disimpan: {OUTPUT_CSV} ({len(semua_baris_csv):,} baris)")
    print("[INGAT] Skrip ini TIDAK melatih apa pun, TIDAK memanggil apply_pruning(), "
          "TIDAK mengubah konfigurasi apa pun -- murni skor dan simulasi alokasi di atas kertas.")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
