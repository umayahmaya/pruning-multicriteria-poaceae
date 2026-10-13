"""
59_validasi_dan_pengaman_rasio_adaptif.py
Lanjutan skrip 57 (eksplorasi skema normalisasi lintas-layer) dan skrip 58
(pengukuran sensitivitas per layer). TIDAK ADA training, TIDAK mengubah
bobot/konfigurasi/skrip mana pun -- murni analisis di atas data yang sudah
ada plus simulasi alokasi dengan pengaman di atas kertas.

BAGIAN 1 -- Konsistensi korelasi lintas target
    Korelasi Spearman antara sensitivitas layer (outputs/sensitivitas_per_layer.csv,
    kolom rata2_turun_pp) dan rasio_efektif_persen (outputs/eksplorasi_rasio_adaptif.csv,
    Tahap C) untuk SETIAP kombinasi 5 skema x 4 target rasio (20/30/40/50%).
    Sumber DIBACA APA ADANYA dari kedua CSV, tidak dihitung ulang.

BAGIAN 2 -- Rancangan dan simulasi pengaman
    Tiga bentuk pengaman disimulasikan pada skema scalefree_globalminmax
    (dipilih karena korelasinya dengan sensitivitas paling kuat di Bagian 1
    -- lihat cetakan terminal untuk verifikasi ini bertahan di keempat
    target, bukan cuma diasumsikan):

    A. Batas rasio maksimum SERAGAM (contoh dari user: 60% untuk semua layer).
    B. Batas rasio maksimum DITURUNKAN DARI SENSITIVITAS: untuk tiap layer,
       rasio lokal TERBESAR (dari 7 yang diuji skrip 58: 10-70%) yang
       penurunan akurasinya MASIH DI BAWAH ambang T. Diuji T=2, 5, 10 pp.
       Kalau TIDAK ADA rasio lokal yang penurunannya di bawah T (bahkan
       10% sudah melebihi), batas layer itu diset 0% -- dilaporkan
       eksplisit, bukan didiamkan.
    C. TAMBAHAN (alasan metodologis): batas berbasis SIMPANGAN BAKU SAMPLING,
       bukan ambang pp tetap. Dengan hanya 174 citra validasi, satu
       pengukuran akurasi py binomial standard error SE = sqrt(p(1-p)/n) x
       100 (p = akurasi baseline, n=174) -- sekitar 2,3 poin persentase
       pada akurasi ~90%. Ambang pp TETAP (Bagian B) tidak membedakan
       "penurunan asli" dari "derau pengukuran wajar sampel 174 citra".
       Skema C dipakai ulang logika sama seperti B, tapi ambang T = k x SE
       (k=2, kira-kira level kepercayaan 95%) alih-alih angka pp tetap.

    Untuk tiap bentuk pengaman x tiap target (20/30/40/50%): simulasi ulang
    PERINGKAT GLOBAL scalefree_globalminmax (skor dihitung ulang identik
    skrip 57, TIDAK memakai fungsi baru di src/pruning.py), channel dibuang
    dari skor terendah, TAPI berhenti memangkas layer begitu batasnya
    tercapai -- sisa kuota otomatis mengalir ke channel skor-lebih-tinggi
    berikutnya di layer LAIN yang belum kena batas (algoritma: lanjutkan
    menyusuri daftar terurut global, lewati channel dari layer yang sudah
    capai batasnya, sampai kuota total terpenuhi ATAU seluruh layer capai
    batasnya masing-masing).

OUTPUT: outputs/validasi_dan_pengaman_rasio_adaptif.csv (satu berkas, kolom
"bagian"/"tabel" membedakan bagian data) + tabel markdown ke terminal. Data
mentah saja -- TIDAK memilih pengaman mana yang terbaik, TIDAK diterapkan
ke konfigurasi aktif mana pun.

Jalankan (progres bisa dipantau live, jalankan dengan -u):
    venv/Scripts/python.exe -u scripts/59_validasi_dan_pengaman_rasio_adaptif.py > logs/59_validasi_dan_pengaman_rasio_adaptif.log 2>&1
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
from src.pruning import _get_prunable_layers

# ----- Impor dinamis hitung_skor_gm_ekspansi_semua_layer dari skrip 43 -----
_JALUR_SKRIP_43 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "43_ablation_gm_expansion.py")
_spec_43 = importlib.util.spec_from_file_location("_skrip_43_ablation_gm_expansion", _JALUR_SKRIP_43)
_mod_43 = importlib.util.module_from_spec(_spec_43)
_spec_43.loader.exec_module(_mod_43)
hitung_skor_gm_ekspansi_semua_layer = _mod_43.hitung_skor_gm_ekspansi_semua_layer

from src.pruning import compute_l1_scores, compute_entropy_scores, compute_importance_scores

PER_RASIO_PATH = CFG.OUTPUT_DIR / "multicriteria_per_rasio.json"
SENSITIVITAS_CSV = CFG.OUTPUT_DIR / "sensitivitas_per_layer.csv"
ALOKASI_CSV = CFG.OUTPUT_DIR / "eksplorasi_rasio_adaptif.csv"
OUTPUT_CSV = CFG.OUTPUT_DIR / "validasi_dan_pengaman_rasio_adaptif.csv"
SPLIT_DIR = CFG.DATASET_DIR.parent / "dataset_split"

RASIO_ACUAN_BOBOT = "20%"
TARGET_RASIO_GLOBAL = [0.20, 0.30, 0.40, 0.50]
RASIO_LOKAL_DIUJI = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
N_VAL = 174
SKEMA_UNTUK_PENGAMAN = "scalefree_globalminmax"
AMBANG_B_PP = [2.0, 5.0, 10.0]
K_SIMPANGAN_C = 2.0
CAP_SERAGAM_A = 0.60
N_BOBOT_DEPTHWISE_PER_FILTER = 9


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
    """block_idx -> {"rata2_turun_pp": float, "n_channel": int, per-rasio: {rasio: turun_pp}}"""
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
            out[block_idx] = {
                "n_channel": int(baris["n_channel"]),
                "rata2_turun_pp": float(baris["rata2_turun_pp"]),
                "per_rasio_turun_pp": per_rasio_turun,
            }
    return out


def muat_alokasi_skema57():
    """(skema, target_rasio_key, block_idx) -> rasio_efektif_persen, dari outputs/eksplorasi_rasio_adaptif.csv Tahap C."""
    out = {}
    with open(ALOKASI_CSV, encoding="utf-8") as f:
        for baris in csv.DictReader(f):
            if baris["tahap"] != "C":
                continue
            key = (baris["skema"], baris["target_rasio_global"], int(baris["block_idx"]))
            out[key] = float(baris["rasio_efektif_persen"])
    return out


def main():
    if not SENSITIVITAS_CSV.exists():
        print(f"[ERROR] {SENSITIVITAS_CSV} tidak ditemukan. Jalankan scripts/58_sensitivitas_per_layer.py dulu.")
        return
    if not ALOKASI_CSV.exists():
        print(f"[ERROR] {ALOKASI_CSV} tidak ditemukan. Jalankan scripts/57_eksplorasi_rasio_adaptif.py dulu.")
        return

    sensitivitas = muat_sensitivitas()
    alokasi57 = muat_alokasi_skema57()
    semua_baris_csv = []

    # ================================================================
    # BAGIAN 1 -- konsistensi korelasi lintas target (5 skema x 4 target)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("BAGIAN 1 -- KONSISTENSI KORELASI SPEARMAN (sensitivitas vs rasio_efektif), 5 skema x 4 target")
    print(f"{'=' * 90}")

    skema_list = sorted(set(k[0] for k in alokasi57))
    block_idx_list = sorted(sensitivitas)
    sensitivitas_urut = [sensitivitas[b]["rata2_turun_pp"] for b in block_idx_list]

    headers = ["skema"] + [f"rho_{t}" for t in TARGET_RASIO_GLOBAL] + [f"p_{t}" for t in TARGET_RASIO_GLOBAL] + ["rho_rata2"]
    rows = []
    for skema in skema_list:
        rho_list, p_list = [], []
        for target in TARGET_RASIO_GLOBAL:
            target_key = f"{int(target*100)}%"
            rasio_efektif_urut = [alokasi57.get((skema, target_key, b), float("nan")) for b in block_idx_list]
            rho, pval = spearmanr(sensitivitas_urut, rasio_efektif_urut)
            rho_list.append(rho)
            p_list.append(pval)
            semua_baris_csv.append({
                "bagian": "1", "tabel": "korelasi_lintas_target", "skema": skema,
                "target_rasio_global": target_key, "ambang_pp_atau_k": "", "block_idx": "",
                "n_channel_awal": "", "cap_persen": "", "n_dipangkas": "", "n_tersisa": "",
                "rasio_efektif_persen": "", "kena_batas": "", "spearman_rho": round(rho, 6),
                "p_value": f"{pval:.3e}", "rasio_global_target_persen": "", "rasio_global_tercapai_persen": "",
                "target_terpenuhi": "", "keterangan": "",
            })
        rho_rata2 = float(np.mean(rho_list))
        rows.append([skema] + rho_list + p_list + [rho_rata2])
    n_target = len(TARGET_RASIO_GLOBAL)
    presisi = {i: 4 for i in range(1, 1 + n_target)}
    presisi.update({i: 2 for i in range(1 + n_target, 1 + 2 * n_target)})
    presisi[1 + 2 * n_target] = 4
    cetak_markdown(headers, rows, presisi=presisi)

    # ================================================================
    # BAGIAN 2 -- persiapan: hitung ulang skor scalefree_globalminmax per channel
    # ================================================================
    print(f"\n{'=' * 90}")
    print(f"BAGIAN 2 -- RANCANGAN DAN SIMULASI PENGAMAN (skema acuan: {SKEMA_UNTUK_PENGAMAN})")
    print(f"{'=' * 90}")

    device = torch.device("cpu")
    baseline_path = CFG.CHECKPOINT_DIR / "baseline_9class.pth"
    model, _ = load_checkpoint(baseline_path, device)
    model.eval()

    with open(PER_RASIO_PATH, encoding="utf-8") as f:
        bobot_per_rasio = json.load(f)["bobot_per_rasio"]
    w = bobot_per_rasio[RASIO_ACUAN_BOBOT]
    w_l1, w_gm, w_ent = w["w_l1"], w["w_gm"], w["w_entropi"]

    prunable = _get_prunable_layers(model)
    layer_to_block = {i: b for i, (b, _) in enumerate(prunable)}
    block_to_layer = {b: i for i, b in layer_to_block.items()}

    dataloaders, _ = get_dataloaders(SPLIT_DIR)
    print("[INFO] Menghitung ulang skor mentah L1, GM-Ekspansi, Entropi (identik skrip 57)...")
    l1_raw = compute_l1_scores(model)
    gm_raw = hitung_skor_gm_ekspansi_semua_layer(model)
    entropy_raw = compute_entropy_scores(model, dataloaders["train"], device, samples_per_class=20, seed=CFG.SEED)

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

    gn_l1 = unflatten_seperti(minmax_global(flatten_urut(l1_scalefree)), l1_scalefree)
    gn_gm = unflatten_seperti(minmax_global(flatten_urut(gm_scalefree)), gm_scalefree)
    gn_ent = unflatten_seperti(minmax_global(flatten_urut(entropy_raw)), entropy_raw)
    ic_scalefree_globalminmax = {i: w_l1 * gn_l1[i] + w_gm * gn_gm[i] + w_ent * gn_ent[i] for i in gn_l1}

    flat_ic = flatten_urut(ic_scalefree_globalminmax)
    layer_per_posisi = []
    for layer_idx in sorted(ic_scalefree_globalminmax):
        layer_per_posisi.extend([layer_idx] * len(ic_scalefree_globalminmax[layer_idx]))
    layer_per_posisi = np.array(layer_per_posisi)
    urutan_naik = torch.argsort(flat_ic).numpy()  # posisi skor terendah -> tertinggi, GLOBAL

    print(f"[INFO] Total channel: {total_channel}. Verifikasi skor hasil hitung ulang di sini "
          f"cocok dengan outputs/eksplorasi_rasio_adaptif.csv (skrip 57, tanpa pengaman, target 30%):")
    n_pangkas_cek = round(0.30 * total_channel)
    layer_dipangkas_cek = layer_per_posisi[urutan_naik[:n_pangkas_cek]]
    from collections import Counter
    hitung_cek = Counter(layer_dipangkas_cek)
    for layer_idx in sorted(n_channel_per_layer):
        block_idx = layer_to_block[layer_idx]
        n_ini = hitung_cek.get(layer_idx, 0)
        rasio_ini = n_ini / n_channel_per_layer[layer_idx] * 100
        rasio_skrip57 = alokasi57.get((SKEMA_UNTUK_PENGAMAN, "30%", block_idx))
        tanda = "OK" if rasio_skrip57 is not None and abs(rasio_ini - rasio_skrip57) < 0.5 else "SELISIH"
        print(f"    block {block_idx}: ulang={rasio_ini:.2f}%  skrip57={rasio_skrip57}%  [{tanda}]")

    # ================================================================
    # Rancangan pengaman: hitung batas per layer untuk tiap bentuk
    # ================================================================
    def batas_dari_ambang(ambang_pp):
        """Untuk tiap block: rasio lokal TERBESAR (dari 7 diuji) yang penurunannya < ambang_pp.
        Kalau tidak ada yang memenuhi, batas = 0.0 (dilaporkan eksplisit)."""
        batas = {}
        for block_idx, info in sensitivitas.items():
            kandidat = [r for r, turun in info["per_rasio_turun_pp"].items() if turun < ambang_pp]
            batas[block_idx] = max(kandidat) if kandidat else 0.0
        return batas

    acc_baseline_val = None
    with open(SENSITIVITAS_CSV, encoding="utf-8") as f:
        baris0 = next(csv.DictReader(f))
        # akurasi_10pct pada block manapun + turun_10pct_pp -> baseline = akurasi_10pct + turun_10pct_pp (approx, sama utk semua baris)
        acc_baseline_val = float(baris0["akurasi_10pct"]) + float(baris0["turun_10pct_pp"])
    se_persen = np.sqrt((acc_baseline_val / 100) * (1 - acc_baseline_val / 100) / N_VAL) * 100
    ambang_c_pp = K_SIMPANGAN_C * se_persen
    print(f"\n[INFO] Akurasi baseline (val, dari data skrip 58): {acc_baseline_val:.2f}%")
    print(f"[INFO] Standard error binomial (n={N_VAL}): {se_persen:.3f} pp -> "
          f"ambang Skema C (k={K_SIMPANGAN_C}): {ambang_c_pp:.3f} pp")

    rancangan_pengaman = {
        "A_seragam_60pct": {b: CAP_SERAGAM_A for b in sensitivitas},
        "B_ambang_2pp": batas_dari_ambang(2.0),
        "B_ambang_5pp": batas_dari_ambang(5.0),
        "B_ambang_10pp": batas_dari_ambang(10.0),
        f"C_simpangan_k{K_SIMPANGAN_C:.0f}": batas_dari_ambang(ambang_c_pp),
    }

    print(f"\n--- Batas rasio maksimum per layer, tiap rancangan pengaman ---")
    headers = ["block_idx", "n_channel", "sensitivitas_rata2_pp"] + list(rancangan_pengaman.keys())
    rows = []
    for block_idx in sorted(sensitivitas):
        row = [block_idx, sensitivitas[block_idx]["n_channel"], sensitivitas[block_idx]["rata2_turun_pp"]]
        for nama_pengaman in rancangan_pengaman:
            batas = rancangan_pengaman[nama_pengaman][block_idx]
            row.append(batas if isinstance(batas, float) and batas > 1 else batas)
        rows.append(row)
        semua_baris_csv.append({
            "bagian": "2", "tabel": "rancangan_batas_per_layer", "skema": "", "target_rasio_global": "",
            "ambang_pp_atau_k": "", "block_idx": block_idx, "n_channel_awal": sensitivitas[block_idx]["n_channel"],
            "cap_persen": "", "n_dipangkas": "", "n_tersisa": "", "rasio_efektif_persen": "", "kena_batas": "",
            "spearman_rho": "", "p_value": "", "rasio_global_target_persen": "", "rasio_global_tercapai_persen": "",
            "target_terpenuhi": "",
            "keterangan": "; ".join(f"{k}={v}" for k, v in
                                     [(nama, rancangan_pengaman[nama][block_idx]) for nama in rancangan_pengaman]),
        })
    cetak_markdown(headers, rows, presisi={2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3})

    # ================================================================
    # Simulasi alokasi dengan pengaman (cap-and-redistribute)
    # ================================================================
    def simulasikan_dengan_batas(batas_per_layer_fraksi):
        """batas_per_layer_fraksi: {block_idx: batas SEBAGAI FRAKSI 0-1 (mis. 0.60 = 60%),
        skala SAMA seperti rancangan_pengaman/RASIO_LOKAL_DIUJI -- BUKAN dibagi 100 lagi di sini.
        Kembalikan {target: {"per_block": {...}, "rasio_tercapai": float, "target_terpenuhi": bool}}"""
        batas_per_layer = {block_to_layer[b]: batas_per_layer_fraksi[b] for b in batas_per_layer_fraksi}
        maks_pangkas_per_layer = {
            layer_idx: int(n_channel_per_layer[layer_idx] * batas_per_layer[layer_idx])
            for layer_idx in batas_per_layer
        }

        hasil_per_target = {}
        for target in TARGET_RASIO_GLOBAL:
            n_target = round(target * total_channel)
            dipangkas_per_layer = {layer_idx: 0 for layer_idx in n_channel_per_layer}
            total_dipangkas = 0
            for posisi in urutan_naik:
                if total_dipangkas >= n_target:
                    break
                layer_idx = int(layer_per_posisi[posisi])
                if dipangkas_per_layer[layer_idx] >= maks_pangkas_per_layer[layer_idx]:
                    continue  # kena batas, lewati -- kuota otomatis mengalir ke channel berikutnya
                dipangkas_per_layer[layer_idx] += 1
                total_dipangkas += 1

            per_block = {}
            for layer_idx in sorted(n_channel_per_layer):
                block_idx = layer_to_block[layer_idx]
                n_awal = n_channel_per_layer[layer_idx]
                n_dipangkas = dipangkas_per_layer[layer_idx]
                per_block[block_idx] = {
                    "n_awal": n_awal, "n_dipangkas": n_dipangkas, "n_tersisa": n_awal - n_dipangkas,
                    "rasio_efektif": n_dipangkas / n_awal * 100,
                    "kena_batas": n_dipangkas >= maks_pangkas_per_layer[layer_idx],
                }
            hasil_per_target[target] = {
                "per_block": per_block,
                "total_dipangkas": total_dipangkas,
                "rasio_tercapai_persen": total_dipangkas / total_channel * 100,
                "target_terpenuhi": total_dipangkas >= n_target,
            }
        return hasil_per_target

    for nama_pengaman, batas_persen in rancangan_pengaman.items():
        print(f"\n{'=' * 90}")
        print(f"PENGAMAN: {nama_pengaman}")
        print(f"{'=' * 90}")
        hasil = simulasikan_dengan_batas(batas_persen)

        for target in TARGET_RASIO_GLOBAL:
            h = hasil[target]
            target_key = f"{int(target*100)}%"
            print(f"\n--- {nama_pengaman} | target global {target_key} "
                  f"(target terpenuhi: {h['target_terpenuhi']}, tercapai: {h['rasio_tercapai_persen']:.2f}%) ---")
            headers = ["block_idx", "n_channel_awal", "cap_persen", "n_dipangkas", "n_tersisa",
                       "rasio_efektif_persen", "kena_batas"]
            rows = []
            block_urut = sorted(h["per_block"])
            rasio_efektif_urut = []
            sensitivitas_cocok = []
            for block_idx in block_urut:
                pb = h["per_block"][block_idx]
                cap_persen_tampil = batas_persen[block_idx] * 100
                rows.append([block_idx, pb["n_awal"], cap_persen_tampil, pb["n_dipangkas"],
                             pb["n_tersisa"], pb["rasio_efektif"], pb["kena_batas"]])
                rasio_efektif_urut.append(pb["rasio_efektif"])
                sensitivitas_cocok.append(sensitivitas[block_idx]["rata2_turun_pp"])
                semua_baris_csv.append({
                    "bagian": "2", "tabel": "alokasi_dengan_pengaman", "skema": SKEMA_UNTUK_PENGAMAN,
                    "target_rasio_global": target_key, "ambang_pp_atau_k": nama_pengaman, "block_idx": block_idx,
                    "n_channel_awal": pb["n_awal"], "cap_persen": round(cap_persen_tampil, 4),
                    "n_dipangkas": pb["n_dipangkas"], "n_tersisa": pb["n_tersisa"],
                    "rasio_efektif_persen": round(pb["rasio_efektif"], 4), "kena_batas": pb["kena_batas"],
                    "spearman_rho": "", "p_value": "",
                    "rasio_global_target_persen": int(target * 100),
                    "rasio_global_tercapai_persen": round(h["rasio_tercapai_persen"], 4),
                    "target_terpenuhi": h["target_terpenuhi"], "keterangan": "",
                })
            cetak_markdown(headers, rows, presisi={2: 2, 5: 2})

            rho, pval = spearmanr(sensitivitas_cocok, rasio_efektif_urut)
            layer_kena_batas = [b for b in block_urut if h["per_block"][b]["kena_batas"]]
            print(f"    Layer kena batas atas: {layer_kena_batas if layer_kena_batas else '(tidak ada)'}")
            print(f"    Korelasi Spearman (sensitivitas vs rasio_efektif setelah pengaman): "
                  f"rho={rho:.4f} (p={pval:.2e})")
            semua_baris_csv.append({
                "bagian": "2", "tabel": "korelasi_setelah_pengaman", "skema": SKEMA_UNTUK_PENGAMAN,
                "target_rasio_global": target_key, "ambang_pp_atau_k": nama_pengaman, "block_idx": "",
                "n_channel_awal": "", "cap_persen": "", "n_dipangkas": "", "n_tersisa": "",
                "rasio_efektif_persen": "", "kena_batas": "", "spearman_rho": round(rho, 6),
                "p_value": f"{pval:.3e}", "rasio_global_target_persen": int(target * 100),
                "rasio_global_tercapai_persen": round(h["rasio_tercapai_persen"], 4),
                "target_terpenuhi": h["target_terpenuhi"],
                "keterangan": f"layer_kena_batas=[{','.join(map(str, layer_kena_batas)) or '-'}]",
            })

    # ----- Simpan CSV -----
    fieldnames = ["bagian", "tabel", "skema", "target_rasio_global", "ambang_pp_atau_k", "block_idx",
                  "n_channel_awal", "cap_persen", "n_dipangkas", "n_tersisa", "rasio_efektif_persen",
                  "kena_batas", "spearman_rho", "p_value", "rasio_global_target_persen",
                  "rasio_global_tercapai_persen", "target_terpenuhi", "keterangan"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(semua_baris_csv)

    print(f"\n{'=' * 90}")
    print(f"[SELESAI] Seluruh tabel disimpan: {OUTPUT_CSV} ({len(semua_baris_csv):,} baris)")
    print("[INGAT] Skrip ini TIDAK melatih apa pun, TIDAK mengubah bobot/konfigurasi/skrip mana pun -- "
          "murni analisis data yang sudah ada + simulasi alokasi di atas kertas.")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
