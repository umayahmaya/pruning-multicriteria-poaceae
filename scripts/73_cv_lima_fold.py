"""
73_cv_lima_fold.py - Cross validation stratified 5-fold untuk tesis dan versi
jurnal (CLAUDE.md Bagian 8 butir 17). Hasil hold-out 5 seed (butir 16) dan
paper ICGHIT TIDAK diubah oleh skrip ini.

DATA
    1.161 citra di dataset_split/ (HANYA DIBACA) -> duplikat isi identik
    (SHA-256) dibuang satu per grup -> 1.135 citra unik. Pembagian:
    StratifiedKFold(5, shuffle, random_state=42). Per fold: 1 fold = uji
    (227 citra), sisanya dibagi stratified (train_test_split, random_state=42)
    menjadi validasi 174 citra (sama dengan hold-out, sekitar 15% total) dan
    latih (734). Disalin PENUH ke dataset_cv/fold{k}/{train,val,test}/<kelas>/.

METODE PER FOLD (seed 42, di-reset di awal SETIAP run, 30 epoch, CPU)
    1. baseline   : MobileNetV2 ImageNet, LR CFG.BASELINE_LR (1e-3), protokol skrip 02
    2. skor       : L1 (depthwise), GM-Ekspansi (fungsi skrip 43), Entropi
                    (compute_entropy_scores, kalibrasi 20 citra/kelas dari LATIH fold)
                    dari baseline FOLD ini, disimpan sekali per fold
    3. kontrol 0% : baseline fold di-fine-tune tanpa pruning, LR 1e-4 (protokol skrip 67)
    4-6. L1, GM, Entropi x rasio 10-70% (protokol skrip 48)
    7. bobot      : hitung_bobot_per_rasio (skrip 44) dari akurasi VALIDASI fold ini.
                    Pemilihan Val-selected juga dari validasi fold ini.
    8. per_rasio  : skor gabungan dengan bobot fold ini, rasio 10-70% (protokol skrip 46)
    Tanpa bobot seragam (keputusan penulis). Waktu inferensi TIDAK diukur di CV.

RESUME DAN PENGAMAN
    - Unit = satu run (fold, metode, rasio). Manifest outputs/cv/manifest_cv.json
      ditulis atomik (.tmp lalu ganti nama) setiap satu unit selesai.
    - Unit dianggap selesai HANYA jika manifest berstatus "selesai", checkpoint
      ada, dan SHA-256-nya cocok. Bila checkpoint ada tetapi berbeda, skrip BERHENTI.
    - Checkpoint ditulis ke .tmp lalu diganti nama setelah training selesai.
      Sisa .tmp (run terputus) dihapus dan run diulang dari awal. Checkpoint
      tanpa entri manifest ("yatim") dipindah ke checkpoints/cv/_yatim/ (tidak
      dihapus) dan run diulang dari awal.
    - --batas-jam: unit baru hanya dimulai bila perkiraan durasinya masih muat.
    - Snapshot SHA-256 dataset_split/ dan checkpoint hold-out dicocokkan di awal
      dan akhir setiap sesi. Semua penulisan dicek berada di folder CV.
    - Suhu, performa CPU, dan status baterai dicatat ke manifest (diagnostik).

PERINTAH (dari root proyek, output ke logs/)
    venv/Scripts/python.exe -u scripts/73_cv_lima_fold.py --snapshot-holdout   > logs/73_cv_snapshot.log 2>&1
    venv/Scripts/python.exe -u scripts/73_cv_lima_fold.py --siapkan-data       > logs/73_cv_siapkan_data.log 2>&1
    venv/Scripts/python.exe -u scripts/73_cv_lima_fold.py --verifikasi         > logs/73_cv_verifikasi.log 2>&1
    venv/Scripts/python.exe -u scripts/73_cv_lima_fold.py --batas-jam 10.5     > logs/73_cv_sesi_<tanggal>.log 2>&1
    Mode uji (tidak menyentuh checkpoints/cv dan outputs/cv):
    venv/Scripts/python.exe -u scripts/73_cv_lima_fold.py --uji DIR --epochs 2 --hanya 1:baseline:0
"""

import sys
import os
import json
import time
import random
import shutil
import hashlib
import argparse
import platform
import subprocess
import importlib.util
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, confusion_matrix

from src.config import CFG
from src.dataset import get_dataloaders
from src.model import create_mobilenetv2, train_model, load_checkpoint, count_parameters
from src.pruning import (
    compute_l1_scores, compute_entropy_scores, compute_importance_scores,
    normalize_min_max, get_pruning_mask, apply_pruning,
)


def _impor(nama_file, alias):
    spec = importlib.util.spec_from_file_location(alias, ROOT / "scripts" / nama_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod43 = _impor("43_ablation_gm_expansion.py", "_skrip_43")
_mod44 = _impor("44_multicriteria_per_rasio.py", "_skrip_44")
hitung_skor_gm_ekspansi_semua_layer = _mod43.hitung_skor_gm_ekspansi_semua_layer
hitung_bobot_per_rasio = _mod44.hitung_bobot_per_rasio  # fungsi murni, input akurasi validasi fold

# ----- Konstanta -----
SEED = 42
N_FOLD = 5
N_VAL = 174
RATIOS = [10, 20, 30, 40, 50, 60, 70]
KRITERIA = ["l1", "gm", "entropy"]
EPOCHS = CFG.BASELINE_EPOCHS  # 30
SRC_SPLIT = ROOT / "dataset_split"           # hanya dibaca
CV_DATA = ROOT / "dataset_cv"
CV_CKPT_ASLI = CFG.CHECKPOINT_DIR / "cv"
CV_OUT_ASLI = CFG.OUTPUT_DIR / "cv"
PEMBAGIAN_PATH = CV_OUT_ASLI / "pembagian_fold.json"
SNAPSHOT_PATH = CV_OUT_ASLI / "snapshot_holdout.json"

# Perkiraan menit per unit (durasi nyata skrip 69, disesuaikan data latih CV),
# dipakai --batas-jam bila belum ada durasi nyata unit sejenis di manifest.
EST_MENIT = {"baseline": 53.0, "kontrol": 50.0}
for _r, _t in zip(RATIOS, [48.3, 46.0, 42.8, 39.4, 36.5, 34.6, 31.7]):
    for _k in KRITERIA:
        EST_MENIT[(_k, _r)] = _t
for _r, _t in zip(RATIOS, [48.3, 52.2, 42.4, 39.0, 36.1, 33.8, 33.5]):
    EST_MENIT[("per_rasio", _r)] = _t


# ================================================================
# Utilitas
# ================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def tulis_json_atomik(obj, path, akar_izin):
    path = Path(path)
    pastikan_dalam(path, akar_izin)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def pastikan_dalam(path, akar_izin):
    """Pengaman: setiap penulisan wajib di dalam salah satu folder CV."""
    p = Path(path).resolve()
    if not any(str(p).startswith(str(Path(a).resolve()) + os.sep) or p == Path(a).resolve() for a in akar_izin):
        raise SystemExit(f"[BERHENTI] Penulisan di luar folder CV ditolak: {p}")


def set_seed(seed):
    # Identik set_seed() di skrip 45/46/48/67/68/69
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tahan_standby():
    if os.name != "nt":
        return
    import ctypes
    ok = ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    print(f"[DAYA] Penahan standby aktif selama proses berjalan: {'ya' if ok else 'GAGAL'}", flush=True)


def diagnostik_sistem():
    """Suhu zona termal, performa CPU, baterai. Diagnostik saja, tidak memengaruhi hasil."""
    if os.name != "nt":
        return {}
    ps = ("$t=(Get-Counter '\\Thermal Zone Information(*)\\Temperature').CounterSamples | "
          "ForEach-Object {[math]::Round($_.CookedValue-273.15,1)}; "
          "$p=(Get-Counter '\\Processor Information(_Total)\\% Processor Performance').CounterSamples.CookedValue; "
          "$b=Get-CimInstance Win32_Battery; "
          "@{suhu_zona_termal_c=@($t); performa_cpu_persen=[math]::Round($p); "
          "baterai_persen=$b.EstimatedChargeRemaining; status_baterai=$b.BatteryStatus} | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
        d = json.loads(out.stdout.strip())
        d["charger"] = {2: "tersambung", 1: "BATERAI"}.get(d.get("status_baterai"), str(d.get("status_baterai")))
        return d
    except Exception as e:  # diagnostik tidak boleh menggagalkan run
        return {"galat": str(e)[:200]}


# ================================================================
# Snapshot hold-out (bukti tidak tersentuh)
# ================================================================

def daftar_holdout():
    berkas = [p for p in sorted(SRC_SPLIT.rglob("*")) if p.is_file()]
    berkas += sorted(CFG.CHECKPOINT_DIR.glob("*.pth"))  # hanya tingkat teratas, checkpoints/cv tidak ikut
    return berkas


def buat_snapshot():
    if SNAPSHOT_PATH.exists():
        raise SystemExit(f"[BERHENTI] Snapshot sudah ada ({SNAPSHOT_PATH}), tidak ditimpa.")
    isi = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in daftar_holdout()}
    tulis_json_atomik({"dibuat": datetime.now().isoformat(timespec="seconds"), "jumlah_berkas": len(isi),
                       "berkas": isi}, SNAPSHOT_PATH, [CV_OUT_ASLI])
    print(f"[SNAPSHOT] {len(isi)} berkas hold-out dicatat -> {SNAPSHOT_PATH}")


def cek_holdout(tahap):
    if not SNAPSHOT_PATH.exists():
        raise SystemExit("[BERHENTI] Snapshot hold-out belum dibuat (--snapshot-holdout).")
    snap = json.load(open(SNAPSHOT_PATH, encoding="utf-8"))["berkas"]
    kini = {str(p.relative_to(ROOT)).replace("\\", "/"): p for p in daftar_holdout()}
    hilang = sorted(set(snap) - set(kini))
    baru = sorted(set(kini) - set(snap))
    berubah = sorted(k for k in snap if k in kini and sha256_file(kini[k]) != snap[k])
    ok = not hilang and not baru and not berubah
    print(f"[HOLD-OUT {tahap}] {len(snap)} berkas | hilang {len(hilang)} | baru {len(baru)} | berubah {len(berubah)} "
          f"-> {'UTUH' if ok else 'BERBEDA'}", flush=True)
    if not ok:
        raise SystemExit(f"[BERHENTI] Hold-out tidak cocok dengan snapshot: hilang={hilang[:5]} baru={baru[:5]} berubah={berubah[:5]}")
    return ok


# ================================================================
# Pembagian data dan dataset_cv
# ================================================================

def hitung_pembagian():
    """Deterministik. Duplikat isi identik dibuang satu per grup (yang dipertahankan:
    path relatif terkecil dalam urutan abjad)."""
    semua = []
    for sp in ("train", "val", "test"):
        for k in CFG.CLASS_NAMES:
            for p in sorted((SRC_SPLIT / sp / k).iterdir()):
                semua.append({"sumber": f"{sp}/{k}/{p.name}", "kelas": k, "nama": p.name, "sha256": sha256_file(p)})
    grup = defaultdict(list)
    for e in semua:
        grup[e["sha256"]].append(e)
    unik, dibuang = [], []
    for h, anggota in grup.items():
        anggota = sorted(anggota, key=lambda e: e["sumber"])
        unik.append(anggota[0])
        dibuang += [{"sumber": e["sumber"], "kembaran_dipertahankan": anggota[0]["sumber"]} for e in anggota[1:]]
    unik = sorted(unik, key=lambda e: (e["kelas"], e["nama"]))
    assert len({(e["kelas"], e["nama"]) for e in unik}) == len(unik), "nama file bertabrakan dalam satu kelas"
    label = [CFG.CLASS_NAMES.index(e["kelas"]) for e in unik]

    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=SEED)
    fold = {}
    for f, (idx_sisa, idx_uji) in enumerate(skf.split(np.zeros(len(unik)), label), 1):
        idx_sisa = sorted(idx_sisa.tolist())
        idx_latih, idx_val = train_test_split(idx_sisa, test_size=N_VAL, stratify=[label[i] for i in idx_sisa],
                                              random_state=SEED)
        fold[f"fold{f}"] = {bag: sorted([unik[i] for i in idx], key=lambda e: (e["kelas"], e["nama"]))
                            for bag, idx in (("train", idx_latih), ("val", idx_val), ("test", idx_uji))}
    return {"jumlah_sumber": len(semua), "jumlah_unik": len(unik), "dibuang": sorted(dibuang, key=lambda d: d["sumber"]),
            "per_kelas_unik": dict(Counter(e["kelas"] for e in unik)), "fold": fold,
            "aturan": ("StratifiedKFold(5, shuffle=True, random_state=42) atas 1.135 citra unik; validasi 174 citra "
                       "stratified dari sisa (train_test_split, random_state=42); duplikat: path relatif terkecil dipertahankan")}


def siapkan_data():
    pemb = hitung_pembagian()
    if PEMBAGIAN_PATH.exists():
        lama = json.load(open(PEMBAGIAN_PATH, encoding="utf-8"))
        if lama["fold"] != pemb["fold"]:
            raise SystemExit("[BERHENTI] Pembagian yang dihitung ulang BERBEDA dari pembagian_fold.json yang tersimpan.")
        print("[DATA] pembagian_fold.json sudah ada dan identik dengan hasil hitung ulang.")
    else:
        pemb["dibuat"] = datetime.now().isoformat(timespec="seconds")
        tulis_json_atomik(pemb, PEMBAGIAN_PATH, [CV_OUT_ASLI])
        print(f"[DATA] pembagian disimpan -> {PEMBAGIAN_PATH}")
    if CV_DATA.exists():
        print("[DATA] dataset_cv sudah ada, dicocokkan dengan pembagian (tidak disalin ulang).")
        verifikasi_dataset_cv(pemb)
        return
    for f, bag_dict in pemb["fold"].items():
        for bag, daftar in bag_dict.items():
            for e in daftar:
                tujuan = CV_DATA / f / bag / e["kelas"] / e["nama"]
                pastikan_dalam(tujuan, [CV_DATA])
                tujuan.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(SRC_SPLIT / e["sumber"], tujuan)  # salinan penuh, bukan hardlink
    print(f"[DATA] dataset_cv disalin -> {CV_DATA}")
    verifikasi_dataset_cv(pemb)


def verifikasi_dataset_cv(pemb):
    """(a) jumlah per kelas/fold, tidak ada citra di >1 bagian; (b) tidak ada kembaran SHA-256 lintas bagian."""
    lolos = True
    for f, bag_dict in pemb["fold"].items():
        sha_bag = {}
        for bag in ("train", "val", "test"):
            d = CV_DATA / f / bag
            file_ada = sorted(p for p in d.rglob("*") if p.is_file())
            harap = sorted(CV_DATA / f / bag / e["kelas"] / e["nama"] for e in bag_dict[bag])
            if file_ada != harap:
                print(f"  [GAGAL] {f}/{bag}: isi folder tidak sama dengan pembagian")
                lolos = False
            for e in bag_dict[bag]:
                p = CV_DATA / f / bag / e["kelas"] / e["nama"]
                if not p.exists() or sha256_file(p) != e["sha256"]:
                    print(f"  [GAGAL] {p} hilang atau isinya berbeda dari sumber")
                    lolos = False
            sha_bag[bag] = {e["sha256"] for e in bag_dict[bag]}
            if os.name == "nt":
                # salinan penuh: jumlah link file harus 1 (bukan hardlink)
                contoh = CV_DATA / f / bag / bag_dict[bag][0]["kelas"] / bag_dict[bag][0]["nama"]
                if os.stat(contoh).st_nlink != 1:
                    print(f"  [GAGAL] {contoh} tampaknya hardlink (st_nlink={os.stat(contoh).st_nlink})")
                    lolos = False
        nama_bag = {bag: {(e["kelas"], e["nama"]) for e in bag_dict[bag]} for bag in bag_dict}
        irisan_nama = (nama_bag["train"] & nama_bag["val"]) | (nama_bag["train"] & nama_bag["test"]) | (nama_bag["val"] & nama_bag["test"])
        irisan_sha = (sha_bag["test"] & (sha_bag["train"] | sha_bag["val"])) | (sha_bag["val"] & sha_bag["train"])
        jml = {bag: len(bag_dict[bag]) for bag in bag_dict}
        per_kelas = {bag: dict(Counter(e["kelas"] for e in bag_dict[bag])) for bag in bag_dict}
        print(f"  {f}: latih {jml['train']}, val {jml['val']}, uji {jml['test']} | citra di >1 bagian: {len(irisan_nama)} "
              f"| kembaran SHA-256 uji-vs-(latih/val) atau val-vs-latih: {len(irisan_sha)}")
        for k in CFG.CLASS_NAMES:
            print(f"      {k:<22} latih {per_kelas['train'].get(k, 0):>3}  val {per_kelas['val'].get(k, 0):>3}  "
                  f"uji {per_kelas['test'].get(k, 0):>3}")
        if irisan_nama or irisan_sha:
            lolos = False
    print(f"[VERIFIKASI dataset_cv] {'LOLOS' if lolos else 'GAGAL'}")
    if not lolos:
        raise SystemExit("[BERHENTI] dataset_cv tidak lolos verifikasi.")


# ================================================================
# Manifest dan unit
# ================================================================

def kunci(f, m, r):
    return f"fold{f}/{m}/{r}"


def nama_ckpt(f, m, r):
    return f"baseline_fold{f}.pth" if m == "baseline" else f"{m}_{r}pct_fold{f}.pth"


def rencana(fold_list):
    out = []
    for f in fold_list:
        out.append((f, "baseline", 0))
        out.append((f, "kontrol", 0))
        for k in KRITERIA:
            out += [(f, k, r) for r in RATIOS]
        out += [(f, "per_rasio", r) for r in RATIOS]
    return out


def status_unit(man, ckpt_dir, f, m, r, akar):
    path = ckpt_dir / f"fold{f}" / nama_ckpt(f, m, r)
    tmp = path.with_name(path.name + ".tmp")
    e = man["unit"].get(kunci(f, m, r))
    if tmp.exists():
        print(f"[RESUME] Sisa run terputus dihapus: {tmp.name}", flush=True)
        pastikan_dalam(tmp, akar)
        tmp.unlink()
    if e and e.get("status") == "selesai":
        if not path.exists():
            raise SystemExit(f"[BERHENTI] Manifest menyebut {kunci(f, m, r)} selesai, tetapi checkpoint hilang: {path}")
        if sha256_file(path) != e["sha256"]:
            raise SystemExit(f"[BERHENTI] SHA-256 checkpoint {path.name} tidak cocok dengan manifest. Periksa manual.")
        return "selesai", path
    if path.exists():
        yatim = ckpt_dir / "_yatim" / f"{path.name}.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pastikan_dalam(yatim, akar)
        yatim.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, yatim)
        print(f"[RESUME] Checkpoint yatim (tanpa entri manifest) dipindah ke {yatim}. Run diulang dari awal.", flush=True)
    return "belum", path


def prediksi(model, loader):
    model.eval()
    p, l = [], []
    with torch.no_grad():
        for x, y in loader:
            p.extend(model(x).argmax(dim=1).tolist())
            l.extend(y.tolist())
    return np.array(p), np.array(l)


def evaluasi(model, loader):
    pred, lab = prediksi(model, loader)
    return {"accuracy": float((pred == lab).mean()), "benar": int((pred == lab).sum()), "total": int(len(lab)),
            "f1_weighted": float(f1_score(lab, pred, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(lab, pred, labels=list(range(CFG.NUM_CLASSES))).tolist()}


# ================================================================
# Artefak per fold: skor dan bobot
# ================================================================

def siapkan_skor(f, man, ckpt_dir, out_path, device, akar):
    """Skor L1/GM/Entropi dari baseline FOLD f. Kalibrasi entropi dari loader LATIH fold f."""
    path = ckpt_dir / f"fold{f}" / f"skor_fold{f}.pt"
    info = man["fold"].setdefault(f"fold{f}", {})
    if "skor" in info and path.exists():
        if sha256_file(path) != info["skor"]["sha256"]:
            raise SystemExit(f"[BERHENTI] SHA-256 skor fold {f} tidak cocok dengan manifest.")
        return torch.load(path, map_location="cpu", weights_only=False)
    if path.exists():
        yatim = ckpt_dir / "_yatim" / f"{path.name}.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pastikan_dalam(yatim, akar)
        yatim.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, yatim)
    fold_dir = CV_DATA / f"fold{f}"
    baseline, _ = load_checkpoint(ckpt_dir / f"fold{f}" / nama_ckpt(f, "baseline", 0), device)
    baseline.eval()
    loaders, _ = get_dataloaders(fold_dir)
    akar_kalibrasi = Path(loaders["train"].dataset.root).resolve()
    assert akar_kalibrasi == (fold_dir / "train").resolve(), f"kalibrasi entropi bukan dari latih fold {f}: {akar_kalibrasi}"
    skor = {"l1": compute_l1_scores(baseline),
            "gm": hitung_skor_gm_ekspansi_semua_layer(baseline),
            "entropy": compute_entropy_scores(baseline, loaders["train"], device, samples_per_class=20, seed=CFG.SEED)}
    pastikan_dalam(path, akar)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(skor, tmp)
    os.replace(tmp, path)
    info["skor"] = {"sha256": sha256_file(path), "kalibrasi_entropi_dari": str(akar_kalibrasi),
                    "dibuat": datetime.now().isoformat(timespec="seconds")}
    tulis_json_atomik(man, out_path, akar)
    print(f"[SKOR] fold {f}: skor L1/GM/Entropi dihitung dari baseline fold {f}, kalibrasi dari {akar_kalibrasi}", flush=True)
    return skor


def bobot_fold(f, man):
    """Bobot per rasio dari akurasi VALIDASI fold f (21 run kriteria tunggal). Tidak membaca JSON hold-out."""
    akurasi_val = {}
    for r in RATIOS:
        acc = {}
        for k, kk in (("l1", "l1"), ("gm", "gm"), ("entropy", "entropi")):
            e = man["unit"].get(kunci(f, k, r))
            if not e or e.get("status") != "selesai":
                return None
            acc[kk] = e["val"]["accuracy"]
        akurasi_val[f"{r}%"] = acc
    bobot = hitung_bobot_per_rasio(akurasi_val)
    # Val-selected: kriteria tunggal dengan validasi fold tertinggi (dibanding sebagai jumlah benar)
    pilih = {}
    for r in RATIOS:
        benar = {k: man["unit"][kunci(f, k, r)]["val"]["benar"] for k in KRITERIA}
        pilih[f"{r}%"] = [k for k in KRITERIA if benar[k] == max(benar.values())]
    info = man["fold"].setdefault(f"fold{f}", {})
    if "bobot_per_rasio" in info and info["bobot_per_rasio"] != bobot:
        raise SystemExit(f"[BERHENTI] Bobot fold {f} hasil hitung ulang berbeda dari manifest.")
    info["bobot_per_rasio"] = bobot
    info["val_selected_pemenang"] = pilih
    return bobot


# ================================================================
# Satu run
# ================================================================

def jalankan_unit(f, m, r, path, ctx):
    fold_dir = CV_DATA / f"fold{f}"
    diag = diagnostik_sistem()
    set_seed(SEED)
    loaders, sizes = get_dataloaders(fold_dir)
    assert Path(loaders["train"].dataset.root).resolve() == (fold_dir / "train").resolve()
    if m == "baseline":
        model = create_mobilenetv2(num_classes=CFG.NUM_CLASSES, pretrained=True)  # protokol skrip 02
        lr = CFG.BASELINE_LR
    elif m == "kontrol":
        model, _ = load_checkpoint(ctx["ckpt_dir"] / f"fold{f}" / nama_ckpt(f, "baseline", 0), ctx["device"])
        lr = CFG.FINETUNE_LR
    else:
        model = apply_pruning(ctx["baseline"][f], ctx["mask"][(f, m, r)])  # salinan, baseline fold tidak berubah
        lr = CFG.FINETUNE_LR
    pastikan_dalam(path, ctx["akar"])
    tmp = path.with_name(path.name + ".tmp")
    t0 = time.time()
    model, _ = train_model(model=model, dataloaders=loaders, dataset_sizes=sizes, num_epochs=ctx["epochs"], lr=lr,
                           device=ctx["device"], checkpoint_path=tmp, phase_name=f"CV fold{f} {m} {r}%")
    durasi = time.time() - t0
    os.replace(tmp, path)
    ev_val = evaluasi(model, loaders["val"])
    ev_test = evaluasi(model, loaders["test"])
    return {"status": "selesai", "fold": f, "metode": m, "rasio_persen": r, "seed": SEED, "epochs": ctx["epochs"],
            "lr": lr, "checkpoint": str(path.relative_to(ctx["akar"][1].parent if ctx["uji"] else ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path), "num_params": count_parameters(model),
            "val": {k: v for k, v in ev_val.items() if k != "confusion_matrix"},
            "test": ev_test, "durasi_training_detik": durasi,
            "selesai_pada": datetime.now().isoformat(timespec="seconds"),
            "diagnostik_awal_run": diag, "sha256_skrip": ctx["sha_skrip"],
            "catatan": "waktu inferensi tidak diukur di CV (aturan CLAUDE.md butir 16)"}


# ================================================================
# Main
# ================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot-holdout", action="store_true")
    p.add_argument("--siapkan-data", action="store_true")
    p.add_argument("--verifikasi", action="store_true")
    p.add_argument("--batas-jam", type=float, default=10.5)
    p.add_argument("--uji", default=None, help="folder uji: checkpoint dan manifest ditulis ke sini")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--hanya", default=None, help="mode uji: fold:metode:rasio, mis. 1:baseline:0")
    a = p.parse_args()

    if a.snapshot_holdout:
        buat_snapshot()
        return
    if a.siapkan_data:
        cek_holdout("SEBELUM")
        siapkan_data()
        cek_holdout("SESUDAH")
        return
    if a.verifikasi:
        cek_holdout("VERIFIKASI")
        verifikasi_dataset_cv(json.load(open(PEMBAGIAN_PATH, encoding="utf-8")))
        return
    if (a.epochs != EPOCHS or a.hanya) and not a.uji:
        raise SystemExit("--epochs selain 30 dan --hanya hanya boleh dipakai dengan --uji")

    uji = a.uji is not None
    ckpt_dir = Path(a.uji) / "checkpoints" if uji else CV_CKPT_ASLI
    out_dir = Path(a.uji) / "outputs" if uji else CV_OUT_ASLI
    man_path = out_dir / "manifest_cv.json"
    akar = [ckpt_dir, out_dir]
    for d in akar:
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print("=" * 78)
    print(f"CV 5-FOLD {'[MODE UJI -> ' + a.uji + ']' if uji else ''} | batas {a.batas_jam} jam | epoch {a.epochs}")
    print(f"  torch {torch.__version__}, {torch.get_num_threads()} thread, device {device}, {platform.processor()}")
    print("=" * 78, flush=True)
    cek_holdout("AWAL SESI")
    pemb = json.load(open(PEMBAGIAN_PATH, encoding="utf-8"))
    if hitung_pembagian()["fold"] != pemb["fold"]:
        raise SystemExit("[BERHENTI] Pembagian hasil hitung ulang berbeda dari pembagian_fold.json.")
    tahan_standby()

    man = json.load(open(man_path, encoding="utf-8")) if man_path.exists() else {
        "deskripsi": "Manifest CV 5-fold (CLAUDE.md butir 17). Unit selesai = status selesai + checkpoint ada + SHA-256 cocok.",
        "dibuat": datetime.now().isoformat(timespec="seconds"), "unit": {}, "fold": {}, "sesi": []}
    sesi = {"mulai": datetime.now().isoformat(timespec="seconds"), "batas_jam": a.batas_jam,
            "diagnostik_awal": diagnostik_sistem(), "unit_dikerjakan": []}
    man["sesi"].append(sesi)
    tulis_json_atomik(man, man_path, akar)

    ctx = {"ckpt_dir": ckpt_dir, "device": device, "epochs": a.epochs, "akar": akar, "uji": uji,
           "baseline": {}, "mask": {}, "sha_skrip": sha256_file(Path(__file__))}
    daftar = rencana(range(1, N_FOLD + 1))
    if a.hanya:
        f_, m_, r_ = a.hanya.split(":")
        daftar = [u for u in daftar if u == (int(f_), m_, int(r_))]

    t_mulai = time.time()
    berhenti_alasan = "semua unit dalam rencana selesai"
    for f, m, r in daftar:
        st, path = status_unit(man, ckpt_dir, f, m, r, akar)
        if st == "selesai":
            continue
        # prasyarat
        if m != "baseline" and man["unit"].get(kunci(f, "baseline", 0), {}).get("status") != "selesai":
            berhenti_alasan = f"prasyarat belum ada: baseline fold {f}"
            break
        if m in KRITERIA + ["per_rasio"]:
            skor = siapkan_skor(f, man, ckpt_dir, man_path, device, akar)
            if f not in ctx["baseline"]:
                b, _ = load_checkpoint(ckpt_dir / f"fold{f}" / nama_ckpt(f, "baseline", 0), device)
                ctx["baseline"][f] = b.eval()
            if m in KRITERIA:
                ctx["mask"][(f, m, r)] = get_pruning_mask(normalize_min_max(skor[m]), r / 100)
            else:
                bobot = bobot_fold(f, man)
                if bobot is None:
                    berhenti_alasan = f"prasyarat belum ada: 21 run kriteria tunggal fold {f}"
                    break
                tulis_json_atomik(man, man_path, akar)
                w = bobot[f"{r}%"]
                imp = compute_importance_scores(skor["l1"], skor["gm"], skor["entropy"],
                                                w1=w["w_l1"], w2=w["w_gm"], w3=w["w_entropi"])
                ctx["mask"][(f, m, r)] = get_pruning_mask(imp, r / 100)
        # batas waktu sesi
        sejenis = [e["durasi_training_detik"] / 60 for e in man["unit"].values()
                   if e.get("status") == "selesai" and e["metode"] == m and e["rasio_persen"] == r and e["epochs"] == a.epochs]
        est = (sum(sejenis) / len(sejenis) + 1.5) if sejenis else EST_MENIT[m if m in ("baseline", "kontrol") else (m, r)] * a.epochs / EPOCHS + 1.5
        jalan = (time.time() - t_mulai) / 60
        if jalan + est > a.batas_jam * 60:
            berhenti_alasan = f"batas {a.batas_jam} jam: unit berikutnya {kunci(f, m, r)} butuh ~{est:.0f} menit, sisa {a.batas_jam * 60 - jalan:.0f} menit"
            break
        print(f"\n>>> {kunci(f, m, r)} | perkiraan {est:.0f} menit | sesi berjalan {jalan:.1f} menit", flush=True)
        hasil = jalankan_unit(f, m, r, path, ctx)
        man["unit"][kunci(f, m, r)] = hasil
        sesi["unit_dikerjakan"].append(kunci(f, m, r))
        tulis_json_atomik(man, man_path, akar)
        print(f"[HASIL] {kunci(f, m, r)}: val {hasil['val']['accuracy'] * 100:.2f}% | test {hasil['test']['accuracy'] * 100:.2f}% "
              f"| {hasil['durasi_training_detik'] / 60:.1f} menit | charger {hasil['diagnostik_awal_run'].get('charger')}", flush=True)
        if m == "entropy" and r == RATIOS[-1] and bobot_fold(f, man) is not None:
            tulis_json_atomik(man, man_path, akar)
            print(f"[BOBOT] fold {f}: bobot per rasio dihitung dari validasi fold {f}", flush=True)

    sesi["selesai"] = datetime.now().isoformat(timespec="seconds")
    sesi["alasan_berhenti"] = berhenti_alasan
    sesi["diagnostik_akhir"] = diagnostik_sistem()
    tulis_json_atomik(man, man_path, akar)
    selesai = sum(1 for e in man["unit"].values() if e.get("status") == "selesai")
    print(f"\n[SESI SELESAI] {berhenti_alasan} | unit sesi ini: {len(sesi['unit_dikerjakan'])} | total selesai {selesai}/150")
    cek_holdout("AKHIR SESI")


if __name__ == "__main__":
    main()
