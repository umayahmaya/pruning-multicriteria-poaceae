"""
80_dokumen_bab4_bab5.py - Menyusun Bab IV Hasil dan Pembahasan serta Bab V Penutup
tesis (.docx, python-docx). Semua angka dibaca dari JSON hasil, tidak diketik
manual. Pernyataan kualitatif di teks (peringkat, terburuk, jumlah rasio di dalam
batas) diturunkan dari data dan dicek dengan assert.

Sumber:
    outputs/cv/agregat_cv.json                    (skrip 74, CV, rencana 17 Oktober)
    outputs/cv/uji_hipotesis_tabel11_cv.json      (skrip 75, uji utama CV)
    outputs/uji_hipotesis_tabel11_holdout.json    (skrip 76, uji utama hold-out)
    outputs/agregat_lima_seed.json                (skrip 70, hold-out 5 seed)
    outputs/dampak_duplikat_holdout.json          (skrip 72)
    outputs/multicriteria_per_rasio.json          (skrip 44, bobot hold-out)
    outputs/tabel_hasil_lengkap.json              (baseline hold-out)
    outputs/tesis/angka_bab4.json                 (skrip 79)
    outputs/figures_tesis/*.png                   (skrip 77 dan 79)
Keputusan pelaporan: CLAUDE.md poin 1-16 rencana CV (CV evaluasi utama, Tabel 11
proposal uji utama, rencana 17 Oktober pelengkap, ambang 2 pp).

Lingkungan: venv_dok/. Jalankan dari root proyek:
    venv_dok/Scripts/python.exe -u scripts/80_dokumen_bab4_bab5.py
Hasil: outputs/tesis/Bab_IV_Hasil_dan_Pembahasan.docx, outputs/tesis/Bab_V_Penutup.docx
"""

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tesis_docx_util import DokumenBab, angka as A  # noqa: E402

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = ROOT / "outputs" / "figures_tesis"
OUT4 = ROOT / "outputs" / "tesis" / "Bab_IV_Hasil_dan_Pembahasan.docx"
OUT5 = ROOT / "outputs" / "tesis" / "Bab_V_Penutup.docx"
R = [10, 20, 30, 40, 50, 60, 70]
F = [1, 2, 3, 4, 5]
EMPAT = ["l1", "gm", "entropy", "per_rasio"]
TUNGGAL = ["l1", "gm", "entropy"]
NAMA = {"l1": "L1", "gm": "GM-Ekspansi", "entropy": "Entropi", "per_rasio": "Bobot per rasio",
        "val_selected": "Val-selected", "seragam": "Bobot seragam", "kontrol": "Kontrol 0%"}


def j(p):
    return json.load(open(ROOT / p, encoding="utf-8"))


CV = j("outputs/cv/agregat_cv.json")
T11CV = j("outputs/cv/uji_hipotesis_tabel11_cv.json")
T11HO = j("outputs/uji_hipotesis_tabel11_holdout.json")
HO = j("outputs/agregat_lima_seed.json")
DUP = j("outputs/dampak_duplikat_holdout.json")
BOBOT_HO = j("outputs/multicriteria_per_rasio.json")["bobot_per_rasio"]
BASE_HO = j("outputs/tabel_hasil_lengkap.json")["results"]["baseline"]["accuracy"] * 100
N4 = j("outputs/tesis/angka_bab4.json")
# Pembanding bobot seragam pada CV (CLAUDE.md butir 19, rencana dikunci 2026-11-23, skrip 81-82), ditambahkan
# ke Bab IV 2026-12-04 atas keputusan penulis supaya tesis selaras dengan naskah jurnal. Tidak ikut uji H1/H2.
SER = j("outputs/cv_seragam/agregat_cv_seragam.json")
KURVA_CV = j("outputs/figures_paper/angka_icera.json")["ringkasan_kurva_cv"]
assert CV["status"] == "FINAL" and CV["unit_selesai"] == 150 and HO["status"] == "LENGKAP"
assert not SER["mode_uji"] and len(SER["per_rasio"]) == 7 and SER["sel_disalin_dari_per_rasio"] == []


def daftar(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " dan " + xs[-1]


def persen_daftar(rs):
    return daftar([f"{r}" for r in rs]) + " persen"


# ---------------- besaran turunan CV ----------------
cv_ms = {m: {r: CV["mean_std_lintas_fold"][m][f"{r}%"] for r in R} for m in EMPAT + ["val_selected"]}
cv_kon = CV["kontrol"]
cv_rank = {r: CV["peringkat_rata_rata"][f"{r}%"] for r in R}
pr_rank = {r: cv_rank[r]["per_rasio"] for r in R}
pr_ke1 = [r for r in R if pr_rank[r] == 1]
pr_ke2 = [r for r in R if pr_rank[r] == 2]
pr_ke3 = [r for r in R if pr_rank[r] == 3]
assert all(pr_rank[r] < 4 for r in R)
assert CV["H1"]["berlaku"] is True
terburuk_cv = {r: CV["H1"]["per_rasio"][f"{r}%"]["terburuk"] for r in R}
turun2 = {}
for m in EMPAT + ["val_selected"]:
    turun2[m] = next((r for r in R if cv_kon["mean"] - cv_ms[m][r]["mean"] >= 2.0), None)
terbaik_tunggal_cv = {r: T11CV["H1"]["per_rasio"][f"{r}%"]["terbaik"] for r in R}
terbaik_tunggal_ho = {r: T11HO["H1"]["per_rasio"][f"{r}%"]["terbaik"] for r in R}
kurva_cv = CV["kurva_rata_rata"]
pas = CV["selisih_berpasangan_per_rasio_dikurangi"]
gm_2pp = [r for r in R if pas["gm"][f"{r}%"]["abs_mean_mencapai_2pp"]]
assert gm_2pp == [70] and pas["gm"]["70%"]["n_positif"] == 5
gm_neg = [r for r in R if pas["gm"][f"{r}%"]["mean_pp"] < 0]
l1_2pp = [r for r in R if pas["l1"][f"{r}%"]["abs_mean_mencapai_2pp"]]
ent_2pp = [r for r in R if pas["entropy"][f"{r}%"]["abs_mean_mencapai_2pp"]]
vs_2pp = [r for r in R if pas["val_selected"][f"{r}%"]["abs_mean_mencapai_2pp"]]
bobot_cv = CV["bobot_per_fold"]
wgm60 = [bobot_cv[f"fold{f}"]["60%"]["w_gm"] for f in F]
rentang = max(((r, k, max(bobot_cv[f"fold{f}"][f"{r}%"][k] for f in F) - min(bobot_cv[f"fold{f}"][f"{r}%"][k] for f in F))
               for r in R for k in ("w_l1", "w_gm", "w_entropi")), key=lambda x: x[2])
ent70_terbesar = sum(1 for f in F if bobot_cv[f"fold{f}"]["70%"]["w_entropi"]
                     >= max(bobot_cv[f"fold{f}"]["70%"].values()) - 1e-12)
sel35 = T11CV["sel_per_rasio_terburuk"]
gap = N4["cv"]["gap_val_minus_test_per_metode_pp"]
gap_base = N4["cv"]["gap_val_minus_test_baseline_per_fold_pp"]
var_run = N4["holdout_variasi_run"]["terbesar"]
TO = N4["titik_operasi"]
assert TO["cv"]["rasio_terbesar_berurutan_dalam_2pp"] == TO["holdout"]["rasio_terbesar_berurutan_dalam_2pp"]
TITIK = TO["cv"]["rasio_terbesar_berurutan_dalam_2pp"]
EF = N4["efisiensi"]
KS = N4["cv"]["kesalahan"]
MK = N4["cv"]["metrik_klasifikasi"]

# ---------------- besaran turunan hold-out ----------------
ho_pm = HO["per_metode"]
ho_kon = HO["kontrol_rasio0"]
ho_kurva = HO["metrik_kurva"]
ho_terburuk5 = {r: HO["peringkat_per_rasio"][f"{r}%"]["terburuk"] for r in R}
assert all("per_rasio" not in ho_terburuk5[r] for r in R)
ser_banding = {r: ho_pm["per_rasio"][f"{r}%"]["mean"] - ho_pm["seragam"][f"{r}%"]["mean"] for r in R[1:]}
ser_lebih = [r for r in R[1:] if ser_banding[r] > 1e-9]
ser_seri = [r for r in R[1:] if abs(ser_banding[r]) <= 1e-9]
ser_kurang = [r for r in R[1:] if ser_banding[r] < -1e-9]

# =====================================================================
# BAB IV
# =====================================================================
d = DokumenBab(4)
d.judul("BAB IV", 1)
d.judul("HASIL DAN PEMBAHASAN", 1)
d.para("Bab ini menyajikan hasil eksperimen sesuai desain pada Bab III, lalu membahasnya. Cross validation lima "
       "fold menjadi evaluasi utama, dan hold-out dengan lima seed menjadi evaluasi pendukung. Seluruh akurasi yang "
       "dilaporkan adalah akurasi pada subset pengujian, kecuali bila disebut akurasi validasi. Simpangan baku "
       "dihitung dengan pembagi n dikurangi satu. Satu citra uji setara dengan 0,44 poin persen pada cross "
       "validation dan 0,57 poin persen pada hold-out. Sesuai Subbab 3.11.3, selisih di bawah 2 poin persen tidak "
       "diklaim sebagai keunggulan atau kekalahan. Penamaan skenario mengikuti Tabel 3.7, dengan skenario E disebut "
       "bobot per rasio.")

# ---------------- 4.1 ----------------
d.judul("4.1 Model Baseline dan Kontrol Rasio 0 Persen", 2)
pf = N4["cv"]["akurasi_test_per_fold"]
base_cv = pf["baseline"]["0"]
kon_cv = pf["kontrol"]["0"]
import statistics as st  # noqa: E402
f_min_kon = F[kon_cv.index(min(kon_cv))]
f_min_base = F[base_cv.index(min(base_cv))]
d.para(f"Pada hold-out, baseline yang dilatih 30 epoch mencapai akurasi uji {A(BASE_HO)} persen. Kontrol rasio 0 "
       f"persen, yaitu baseline yang di-fine-tune 30 epoch tambahan tanpa pemangkasan, mencapai {A(ho_kon['mean'])} "
       f"± {A(ho_kon['std_ddof1'])} persen pada lima seed. Pada cross validation, akurasi baseline dan kontrol per "
       f"fold disajikan pada {d.berikut('Tabel')}.")
d.tabel("Akurasi Uji Baseline dan Kontrol Rasio 0 Persen pada Cross Validation",
        ["Fold", "Baseline (30 epoch)", "Kontrol 0% (60 epoch)"],
        [[str(f), A(base_cv[i]), A(kon_cv[i])] for i, f in enumerate(F)] +
        [["Rata-rata", f"{A(st.mean(base_cv))} ± {A(st.stdev(base_cv))}", f"{A(st.mean(kon_cv))} ± {A(st.stdev(kon_cv))}"]],
        [3.7, 5.0, 5.0], tengah_kolom=(0, 1, 2))
assert abs(st.mean(kon_cv) - cv_kon["mean"]) < 1e-9
assert f_min_kon == f_min_base and gap_base[f_min_base - 1] == max(gap_base)
d.para(f"Akurasi kontrol berkisar dari {A(min(kon_cv))} sampai {A(max(kon_cv))} persen antar fold. Fold "
       f"{f_min_kon} memiliki akurasi terendah, baik pada kontrol maupun baseline. Pada fold {f_min_base}, akurasi "
       f"validasi baseline lebih tinggi {A(gap_base[f_min_base - 1])} poin persen dibanding akurasi ujinya, selisih "
       f"terbesar di antara kelima fold. Rentang ini menunjukkan bahwa pembagian data saja sudah menggeser akurasi "
       f"dengan protokol pelatihan yang sama sekitar {A(max(kon_cv) - min(kon_cv))} poin persen. Rata-rata kontrol, "
       f"{A(cv_kon['mean'])} persen, menjadi acuan penurunan akurasi pada subbab berikutnya.")

# ---------------- 4.2 ----------------
d.judul("4.2 Bobot per Rasio", 2)
d.judul("4.2.1 Bobot pada Hold-out", 3)
d.para(f"Bobot hold-out diturunkan dari akurasi validasi ablation study kriteria tunggal dengan seed 42. Jumlah citra "
       f"validasi yang benar dan bobot yang dihasilkan disajikan pada {d.berikut('Tabel')}.")
rows = []
dominan_ho = {}
for r in R:
    b = BOBOT_HO[f"{r}%"]
    benar = [round(b[k] * 174) for k in ("acc_l1_val", "acc_gm_val", "acc_entropi_val")]
    w = {"L1": b["w_l1"], "GM-Ekspansi": b["w_gm"], "Entropi": b["w_entropi"]}
    dominan_ho[r] = [k for k, v in w.items() if v >= max(w.values()) - 1e-9]
    rows.append([f"{r}%", str(benar[0]), str(benar[1]), str(benar[2]), A(b["w_l1"], 3), A(b["w_gm"], 3), A(b["w_entropi"], 3)])
d.tabel("Akurasi Validasi Kriteria Tunggal dan Bobot per Rasio pada Hold-out",
        ["Rasio", "Benar L1", "Benar GM", "Benar Entropi", "w_L1", "w_GM", "w_Ent"], rows,
        [1.7, 2.0, 2.0, 2.3, 1.9, 1.9, 1.9], tengah_kolom=tuple(range(7)),
        catatan="Kolom Benar adalah jumlah citra validasi yang diklasifikasi benar dari 174 citra.")
assert dominan_ho[10] == ["L1", "GM-Ekspansi", "Entropi"]
d.para(f"Pada rasio 10 persen, ketiga kriteria benar pada jumlah citra validasi yang sama, sehingga bobotnya sama, "
       f"yaitu sepertiga. Pada rasio 20 persen, entropi hanya unggul satu citra validasi, tetapi bobotnya naik "
       f"menjadi {A(BOBOT_HO['20%']['w_entropi'], 3)}. Kriteria dengan bobot terbesar berganti antar rasio. L1 "
       f"dominan pada {persen_daftar([r for r in R if dominan_ho[r] == ['L1']])}, L1 dan GM-Ekspansi sama besar "
       f"pada {persen_daftar([r for r in R if dominan_ho[r] == ['L1', 'GM-Ekspansi']])}, GM-Ekspansi dominan pada "
       f"{persen_daftar([r for r in R if dominan_ho[r] == ['GM-Ekspansi']])}, dan entropi dominan pada "
       f"{persen_daftar([r for r in R if dominan_ho[r] == ['Entropi']])}.")

d.judul("4.2.2 Bobot pada Cross Validation", 3)
d.para(f"Pada cross validation, bobot diturunkan ulang di setiap fold dari validasi fold tersebut. Hasilnya disajikan "
       f"pada {d.berikut('Tabel')}.")
d.tabel("Bobot per Rasio pada Setiap Fold (w_L1 / w_GM / w_Ent)",
        ["Rasio"] + [f"Fold {f}" for f in F],
        [[f"{r}%"] + [f"{A(bobot_cv[f'fold{f}'][f'{r}%']['w_l1'])} / {A(bobot_cv[f'fold{f}'][f'{r}%']['w_gm'])} / "
                      f"{A(bobot_cv[f'fold{f}'][f'{r}%']['w_entropi'])}" for f in F] for r in R],
        [1.6, 2.42, 2.42, 2.42, 2.42, 2.42], tengah_kolom=tuple(range(6)))
d.para(f"Bobot pada rasio yang sama berbeda cukup jauh antar fold. Contohnya, w_GM pada rasio 60 persen berkisar "
       f"dari {A(min(wgm60), 3)} sampai {A(max(wgm60), 3)}. Rentang terbesar terjadi pada "
       f"{ {'w_l1': 'w_L1', 'w_gm': 'w_GM', 'w_entropi': 'w_Ent'}[rentang[1]] } rasio {rentang[0]} persen, yaitu "
       f"{A(rentang[2], 3)}. Pada rasio 70 persen, entropi memperoleh bobot terbesar atau sama besar dengan yang "
       f"terbesar pada {ent70_terbesar} dari 5 fold. Variasi ini dibahas pada Subbab 4.9.3.")

# ---------------- 4.3 ----------------
d.judul("4.3 Hasil Cross Validation", 2)
d.judul("4.3.1 Akurasi Uji", 3)
d.para(f"Rata-rata dan simpangan baku akurasi uji lintas lima fold disajikan pada {d.berikut('Tabel')}. "
       f"Sebarannya digambarkan pada {d.berikut('Gambar')}, dengan titik kecil untuk setiap fold dan garis galat "
       f"untuk simpangan baku.")
d.tabel("Akurasi Uji Cross Validation Lima Fold (Rata-rata ± Simpangan Baku, Persen)",
        ["Rasio", "L1", "GM-Ekspansi", "Entropi", "Bobot per rasio", "Val-selected"],
        [["0% (kontrol)", f"{A(cv_kon['mean'])} ± {A(cv_kon['std_ddof1'])}", "", "", "", ""]] +
        [[f"{r}%"] + [f"{A(cv_ms[m][r]['mean'])} ± {A(cv_ms[m][r]['std_ddof1'])}" for m in EMPAT + ["val_selected"]]
         for r in R],
        [1.7, 2.4, 2.4, 2.4, 2.4, 2.4], tengah_kolom=tuple(range(6)))
d.gambar(FIG / "gambar_cv_akurasi_vs_rasio.png", "Akurasi Uji terhadap Rasio Pemangkasan pada Cross Validation", 12.5)
d.para(f"Di antara empat skenario yang diuji, bobot per rasio menempati peringkat pertama pada rata-rata fold di "
       f"rasio {persen_daftar(pr_ke1)}, peringkat kedua di {persen_daftar(pr_ke2)}, dan peringkat ketiga di "
       f"{persen_daftar(pr_ke3)}. Skenario ini tidak pernah menjadi yang terburuk. Peringkat terburuk ditempati "
       f"entropi pada {persen_daftar([r for r in R if 'entropy' in terburuk_cv[r] and len(terburuk_cv[r]) == 1])}, "
       f"L1 dan entropi secara seri pada {persen_daftar([r for r in R if len(terburuk_cv[r]) > 1])}, dan "
       f"GM-Ekspansi pada {persen_daftar([r for r in R if terburuk_cv[r] == ['gm']])}.")
assert all(abs(cv_ms[m][r]["mean"] - cv_kon["mean"]) < 2.0 for m in EMPAT for r in (10, 20, 30))
d.para(f"Sampai rasio 30 persen, akurasi rata-rata keempat skenario berada dalam 2 poin persen dari kontrol. Penurunan terhadap "
       f"kontrol mencapai 2 poin persen mulai rasio {turun2['entropy']} persen untuk entropi, dan mulai rasio "
       f"{turun2['per_rasio']} persen untuk bobot per rasio, L1, dan GM-Ekspansi. Pada rasio 70 persen, bobot per "
       f"rasio mencapai {A(cv_ms['per_rasio'][70]['mean'])} persen, sedangkan L1 dan GM-Ekspansi turun ke "
       f"{A(cv_ms['l1'][70]['mean'])} dan {A(cv_ms['gm'][70]['mean'])} persen.")
assert turun2["per_rasio"] == turun2["l1"] == turun2["gm"] == 50 and turun2["entropy"] == 40

d.judul("4.3.2 Akurasi per Fold", 3)
d.para(f"Akurasi uji setiap fold disajikan pada {d.berikut('Tabel')}. Pada tingkat fold, peringkat keempat "
       f"skenario lebih bervariasi daripada pada rata-rata. Bobot per rasio menjadi yang terburuk pada "
       f"{sel35['jumlah']} dari {sel35['dari']} sel fold dan rasio, yaitu "
       f"{daftar([f'fold {x['fold']} rasio {x['rasio']} persen' for x in sel35['daftar']])}.")
rows = []
for r in R:
    for m in EMPAT:
        rows.append([f"{r}%", NAMA[m]] + [A(v) for v in pf[m][str(r)]])
d.tabel("Akurasi Uji per Fold (Persen)", ["Rasio", "Skenario"] + [f"Fold {f}" for f in F], rows,
        [1.3, 2.9, 1.9, 1.9, 1.9, 1.9, 1.9], tengah_kolom=(0, 2, 3, 4, 5, 6))

d.judul("4.3.3 Precision, Recall, dan F1-Score", 3)
selisih_f1 = max(abs(MK[f"{m}/{r}"]["f1"]["mean"] - MK[f"{m}/{r}"]["accuracy"]["mean"]) for m in EMPAT for r in R)
selisih_pr = max(max(abs(MK[f"{m}/{r}"]["precision"]["mean"] - MK[f"{m}/{r}"]["accuracy"]["mean"]),
                     abs(MK[f"{m}/{r}"]["recall"]["mean"] - MK[f"{m}/{r}"]["accuracy"]["mean"])) for m in EMPAT for r in R)
d.para(f"Precision, recall, dan F1-score tertimbang dihitung dari confusion matrix setiap fold. Karena jumlah citra "
       f"uji per kelas hampir sama, ketiga metrik ini sangat dekat dengan akurasi. Selisih terbesar antara F1-score "
       f"rata-rata dan akurasi rata-rata adalah {A(selisih_f1)} poin persen, dan untuk precision atau recall "
       f"{A(selisih_pr)} poin persen. F1-score disajikan pada {d.berikut('Tabel')}. Pola peringkatnya sama dengan "
       f"akurasi.")
d.tabel("F1-Score Tertimbang Cross Validation (Rata-rata ± Simpangan Baku, Persen)",
        ["Rasio", "L1", "GM-Ekspansi", "Entropi", "Bobot per rasio"],
        [["0% (kontrol)", f"{A(MK['kontrol/0']['f1']['mean'])} ± {A(MK['kontrol/0']['f1']['std'])}", "", "", ""]] +
        [[f"{r}%"] + [f"{A(MK[f'{m}/{r}']['f1']['mean'])} ± {A(MK[f'{m}/{r}']['f1']['std'])}" for m in EMPAT] for r in R],
        [1.7, 3.0, 3.0, 3.0, 3.0], tengah_kolom=tuple(range(5)))

d.judul("4.3.4 Pembanding Bobot Seragam pada Cross Validation", 3)
sp = {r: SER["per_rasio"][f"{r}%"] for r in R}
ser_setara_utama = [r for r in R if sp[r]["klasifikasi_utama"] == "setara"]
ser_unggul_pas = [r for r in R if sp[r]["klasifikasi_pelengkap"] == "Per-rasio unggul"]
ser_kalah_pas = [r for r in R if sp[r]["klasifikasi_pelengkap"] != "Per-rasio unggul"
                 and sp[r]["klasifikasi_pelengkap"] != "setara"]
assert not any(sp[r]["abs_selisih_mencapai_2pp"] for r in R)
assert not any(sp[r]["seragam_terburuk_vs_L1_GM_Ent"] for r in R)
assert ser_kalah_pas == []
d.para(f"Skenario F (bobot seragam sepertiga) juga dijalankan pada cross validation dengan pembagian fold, baseline, "
       f"skor kriteria, dan protokol pelatihan yang sama dengan skenario E. Rencana analisisnya dikunci sebelum "
       f"pelatihan dimulai, dan skenario ini tidak ikut pengujian H1 dan H2. Hasilnya disajikan pada "
       f"{d.berikut('Tabel')}. Selisih bobot per rasio terhadap bobot seragam berada di dalam batas simpangan baku "
       f"gabungan pada {len(ser_setara_utama)} dari 7 rasio, dan tidak ada selisih yang mencapai 2 poin persen. "
       f"Terhadap simpangan baku selisih berpasangan, bobot per rasio lebih tinggi hanya pada "
       f"{persen_daftar(ser_unggul_pas)} dan setara pada rasio lainnya. Bobot seragam tidak pernah menjadi yang "
       f"terburuk dibanding L1, GM-Ekspansi, dan entropi pada rata-rata kelima fold.")
d.tabel("Bobot per Rasio dan Bobot Seragam pada Cross Validation (Persen dan Poin Persen)",
        ["Rasio", "Bobot per rasio", "Bobot seragam", "Selisih", "Batas gabungan", "Batas berpasangan",
         "Fold +/0/-"],
        [[f"{r}%", f"{A(sp[r]['mean_per_rasio'])} ± {A(sp[r]['std_per_rasio'])}",
          f"{A(sp[r]['mean_seragam'])} ± {A(sp[r]['std_seragam'])}", A(sp[r]["selisih_pp"], tanda=True),
          A(sp[r]["batas_utama_pp"]), A(sp[r]["batas_pelengkap_pp"]),
          f"{sp[r]['fold_positif']}/{sp[r]['fold_nol']}/{sp[r]['fold_negatif']}"] for r in R],
        [1.3, 2.6, 2.6, 1.6, 1.9, 2.0, 1.7], tengah_kolom=tuple(range(7)))
ks, kp = KURVA_CV["seragam"], KURVA_CV["per_rasio"]
assert ks["slope"] > kp["slope"] and ks["slope"] > KURVA_CV["entropy"]["slope"]
assert abs(ks["mean_10_70"] - kp["mean_10_70"]) < 2 and abs(ks["worst_drop_vs_kontrol"] - kp["worst_drop_vs_kontrol"]) < 2
d.para(f"Sebagai gambaran deskriptif di luar rencana analisis, kemiringan kurva bobot seragam adalah "
       f"{A(ks['slope'], 4)}, lebih landai dari bobot per rasio ({A(kp['slope'], 4)}) dan dari entropi. Rata-rata "
       f"10 sampai 70 persen bobot seragam {A(ks['mean_10_70'])} persen dan penurunan terburuknya "
       f"{A(ks['worst_drop_vs_kontrol'])} poin persen, dibanding {A(kp['mean_10_70'])} persen dan "
       f"{A(kp['worst_drop_vs_kontrol'])} poin persen untuk bobot per rasio. Perbedaan ini berada di bawah 2 poin "
       f"persen sehingga tidak diklaim sebagai keunggulan salah satu skema.")

# ---------------- 4.4 ----------------
d.judul("4.4 Pengujian Hipotesis", 2)
d.judul("4.4.1 Uji Utama pada Cross Validation", 3)
h1 = T11CV["H1"]
d.para(f"Hasil uji H1 menurut kriteria Tabel 3.10 disajikan pada {d.berikut('Tabel')}. Kriteria tunggal terbaik "
       f"adalah GM-Ekspansi pada rasio {persen_daftar([r for r in R if terbaik_tunggal_cv[r] == ['gm']])} dan "
       f"entropi pada rasio {persen_daftar([r for r in R if terbaik_tunggal_cv[r] == ['entropy']])}.")
assert all(len(terbaik_tunggal_cv[r]) == 1 for r in R)


def baris_h1(src):
    out = []
    for r in R:
        v = src["H1"]["per_rasio"][f"{r}%"]
        out.append([f"{r}%", " = ".join(NAMA[k] for k in v["terbaik"]), A(v["mean_per_rasio"]), A(v["mean_terbaik"]),
                    A(v["selisih_pp"], tanda=True), A(v["batas_gabungan_pp"]), "ya" if v["di_dalam_batas_gabungan"] else "tidak",
                    A(v["batas_berpasangan_pp"]), "ya" if v["di_dalam_batas_berpasangan"] else "tidak"])
    return out


H1_HEAD = ["Rasio", "Kriteria terbaik", "Bobot per rasio", "Terbaik", "Selisih", "Batas utama", "Di dalam",
           "Batas pelengkap", "Di dalam"]
H1_W = [1.2, 2.3, 1.5, 1.3, 1.4, 1.5, 1.2, 1.6, 1.7]
d.tabel("Uji H1 Kriteria Tabel 3.10 pada Cross Validation", H1_HEAD, baris_h1(T11CV), H1_W,
        tengah_kolom=(0, 2, 3, 4, 5, 6, 7, 8),
        catatan="Batas utama: simpangan baku gabungan. Batas pelengkap: simpangan baku selisih berpasangan per fold. "
                "Semua dalam poin persen.")
assert h1["n_dalam_batas_gabungan"] == 7 and h1["n_dalam_batas_berpasangan"] == 7
v10 = h1["per_rasio"]["10%"]
d.para(f"Selisih berada di dalam batas utama pada {h1['n_dalam_batas_gabungan']} dari 7 rasio dan di dalam batas "
       f"pelengkap pada {h1['n_dalam_batas_berpasangan']} dari 7 rasio. Kriteria penerimaan adalah sekurang-kurangnya "
       f"5 dari 7 rasio, sehingga H1 diterima dengan kedua batas. Pada rasio 10 persen, selisih dan batas pelengkap "
       f"bernilai sama, yaitu 2 citra atau {A(v10['selisih_pp'])} poin persen. Rasio ini dihitung di dalam batas "
       f"karena aturannya adalah lebih kecil atau sama dengan. Bila aturannya lebih kecil tegas, hasilnya menjadi 6 "
       f"dari 7 rasio dan H1 tetap diterima.")
h2 = T11CV["H2"]
d.para(f"Hasil uji H2 disajikan pada {d.berikut('Tabel')}.")
d.tabel("Uji H2 Kriteria Tabel 3.10 pada Cross Validation",
        ["Skenario", "Simpangan baku kurva", "Titik terendah kurva"],
        [[NAMA[m], A(h2["std_kurva_ddof1"][m], 4), f"{A(h2['titik_terendah'][m])} (rasio {h2['rasio_titik_terendah'][m]}%)"]
         for m in EMPAT], [4.7, 4.5, 4.5], tengah_kolom=(1, 2))
std_min = min(TUNGGAL, key=lambda m: h2["std_kurva_ddof1"][m])
assert h2["a_std_per_rasio_terkecil"] is False and h2["b_terendah_tidak_lebih_rendah"] is True and std_min == "entropy"
d.para(f"Titik terendah kurva bobot per rasio, {A(h2['titik_terendah']['per_rasio'])} persen, lebih tinggi dari "
       f"titik terendah ketiga kriteria tunggal, sehingga syarat kedua terpenuhi. Namun simpangan baku kurva bobot "
       f"per rasio, {A(h2['std_kurva_ddof1']['per_rasio'], 4)}, lebih besar dari simpangan baku kurva entropi, "
       f"{A(h2['std_kurva_ddof1']['entropy'], 4)}. Syarat pertama tidak terpenuhi, sehingga H2 tidak diterima pada "
       f"cross validation.")

d.judul("4.4.2 Uji Utama pada Hold-out", 3)
hh1, hh2 = T11HO["H1"], T11HO["H2"]
luar = [r for r in R if not hh1["per_rasio"][f"{r}%"]["di_dalam_batas_gabungan"]]
assert luar == [60, 70] and hh1["n_dalam_batas_gabungan"] == 5 and hh1["n_dalam_batas_berpasangan"] == 5
d.para(f"Uji yang sama diterapkan pada hold-out dengan seed sebagai satuan ulangan. Hasil H1 disajikan pada "
       f"{d.berikut('Tabel')}.")
d.tabel("Uji H1 Kriteria Tabel 3.10 pada Hold-out Lima Seed", H1_HEAD, baris_h1(T11HO), H1_W,
        tengah_kolom=(0, 2, 3, 4, 5, 6, 7, 8),
        catatan="Pada rasio 10 persen, L1 dan GM-Ekspansi seri sebagai terbaik. Dipakai kriteria dengan batas utama "
                "terkecil, yaitu GM-Ekspansi.")
v60, v70 = hh1["per_rasio"]["60%"], hh1["per_rasio"]["70%"]
d.para(f"Selisih berada di dalam kedua batas pada {hh1['n_dalam_batas_gabungan']} dari 7 rasio, sehingga H1 "
       f"diterima. Dua rasio berada di luar batas dengan arah berlawanan. Pada rasio 60 persen, bobot per rasio "
       f"lebih rendah {A(abs(v60['selisih_pp']))} poin persen dari entropi. Pada rasio 70 persen, bobot per rasio "
       f"lebih tinggi {A(v70['selisih_pp'])} poin persen dari entropi. Hasil H2 disajikan pada {d.berikut('Tabel')}.")
d.tabel("Uji H2 Kriteria Tabel 3.10 pada Hold-out Lima Seed",
        ["Skenario", "Simpangan baku kurva", "Titik terendah kurva"],
        [[NAMA[m], A(hh2["std_kurva_ddof1"][m], 4), f"{A(hh2['titik_terendah'][m])} (rasio {hh2['rasio_titik_terendah'][m]}%)"]
         for m in EMPAT], [4.7, 4.5, 4.5], tengah_kolom=(1, 2))
assert hh2["diterima"] is True
d.para(f"Pada hold-out, simpangan baku kurva bobot per rasio, {A(hh2['std_kurva_ddof1']['per_rasio'], 4)}, adalah "
       f"yang terkecil, dan titik terendahnya, {A(hh2['titik_terendah']['per_rasio'])} persen, lebih tinggi dari "
       f"titik terendah kriteria tunggal mana pun. H2 diterima pada hold-out. Bobot per rasio menjadi yang terburuk "
       f"pada {T11HO['sel_per_rasio_terburuk']['jumlah']} dari 35 sel seed dan rasio.")

d.judul("4.4.3 Analisis Pelengkap", 3)
d.para(f"Ukuran dari rencana pelaporan cross validation 17 Oktober 2026 disajikan pada {d.berikut('Tabel')}.")
ws = CV["worst_drop_sekunder_per_fold"]
M5 = EMPAT + ["val_selected"]
d.tabel("Ukuran Kurva Rencana Pelaporan pada Cross Validation",
        ["Ukuran"] + [NAMA[m] for m in M5],
        [["Kemiringan"] + [A(kurva_cv[m]["slope"], 4) for m in M5],
         ["R kuadrat"] + [A(kurva_cv[m]["r2"]) for m in M5],
         ["Rata-rata 10-70%"] + [A(kurva_cv[m]["mean_10_70"]) for m in M5],
         ["Penurunan terburuk"] + [A(kurva_cv[m]["worst_drop_vs_kontrol"]) for m in M5],
         ["Penurunan terburuk per fold"] + [f"{A(ws[m]['mean'])} ± {A(ws[m]['std_ddof1'])}" for m in M5]],
        [3.7, 2.0, 2.0, 2.0, 2.0, 2.0], tengah_kolom=(1, 2, 3, 4, 5),
        catatan="Penurunan terburuk adalah akurasi kontrol 0 persen dikurangi akurasi uji terendah di rasio 10 sampai "
                "70 persen. Nilai utama dari kurva rata-rata fold.")
slope_terlandai = max(EMPAT, key=lambda m: kurva_cv[m]["slope"])
assert CV["H2"]["berlaku"] is False and slope_terlandai == "entropy"
assert max(EMPAT, key=lambda m: kurva_cv[m]["mean_10_70"]) == "per_rasio"
assert min(M5, key=lambda m: kurva_cv[m]["worst_drop_vs_kontrol"]) == "per_rasio"
d.para(f"Ukuran pertama terpenuhi, karena bobot per rasio tidak pernah menjadi yang terburuk pada rata-rata fold. "
       f"Ukuran kedua tidak terpenuhi, karena kemiringan paling landai dimiliki entropi "
       f"({A(kurva_cv['entropy']['slope'], 4)}), sedangkan bobot per rasio {A(kurva_cv['per_rasio']['slope'], 4)}. "
       f"Bobot per rasio memiliki rata-rata akurasi 10 sampai 70 persen tertinggi dan penurunan terburuk terkecil di "
       f"antara kelima skenario. Selisih rata-rata 10 sampai 70 persen terhadap skenario lain berada di bawah 2 poin "
       f"persen.")
d.para(f"Selisih berpasangan per fold disajikan pada {d.berikut('Tabel')}. Terhadap GM-Ekspansi sebagai pembanding "
       f"utama, hanya rasio 70 persen yang mencapai 2 poin persen, yaitu "
       f"{A(pas['gm']['70%']['mean_pp'], tanda=True)} poin persen dengan kelima fold positif. Pada rasio "
       f"{persen_daftar(gm_neg)}, rata-rata selisihnya negatif tetapi di bawah 2 poin persen.")


def sel_pas(b, r):
    e = pas[b][f"{r}%"]
    bintang = "*" if e["abs_mean_mencapai_2pp"] else ""
    return f"{A(e['mean_pp'], tanda=True)}{bintang} ({e['n_positif']}/{e['n_nol']}/{e['n_negatif']})"


d.tabel("Selisih Berpasangan per Fold, Bobot per Rasio Dikurangi Pembanding (Poin Persen)",
        ["Rasio", "GM-Ekspansi (utama)", "L1", "Entropi", "Val-selected", "Kontrol 0%"],
        [[f"{r}%"] + [sel_pas(b, r) for b in ("gm", "l1", "entropy", "val_selected", "kontrol")] for r in R],
        [1.2, 2.5, 2.5, 2.5, 2.5, 2.5], tengah_kolom=tuple(range(6)),
        catatan="Angka dalam kurung: jumlah fold positif / nol / negatif. Tanda * menandai rata-rata selisih yang "
                "mencapai 2 poin persen. Selisih terhadap Val-selected dan kontrol bersifat deskriptif.")
assert l1_2pp == [70] and ent_2pp == [] and vs_2pp == []
eks = CV["eksploratori_selisih_slope_x60"]
d.para(f"Terhadap L1, hanya rasio 70 persen yang mencapai 2 poin persen. Terhadap entropi dan Val-selected, tidak ada "
       f"rasio yang mencapai 2 poin persen. Terhadap kontrol, bobot per rasio lebih rendah lebih dari 2 poin persen "
       f"mulai rasio 50 persen pada kelima fold. Sebagai analisis eksploratori, selisih kemiringan dikalikan 60. "
       f"Pada cross validation, nilainya {A(eks['cv']['l1']['setara_pp_rentang_60'], tanda=True)} terhadap L1, "
       f"{A(eks['cv']['gm']['setara_pp_rentang_60'], tanda=True)} terhadap GM-Ekspansi, dan "
       f"{A(eks['cv']['entropy']['setara_pp_rentang_60'], tanda=True)} terhadap entropi. Ketiganya di bawah 2 poin "
       f"persen. Pada hold-out, nilainya {A(eks['holdout_5_seed']['l1']['setara_pp_rentang_60'], tanda=True)}, "
       f"{A(eks['holdout_5_seed']['gm']['setara_pp_rentang_60'], tanda=True)}, dan "
       f"{A(eks['holdout_5_seed']['entropy']['setara_pp_rentang_60'], tanda=True)} poin persen.")
assert all(pas["kontrol"][f"{r}%"]["n_negatif"] == 5 for r in (50, 60, 70))

d.judul("4.4.4 Rekapitulasi Pengujian Hipotesis", 3)
d.para(f"Seluruh hasil pengujian hipotesis dirangkum pada {d.berikut('Tabel')}.")
ya = lambda b: "Diterima" if b else "Tidak diterima"  # noqa: E731
d.tabel("Rekapitulasi Pengujian Hipotesis",
        ["Hipotesis dan definisi", "Evaluasi", "Hasil", "Keterangan"],
        [["H1, Tabel 3.10 (utama)", "Cross validation", ya(h1["diterima_batas_gabungan_utama"]),
          f"{h1['n_dalam_batas_gabungan']}/7 rasio di dalam batas utama, {h1['n_dalam_batas_berpasangan']}/7 batas pelengkap"],
         ["H2, Tabel 3.10 (utama)", "Cross validation", ya(h2["diterima"]), "Simpangan baku kurva entropi lebih kecil"],
         ["H1, Tabel 3.10", "Hold-out", ya(hh1["diterima_batas_gabungan_utama"]),
          f"{hh1['n_dalam_batas_gabungan']}/7 rasio di dalam kedua batas"],
         ["H2, Tabel 3.10", "Hold-out", ya(hh2["diterima"]), "Kedua syarat terpenuhi"],
         ["Tidak pernah terburuk (pelengkap)", "Cross validation", "Terpenuhi" if CV["H1"]["berlaku"] else "Tidak",
          "Rata-rata fold, seri dihitung terburuk"],
         ["Kemiringan paling landai (pelengkap)", "Cross validation", "Terpenuhi" if CV["H2"]["berlaku"] else "Tidak terpenuhi",
          "Kemiringan entropi paling landai"]],
        [4.3, 2.6, 2.3, 4.5])
d.para("H1 diterima pada kedua desain evaluasi. H2 diterima pada hold-out tetapi tidak diterima pada cross "
       "validation. Karena cross validation adalah evaluasi utama, H2 tidak terbukti secara konsisten.")

# ---------------- 4.5 ----------------
d.judul("4.5 Hasil Hold-out Lima Seed", 2)
d.judul("4.5.1 Akurasi Uji", 3)
d.para(f"Hasil hold-out disajikan pada {d.berikut('Tabel')} dan {d.berikut('Gambar')}. Tabel ini juga memuat "
       f"skenario F (bobot seragam), yang hasil cross validation-nya telah disajikan pada Subbab 4.3.4.")
M6 = ["l1", "gm", "entropy", "seragam", "per_rasio", "val_selected"]
d.tabel("Akurasi Uji Hold-out Lima Seed (Rata-rata ± Simpangan Baku, Persen)",
        ["Rasio", "L1", "GM-Ekspansi", "Entropi", "Seragam", "Per rasio", "Val-selected"],
        [["0% (kontrol)", f"{A(ho_kon['mean'])} ± {A(ho_kon['std_ddof1'])}", "", "", "", "", ""]] +
        [[f"{r}%"] + [f"{A(ho_pm[m][f'{r}%']['mean'])} ± {A(ho_pm[m][f'{r}%']['std_ddof1'])}" for m in M6] for r in R] +
        [["Kemiringan"] + [A(ho_kurva[m]["slope_pp_per_persen"], 4) for m in M6],
         ["Rata-rata 10-70%"] + [A(ho_kurva[m]["mean_acc_10_70"]) for m in M6],
         ["Penurunan terburuk"] + [A(ho_kurva[m]["worst_drop_vs_kontrol"]) for m in M6]],
        [1.7, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], tengah_kolom=tuple(range(7)))
d.gambar(FIG / "gambar_holdout_akurasi_vs_rasio.png", "Akurasi Uji terhadap Rasio Pemangkasan pada Hold-out Lima Seed", 12.5)
assert max(M6, key=lambda m: ho_kurva[m]["mean_acc_10_70"]) == "per_rasio"
assert max(M6, key=lambda m: ho_kurva[m]["slope_pp_per_persen"]) == "per_rasio"
d.para(f"Pada hold-out, bobot per rasio tidak pernah menjadi yang terburuk di antara lima skenario B sampai F. "
       f"Skenario ini memiliki kemiringan paling landai, rata-rata 10 sampai 70 persen tertinggi, dan penurunan "
       f"terburuk terkecil. Dibanding bobot seragam pada rasio 20 sampai 70 persen, bobot per rasio lebih tinggi "
       f"pada {persen_daftar(ser_lebih)}, sama pada {persen_daftar(ser_seri)}, dan lebih rendah pada "
       f"{persen_daftar(ser_kurang)} dengan selisih {A(abs(ser_banding[ser_kurang[0]]))} poin persen. Kurva entropi "
       f"naik pada rasio 60 persen menjadi {A(ho_pm['entropy']['60%']['mean'])} persen, lebih tinggi dari skenario "
       f"lain pada rasio itu.")
assert len(ser_kurang) == 1

d.judul("4.5.2 Dampak Citra Duplikat", 3)
d.para(f"Perbandingan hasil hold-out pada 175 citra uji dan pada 169 citra uji tanpa enam citra yang memiliki "
       f"kembaran identik disajikan pada {d.berikut('Tabel')}.")
M5d = ["l1", "gm", "entropy", "seragam", "per_rasio"]
rows = [["0% (kontrol)", f"{A(DUP['kontrol']['175']['mean'])} / {A(DUP['kontrol']['169']['mean'])}", "", "", "", ""]]
for r in R:
    rows.append([f"{r}%"] + [f"{A(DUP['per_metode'][m][f'{r}%']['175']['mean'])} / {A(DUP['per_metode'][m][f'{r}%']['169']['mean'])}"
                             for m in M5d])
rows.append(["Kemiringan"] + [f"{A(DUP['h2']['175']['kurva'][m]['slope'], 4)} / {A(DUP['h2']['169']['kurva'][m]['slope'], 4)}"
                              for m in M5d])
d.tabel("Akurasi Hold-out pada 175 dan 169 Citra Uji (Rata-rata Lima Seed, Persen)",
        ["Rasio", "L1", "GM-Ekspansi", "Entropi", "Seragam", "Per rasio"], rows,
        [1.7, 2.4, 2.4, 2.4, 2.4, 2.4], tengah_kolom=tuple(range(6)),
        catatan="Setiap sel berisi nilai pada 175 citra / 169 citra.")
smt = DUP["selisih_mean_terbesar"]
assert DUP["peringkat_5_metode_berubah_di"] == []
d.para(f"Membuang keenam citra menurunkan akurasi hampir semua skenario sebesar kurang dari 1 poin persen. Selisih "
       f"rata-rata terbesar adalah {A(smt['pp'], tanda=True)} poin persen pada {NAMA[smt['metode']]} rasio "
       f"{str(smt['rasio']).replace('%', '')} persen. Peringkat kelima skenario tidak berubah pada rasio mana pun, dan "
       f"kemiringan bobot per rasio tetap paling landai. Dengan demikian, keenam citra duplikat tidak mengubah "
       f"kesimpulan hold-out.")

# ---------------- 4.6 ----------------
d.judul("4.6 Efisiensi Model", 2)
d.para(f"Metrik efisiensi disajikan pada {d.berikut('Tabel')}. Karena ukuran tensor pada rasio yang sama identik "
       f"untuk semua skenario, metrik ini berlaku untuk semua skenario pada rasio tersebut. Arsitektur model cross "
       f"validation juga identik dengan model hold-out pada rasio yang sama.")
rows = []
for r in ["0"] + [str(x) for x in R]:
    e = EF[r]
    rows.append([f"{r}%", A(e["params"] / 1e6, 3), "" if r == "0" else A(e["hemat_params_persen"]), A(e["ukuran_mb"]),
                 A(e["macs_M"]), "" if r == "0" else A(e["hemat_macs_persen"]),
                 f"{A(e['inferensi_median_ms'])} ({A(e['inferensi_iqr_ms'])})", "" if r == "0" else A(e["hemat_inferensi_persen"], 1)])
d.tabel("Jumlah Parameter, Ukuran, MACs, dan Waktu Inferensi CPU per Rasio",
        ["Rasio", "Parameter (juta)", "Hemat (%)", "Ukuran (MB)", "MACs (juta)", "Hemat (%)", "Waktu (ms)", "Turun (%)"],
        rows, [1.3, 1.8, 1.5, 1.7, 1.7, 1.5, 2.7, 1.5], tengah_kolom=tuple(range(8)),
        catatan="Waktu: median (rentang antarkuartil) dari 900 inferensi satu thread dalam satu sesi. MACs: konvolusi "
                "dan linear untuk satu citra 224 kali 224.")
e0, e70 = EF["0"], EF["70"]
d.para(f"Model tanpa pemangkasan memerlukan {A(e0['macs_M'])} juta MACs, sejalan dengan sekitar 300 juta "
       f"operasi multiply-add yang dilaporkan Sandler dkk. (2018) untuk MobileNetV2 pada resolusi yang sama. "
       f"Pengurangan MACs sedikit lebih besar dari pengurangan parameter. Penyebabnya, bagian yang tidak dipangkas "
       f"menyumbang porsi parameter yang lebih besar daripada porsi MACs. Contohnya, konvolusi terakhir 320 ke 1.280 "
       f"channel memuat sekitar 18 persen parameter model tanpa pemangkasan, tetapi hanya sekitar 7 persen MACs "
       f"karena bekerja pada peta fitur 7 kali 7. Pada rasio 70 persen, parameter berkurang "
       f"{A(e70['hemat_params_persen'])} persen, MACs berkurang {A(e70['hemat_macs_persen'])} persen, dan waktu "
       f"inferensi turun {A(e70['hemat_inferensi_persen'], 1)} persen, dari {A(e0['inferensi_median_ms'])} menjadi "
       f"{A(e70['inferensi_median_ms'])} milidetik. Penurunan waktu ini menunjukkan bahwa pemangkasan terstruktur "
       f"benar-benar mempercepat inferensi pada CPU biasa.")

# ---------------- 4.7 ----------------
d.judul("4.7 Analisis Kesalahan Klasifikasi", 2)
d.para(f"Rata-rata jumlah kesalahan per fold dan kesalahan lintas komoditas pada cross validation disajikan pada "
       f"{d.berikut('Tabel')}. Setiap fold berisi 227 citra uji.")
kk = KS["kontrol/0"]
d.tabel("Rata-rata Kesalahan Klasifikasi per Fold pada Cross Validation",
        ["Rasio", "L1", "GM-Ekspansi", "Entropi", "Bobot per rasio"],
        [["0% (kontrol)", f"{A(kk['rata_kesalahan_per_fold'], 1)} ({A(kk['rata_lintas_tanaman_per_fold'], 1)})", "", "", ""]] +
        [[f"{r}%"] + [f"{A(KS[f'{m}/{r}']['rata_kesalahan_per_fold'], 1)} ({A(KS[f'{m}/{r}']['rata_lintas_tanaman_per_fold'], 1)})"
                      for m in EMPAT] for r in R],
        [1.7, 3.0, 3.0, 3.0, 3.0], tengah_kolom=tuple(range(5)),
        catatan="Angka dalam kurung: rata-rata kesalahan lintas komoditas per fold.")
tot = N4["cv"]["total_kesalahan_semua_model_pruning"]
top = N4["cv"]["pasangan_tersering_semua_model_pruning"]
padi = top[0][1] + top[1][1]
assert {top[0][0], top[1][0]} == {"Leaf_Blast_Rice -> Brown_Spot_Rice", "Brown_Spot_Rice -> Leaf_Blast_Rice"}
d.para(f"Sebagian besar kesalahan terjadi di dalam satu komoditas. Pada kontrol, rata-rata "
       f"{A(kk['rata_kesalahan_per_fold'], 1)} kesalahan per fold, dan hanya {A(kk['rata_lintas_tanaman_per_fold'], 1)} "
       f"di antaranya lintas komoditas. Kesalahan lintas komoditas meningkat pada rasio tinggi. Pada rasio 70 persen, "
       f"bobot per rasio memiliki rata-rata kesalahan paling sedikit di antara keempat skenario, sejalan dengan "
       f"akurasinya. Lima pasangan kesalahan tersering pada seluruh model hasil pemangkasan disajikan pada "
       f"{d.berikut('Tabel')}.")
d.tabel("Pasangan Kesalahan Tersering pada Seluruh Model Hasil Pemangkasan Cross Validation",
        ["Kelas asli dan prediksi", "Jumlah", "Persen dari semua kesalahan"],
        [[p.replace(" -> ", " menjadi "), str(n), A(n / tot * 100, 1)] for p, n in top],
        [7.7, 2.5, 3.5], tengah_kolom=(1, 2),
        catatan=f"Total {tot} kesalahan dari 140 model hasil pemangkasan (4 skenario, 7 rasio, 5 fold).")
d.para(f"Kesalahan antara Leaf_Blast_Rice dan Brown_Spot_Rice ke dua arah mencakup {A(padi / tot * 100, 1)} persen "
       f"dari seluruh kesalahan. Kedua kelas adalah penyakit cendawan pada padi dengan bercak yang mirip. Pasangan "
       f"berikutnya adalah Healthy_Sugarcane dan Mosaic_Sugarcane, yaitu daun tebu sehat dan daun tebu bergejala "
       f"virus. Pola ini sama dengan pola pada hold-out, yaitu pasangan tersering Leaf_Blast_Rice menjadi "
       f"Brown_Spot_Rice.")

# ---------------- 4.8 ----------------
d.judul("4.8 Penentuan Titik Operasi", 2)
d.para(f"Titik operasi ditentukan sebagai rasio terbesar yang rata-rata akurasi bobot per rasionya masih berada "
       f"dalam 2 poin persen dari kontrol rasio 0 persen, berturut-turut dari rasio 10 persen. Selisih terhadap kontrol "
       f"disajikan pada {d.berikut('Tabel')}.")
d.tabel("Selisih Akurasi Bobot per Rasio terhadap Kontrol 0 Persen (Poin Persen)",
        ["Rasio", "Cross validation", "Hold-out"],
        [[f"{r}%", A(TO["cv"]["selisih_vs_kontrol_pp"][str(r)], tanda=True), A(TO["holdout"]["selisih_vs_kontrol_pp"][str(r)], tanda=True)]
         for r in R], [3.7, 5.0, 5.0], tengah_kolom=(0, 1, 2))
spf = TO["cv"]["selisih_per_fold_pada_titik"]
et = EF[str(TITIK)]
n_luar = sum(1 for x in spf if abs(x) >= 2)
d.para(f"Pada kedua desain evaluasi, titik tersebut adalah rasio {TITIK} persen. Pada rasio ini, model memerlukan "
       f"{A(et['params'] / 1e6, 3)} juta parameter dan {A(et['macs_M'])} juta MACs, atau berkurang "
       f"{A(et['hemat_params_persen'])} dan {A(et['hemat_macs_persen'])} persen. Waktu inferensinya "
       f"{A(et['inferensi_median_ms'])} milidetik, turun {A(et['hemat_inferensi_persen'], 1)} persen. Pada tingkat fold, "
       f"{n_luar} dari 5 fold menunjukkan penurunan lebih dari 2 poin persen di rasio ini, yaitu "
       f"{A(min(spf), tanda=True)} poin persen. Mulai rasio {TITIK + 10} persen, penurunan rata-rata melebihi 2 poin "
       f"persen pada kedua desain.")

# ---------------- 4.9 Pembahasan ----------------
d.judul("4.9 Pembahasan", 2)
d.judul("4.9.1 Kinerja Bobot per Rasio terhadap Kriteria Tunggal", 3)
d.para("Hasil uji H1 menunjukkan bahwa bobot per rasio menghasilkan akurasi yang setara dengan kriteria tunggal "
       "terbaik pada hampir semua rasio. Hal ini berlaku pada cross validation dan hold-out. Nilai praktisnya terletak "
       "pada fakta bahwa kriteria tunggal terbaik tidak dapat diketahui sebelum eksperimen. Bobot per rasio tidak "
       "pernah menjadi yang terburuk pada rata-rata, sedangkan setiap kriteria tunggal pernah menjadi yang terburuk "
       "pada rasio tertentu. Biaya tambahannya hanya pada tahap penentuan bobot. Arsitektur dan waktu inferensi model "
       "akhir sama dengan kriteria tunggal pada rasio yang sama.")
d.para(f"Keunggulan yang melewati ambang 2 poin persen hanya muncul pada rasio 70 persen. Pada cross validation, bobot "
       f"per rasio unggul {A(pas['gm']['70%']['mean_pp'])} poin persen atas GM-Ekspansi dan "
       f"{A(pas['l1']['70%']['mean_pp'])} poin persen atas L1, dengan kelima fold searah. Pada rasio ini bobot "
       f"cenderung condong ke entropi, kriteria tunggal terbaik di 70 persen pada kedua desain. Sebaliknya, pada rasio "
       f"40 sampai 60 persen bobot per rasio sedikit di bawah GM-Ekspansi pada cross validation, meskipun selisihnya "
       f"di bawah 2 poin persen.")

d.judul("4.9.2 Perbedaan Hasil H2 antara Hold-out dan Cross Validation", 3)
d.para(f"H2 diterima pada hold-out tetapi tidak pada cross validation. Salah satu penyebabnya terlihat pada "
       f"{d.berikut('Tabel')}, yaitu kriteria tunggal terbaik berbeda antara kedua desain evaluasi.")
d.tabel("Kriteria Tunggal Terbaik per Rasio pada Kedua Desain Evaluasi",
        ["Rasio", "Hold-out lima seed", "Cross validation lima fold"],
        [[f"{r}%", " = ".join(NAMA[k] for k in terbaik_tunggal_ho[r]), " = ".join(NAMA[k] for k in terbaik_tunggal_cv[r])] for r in R],
        [2.7, 5.5, 5.5], tengah_kolom=(0,))
d.para(f"Pada hold-out, peringkat kriteria tunggal berganti-ganti antar rasio, dan kurva entropi naik tajam pada "
       f"rasio 60 persen. Pada cross validation, GM-Ekspansi menjadi kriteria tunggal terbaik di hampir semua rasio, "
       f"dan kurva entropi menurun lebih rata. Akibatnya simpangan baku kurva entropi pada cross validation, "
       f"{A(h2['std_kurva_ddof1']['entropy'], 4)}, lebih kecil dari bobot per rasio. Hold-out hanya memakai satu "
       f"pembagian data, sehingga pola peringkat yang tampak di sana sebagian bergantung pada 175 citra uji yang "
       f"kebetulan terpilih. Temuan ini menunjukkan pentingnya cross validation untuk menilai klaim kestabilan kurva.")

d.judul("4.9.3 Kepekaan Bobot terhadap Variasi Validasi", 3)
d.para(f"Rumus bobot memakai selisih akurasi validasi ditambah konstanta 0,01. Dengan 174 citra validasi, selisih satu "
       f"citra setara dengan 0,0057. Selisih sekecil ini sudah cukup mengubah bobot sebuah kriteria dari 0,333 menjadi "
       f"0,441, seperti pada rasio 20 persen hold-out. Di sisi lain, variasi antar run pelatihan jauh lebih besar dari "
       f"satu citra. Pada hold-out, {NAMA[var_run[0]]} rasio {var_run[1]} persen dengan seed 42 yang sama berbeda "
       f"{A(abs(var_run[2]))} poin persen antara run berurutan dan run dengan seed di-reset. Pada cross validation, "
       f"akurasi validasi rata-rata {A(min(gap.values()))} sampai {A(max(gap.values()))} poin persen lebih tinggi dari "
       f"akurasi uji, karena validasi juga dipakai untuk memilih epoch terbaik.")
d.para("Dengan demikian, sebagian dari perbedaan bobot antar rasio dan antar fold kemungkinan mencerminkan variasi "
       "validasi, bukan perbedaan kekuatan kriteria yang sebenarnya. Hal ini sejalan dengan besarnya variasi bobot "
       "antar fold pada Subbab 4.2.2. Meskipun demikian, bobot per rasio tetap tidak pernah menjadi yang terburuk pada "
       "rata-rata. Penurunan bobot yang lebih stabil, misalnya dari beberapa run validasi, menjadi saran penelitian "
       "lanjutan dan tidak diterapkan pada penelitian ini karena rumus bobot ditetapkan sebelum hasil diketahui.")

d.judul("4.9.4 Perbandingan dengan Bobot Seragam dan Val-selected", 3)
d.para(f"Bobot seragam menggabungkan ketiga kriteria tanpa memakai informasi validasi. Pada hold-out, bobot per rasio "
       f"lebih tinggi dari bobot seragam pada {len(ser_lebih)} dari 6 rasio, tetapi hanya rasio 70 persen yang "
       f"selisihnya mencapai 2 poin persen. Pada cross validation (Subbab 4.3.4), keunggulan itu tidak terlihat. "
       f"Kedua skema setara pada {len(ser_setara_utama)} dari 7 rasio terhadap batas simpangan baku gabungan, dan "
       f"bobot seragam justru memiliki kemiringan paling landai. Val-selected memakai informasi validasi yang sama "
       f"dengan bobot per rasio, tetapi memilih satu kriteria saja. Pada cross validation, selisih bobot per rasio "
       f"terhadap Val-selected tidak mencapai 2 poin persen pada rasio mana pun. Hasil ini menunjukkan bahwa manfaat "
       f"utama berasal dari penggabungan ketiga kriteria itu sendiri, bukan dari cara bobot diturunkan. Sejalan "
       f"dengan Subbab 4.9.3, bobot per rasio yang bergantung pada selisih validasi beberapa citra tidak memberi "
       f"keunggulan yang konsisten atas bobot seragam, yang tidak memerlukan 21 run ablasi tambahan.")
assert ho_pm["per_rasio"]["70%"]["mean"] - ho_pm["seragam"]["70%"]["mean"] >= 2.0
assert all(abs(ser_banding[r]) < 2.0 for r in R[1:] if r != 70)

d.judul("4.10 Keterbatasan Penelitian", 2)
d.para("Penelitian ini memiliki beberapa keterbatasan. Pertama, data terdiri atas 1.161 citra dari sembilan kelas, "
       "dengan 175 citra uji pada hold-out dan 227 citra uji per fold. Resolusi akurasi karena itu kasar, dan jumlah "
       "ulangan lima membuat kekuatan uji statistik rendah. Kedua, bobot per rasio diturunkan dari satu run validasi per "
       "kriteria, sehingga peka terhadap variasi validasi seperti dibahas pada Subbab 4.9.3. Ketiga, hold-out "
       "mengandung enam citra uji yang memiliki kembaran identik di data latih atau validasi. Dampaknya telah diukur "
       "dan tidak mengubah kesimpulan, dan cross validation bebas dari masalah ini. Kemiripan yang tidak identik, "
       "misalnya foto berurutan dari daun yang sama, belum diperiksa.")
d.para("Keempat, pembanding bobot seragam pada cross validation ditambahkan setelah pengujian hipotesis selesai, "
       "sehingga hasilnya dilaporkan sebagai pembanding dan tidak ikut menentukan penerimaan H1 dan H2. Kelima, waktu "
       "inferensi hanya diukur pada satu jenis CPU "
       "laptop, belum pada perangkat bergerak. Keenam, penelitian ini hanya memakai MobileNetV2 dan satu kumpulan data, "
       "sehingga hasilnya belum dapat digeneralisasi ke arsitektur atau domain lain.")
d.simpan(OUT4)
n4 = dict(d.no)

# =====================================================================
# BAB V
# =====================================================================
d5 = DokumenBab(5)
d5.judul("BAB V", 1)
d5.judul("PENUTUP", 1)
d5.judul("5.1 Kesimpulan", 2)
d5.para("Berdasarkan hasil dan pembahasan, penelitian ini menghasilkan kesimpulan berikut.")
d5.para(f"Pertama, sistem penskoran multi-kriteria berhasil dirancang dan diterapkan pada pruning terstruktur "
        f"MobileNetV2. Sistem ini menggabungkan norma L1 bobot filter, redundansi geometric median dari bobot "
        f"expansion convolution, dan entropi Shannon peta fitur. Ketiganya dinormalisasi per lapisan dan dijumlahkan "
        f"dengan bobot yang diturunkan dari akurasi validasi pada setiap rasio pemangkasan. Pemangkasan pada channel "
        f"intermediate menghasilkan tensor yang benar-benar mengecil. Pada rasio 70 persen, parameter berkurang "
        f"{A(e70['hemat_params_persen'])} persen, MACs berkurang {A(e70['hemat_macs_persen'])} persen, dan waktu "
        f"inferensi CPU turun {A(e70['hemat_inferensi_persen'], 1)} persen.")
d5.para(f"Kedua, H1 diterima. Pada cross validation lima fold sebagai evaluasi utama, selisih akurasi bobot per rasio "
        f"terhadap kriteria tunggal terbaik berada di dalam batas simpangan baku pada "
        f"{h1['n_dalam_batas_gabungan']} dari 7 rasio. Pada hold-out lima seed, hal yang sama terjadi pada "
        f"{hh1['n_dalam_batas_gabungan']} dari 7 rasio. Bobot per rasio juga tidak pernah menjadi yang terburuk pada "
        f"rata-rata di kedua evaluasi. Keunggulan yang melewati 2 poin persen hanya terlihat pada rasio 70 persen, "
        f"yaitu {A(pas['gm']['70%']['mean_pp'])} poin persen atas GM-Ekspansi pada cross validation.")
d5.para(f"Ketiga, H2 tidak diterima pada cross validation. Titik terendah kurva bobot per rasio memang paling tinggi, "
        f"yaitu {A(h2['titik_terendah']['per_rasio'])} persen, tetapi simpangan baku kurvanya lebih besar dari "
        f"entropi. Pada hold-out, H2 diterima. Karena hasil kedua evaluasi berbeda dan cross validation adalah "
        f"evaluasi utama, klaim bahwa bobot per rasio menghasilkan penurunan akurasi paling landai tidak terbukti "
        f"secara konsisten.")
d5.para(f"Keempat, rasio pemangkasan {TITIK} persen menjadi titik operasi yang layak. Pada rasio ini akurasi bobot per "
        f"rasio masih berada dalam 2 poin persen dari model tanpa pemangkasan pada kedua evaluasi, dengan pengurangan "
        f"parameter {A(et['hemat_params_persen'])} persen, pengurangan MACs {A(et['hemat_macs_persen'])} persen, dan "
        f"waktu inferensi {A(et['inferensi_median_ms'])} milidetik.")
d5.para(f"Kelima, sebagai pembanding tambahan di luar uji hipotesis, bobot seragam sepertiga memberi hasil setara "
        f"dengan bobot per rasio pada cross validation di {len(ser_setara_utama)} dari 7 rasio. Manfaat utama sistem "
        f"penskoran berasal dari penggabungan ketiga kriteria, sehingga bobot seragam dapat dipakai bila 21 run "
        f"ablasi kriteria tunggal untuk menurunkan bobot per rasio tidak memungkinkan.")
d5.judul("5.2 Saran", 2)
d5.para("Berdasarkan keterbatasan penelitian, beberapa saran untuk penelitian lanjutan adalah sebagai berikut.")
d5.para("Pertama, bobot per rasio sebaiknya diturunkan dari informasi validasi yang lebih stabil, misalnya rata-rata "
        "beberapa run pelatihan atau beberapa pembagian validasi, agar bobot tidak terlalu peka terhadap selisih satu "
        "atau dua citra. Kedua, subset validasi dan pengujian yang lebih besar akan memperhalus resolusi akurasi dan "
        "memungkinkan uji statistik yang lebih kuat. Ketiga, pemeriksaan kemiripan citra sebaiknya diperluas ke citra "
        "yang mirip tetapi tidak identik.")
d5.para("Keempat, metode ini perlu diuji pada arsitektur lain dan kumpulan data lain untuk melihat apakah hasilnya "
        "berlaku umum. Kelima, waktu inferensi dan konsumsi memori perlu diukur langsung pada perangkat bergerak yang "
        "menjadi sasaran penerapan.")
d5.simpan(OUT5)
print(f"[SELESAI] {OUT4} | tabel {n4['Tabel']} gambar {n4['Gambar']}")
print(f"[SELESAI] {OUT5}")
