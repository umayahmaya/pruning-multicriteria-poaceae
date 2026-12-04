"""
78_dokumen_bab3_metodologi.py - Menyusun Bab III Metodologi Penelitian tesis
(.docx, python-docx). Hanya metode, TANPA hasil.

Templat gaya: file proposal final (`../BERKAS PROPOSAL/PROPOSAL PRUNING MAYA FINAL
FIX.docx`) dibuka, isinya dikosongkan, lalu diisi ulang. Gaya Heading, ukuran
halaman, dan margin ikut proposal. Proposal TIDAK diubah (hanya dibaca).
Format: 18,20 x 25,70 cm, margin 2,25 cm, Arial 10 pt, spasi 1,15
(CLAUDE.md Bagian 7 dan poin 16).

Isi mengikuti pelaksanaan sebenarnya (CLAUDE.md), bukan rencana proposal, pada
hal berikut: seluruh eksperimen di CPU (tanpa Colab/GPU), rumus entropi sesuai
compute_entropy_scores, kontrol rasio 0%, pembanding bobot seragam dan
Val-selected, lima seed, cross validation lima fold (ditambahkan setelah seminar
proposal atas permintaan pembimbing), pemeriksaan duplikat, MACs konvolusi dan
linear, protokol waktu inferensi skrip 65, dan uji hipotesis (Tabel 11 proposal
sebagai uji utama, rencana CV 17 Oktober sebagai pelengkap, CLAUDE.md poin 12-15).

Lingkungan: venv_dok/ (python-docx), terpisah dari venv/ penelitian.
Jalankan dari root proyek:
    venv_dok/Scripts/python.exe -u scripts/78_dokumen_bab3_metodologi.py
Hasil: outputs/tesis/Bab_III_Metodologi_Penelitian.docx
"""

import os
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLAT = ROOT.parent / "BERKAS PROPOSAL" / "PROPOSAL PRUNING MAYA FINAL FIX.docx"
GAMBAR = ROOT / "outputs" / "figures_tesis" / "dari_proposal"
OUT = ROOT / "outputs" / "tesis" / "Bab_III_Metodologi_Penelitian.docx"
LEBAR_TEKS_CM = 18.20 - 2 * 2.25

doc = Document(str(TEMPLAT))

# ---------------- kosongkan isi, pertahankan gaya ----------------
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"):
        body.remove(el)
sec = doc.sections[-1]
sec.orientation = WD_ORIENT.PORTRAIT
sec.page_width, sec.page_height = Cm(18.20), Cm(25.70)
for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, s, Cm(2.25))

normal = doc.styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(10)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
normal.paragraph_format.line_spacing = 1.15
for h in ("Heading 1", "Heading 2", "Heading 3"):
    st = doc.styles[h]
    st.font.name = "Arial"
    st.font.color.rgb = RGBColor(0, 0, 0)

no_tabel = [0]
no_gambar = [0]


# ---------------- pembantu ----------------
def judul(teks, level):
    p = doc.add_paragraph(teks, style=f"Heading {level}")
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def para(teks, isian=None):
    """Paragraf isi: rata kiri-kanan, indentasi baris pertama 0,75 cm.
    Teks di antara [[ dan ]] ditandai kuning sebagai isian untuk penulis."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0.75)
    bagian = teks.split("[[")
    p.add_run(bagian[0])
    for b in bagian[1:]:
        isi, sisa = b.split("]]", 1)
        r = p.add_run(isi)
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        p.add_run(sisa)
    return p


def rumus(teks):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(teks)
    r.italic = True
    return p


def caption(jenis, teks):
    if jenis == "Tabel":
        no_tabel[0] += 1
        n = no_tabel[0]
    else:
        no_gambar[0] += 1
        n = no_gambar[0]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = jenis == "Tabel"
    r = p.add_run(f"{jenis} 3.{n}. {teks}")
    r.bold = True
    return f"{jenis} 3.{n}"


def nomor_berikut(jenis):
    return f"{jenis} 3.{(no_tabel if jenis == 'Tabel' else no_gambar)[0] + 1}"


def _border(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for sisi in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{sisi}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)


def _isi_sel(sel, teks, tebal=False, tengah=False):
    sel.text = ""
    p = sel.paragraphs[0]
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.first_line_indent = Cm(0)
    if tengah:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(teks)
    r.font.size = Pt(9)
    r.bold = tebal


def tabel(judul_tabel, header, baris, lebar_cm, tengah_kolom=()):
    caption("Tabel", judul_tabel)
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _border(t)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        _isi_sel(c, h, tebal=True, tengah=True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "E7E7E7")
        c._tc.get_or_add_tcPr().append(shd)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for b in baris:
        cells = t.add_row().cells
        for i, v in enumerate(b):
            _isi_sel(cells[i], v, tengah=i in tengah_kolom)
    assert abs(sum(lebar_cm) - LEBAR_TEKS_CM) < 0.05, (judul_tabel, sum(lebar_cm))
    for row in t.rows:
        for i, w in enumerate(lebar_cm):
            row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def gambar(path, teks, lebar_cm):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(lebar_cm))
    caption("Gambar", teks)


# =====================================================================
# BAB III
# =====================================================================
judul("BAB III", 1)
judul("METODOLOGI PENELITIAN", 1)

# ---------------- 3.1 ----------------
judul("3.1 Jenis Penelitian", 2)
para("Menurut OECD (2015) dalam Frascati Manual, penelitian ini termasuk penelitian terapan sekaligus "
     "pengembangan eksperimental. Penelitian ini menghasilkan artefak berupa sistem penskoran multi-kriteria "
     "untuk pruning terstruktur, lalu menguji efektivitasnya secara empiris melalui eksperimen terukur.")
para("Penelitian ini bersifat eksperimental komparatif. Model hasil pruning dengan sistem penskoran "
     "multi-kriteria berbobot per rasio dibandingkan dengan tiga skenario kriteria tunggal pada tujuh rasio "
     "pemangkasan. Perbandingan dilakukan secara kuantitatif melalui metrik kualitas klasifikasi dan metrik "
     "efisiensi model. Pendekatan eksperimental dipilih karena kedua hipotesis memerlukan bukti berupa "
     "perbandingan angka pada kondisi eksperimen yang terkendali.")

# ---------------- 3.2 ----------------
judul("3.2 Waktu dan Lokasi Penelitian", 2)
para("Penelitian dilaksanakan di Laboratorium Ubiquitous Computing and Networking, Departemen Teknik "
     "Informatika, Fakultas Teknik, Universitas Hasanuddin. Penelitian berlangsung dari [[isi bulan dan tahun "
     "mulai penelitian]] sampai November 2026. Pelatihan model terakhir, yaitu cross validation lima fold, "
     "selesai pada 20 Oktober 2026.")
para("Seluruh pelatihan, evaluasi, dan pengukuran waktu inferensi dijalankan pada satu laptop yang sama "
     "tanpa GPU. Rencana pada proposal untuk memakai GPU melalui Google Colab tidak dilaksanakan. Dengan "
     "demikian semua hasil berasal dari perangkat keras yang sama, sehingga perbedaan perangkat tidak ikut "
     "memengaruhi perbandingan antar skenario.")

# ---------------- 3.3 ----------------
judul("3.3 Tahapan Penelitian", 2)
para(f"Penelitian dirancang dalam enam tahap yang saling berkaitan. Alur tahapan beserta keluaran setiap "
     f"tahap disajikan pada {nomor_berikut('Tabel')} dan digambarkan sebagai diagram alir pada "
     f"{nomor_berikut('Gambar')}.")
tabel("Alur Tahapan Penelitian", ["No", "Tahapan", "Keluaran"], [
    ["1", "Studi Literatur", "Landasan teori, pemetaan celah penelitian, dan kerangka konseptual"],
    ["2", "Pengumpulan dan Praproses Data", "Dataset gabungan sembilan kelas, pembagian hold-out 70/15/15, "
                                            "dan pembagian cross validation lima fold"],
    ["3", "Perancangan Sistem Penskoran Multi-Kriteria", "Formula I(c), normalisasi, dan prosedur penentuan "
                                                         "bobot per rasio"],
    ["4", "Implementasi Sistem", "Kode program pipeline pruning dalam PyTorch"],
    ["5", "Pengujian dan Evaluasi Sistem", "Akurasi dan metrik efisiensi seluruh skenario pada hold-out lima "
                                           "seed dan cross validation lima fold"],
    ["6", "Analisis dan Interpretasi Data", "Pengujian hipotesis dan penentuan rasio pemangkasan yang layak"],
], [1.0, 5.2, 7.5], tengah_kolom=(0,))
gambar(GAMBAR / "diagram_tahapan_penelitian.png", "Diagram Alir Tahapan Penelitian", 5.6)

judul("3.3.1 Studi Literatur", 3)
para("Studi literatur dilaksanakan untuk memahami kondisi terkini penelitian pruning terstruktur pada CNN dan "
     "klasifikasi penyakit daun tanaman famili Poaceae. Penelusuran dilakukan pada sumber ilmiah terindeks "
     "Scopus yang terbit pada 2022 sampai 2026. Sumber primer arsitektur MobileNetV2 dari Sandler dkk. (2018) "
     "tetap digunakan karena merupakan referensi orisinal. Hasil studi literatur dipakai untuk menyusun "
     "landasan teori dan mengidentifikasi celah penelitian.")
judul("3.3.2 Pengumpulan dan Praproses Data", 3)
para("Tiga dataset publik dari Mendeley Data diunduh, masing-masing memuat citra daun padi, tebu, dan jagung. "
     "Dari setiap komoditas dipilih tiga kelas sehingga terbentuk sembilan kelas gabungan. Praproses meliputi "
     "penyeragaman jumlah citra per kelas, penyesuaian ukuran citra, normalisasi, augmentasi pada subset "
     "pelatihan, dan pembagian data. Rinciannya dijelaskan pada Subbab 3.5.")
judul("3.3.3 Perancangan Sistem Penskoran Multi-Kriteria", 3)
para("Perancangan dimulai dari perumusan tiga kriteria kepentingan channel secara matematis. Tahap ini "
     "dilanjutkan dengan normalisasi min-maks per lapisan, fungsi penskoran gabungan berupa penjumlahan "
     "berbobot, dan rumus penentuan bobot per rasio dari akurasi validasi kriteria tunggal. Perancangan juga "
     "menetapkan lokus pemangkasan pada channel intermediate di dalam inverted residual block.")
judul("3.3.4 Implementasi Sistem", 3)
para("Hasil perancangan diterjemahkan ke dalam kode program Python dengan framework PyTorch. Alurnya dimulai "
     "dari pemuatan MobileNetV2 pretrained ImageNet, pelatihan baseline, perhitungan tiga skor kepentingan "
     "channel, perhitungan skor gabungan, pemangkasan channel berdasarkan peringkat skor, rekonstruksi "
     "arsitektur dengan dimensi channel baru, hingga fine-tuning model hasil pemangkasan.")
judul("3.3.5 Pengujian dan Evaluasi Sistem", 3)
para("Model diuji pada data yang tidak pernah dipakai untuk pelatihan, pemilihan epoch, maupun penentuan "
     "bobot. Pengujian dilakukan dengan dua desain evaluasi, yaitu hold-out dengan lima seed dan cross "
     "validation lima fold. Kedua desain dijelaskan pada Subbab 3.9.")
judul("3.3.6 Analisis dan Interpretasi Data", 3)
para("Data hasil eksperimen dianalisis dengan statistik deskriptif dan komparatif. Analisis difokuskan pada "
     "pengujian kedua hipotesis dengan kriteria keberhasilan yang ditetapkan pada proposal, ditambah analisis "
     "pelengkap yang ditetapkan sebelum hasil akhir tersedia. Rinciannya dijelaskan pada Subbab 3.11.")

# ---------------- 3.4 ----------------
judul("3.4 Perangkat Penelitian", 2)
judul("3.4.1 Perangkat Keras", 3)
para(f"Spesifikasi perangkat keras disajikan pada {nomor_berikut('Tabel')}.")
tabel("Spesifikasi Perangkat Keras", ["No", "Perangkat", "Spesifikasi", "Fungsi"], [
    ["1", "Laptop", "Prosesor AMD Ryzen 3 5300U, RAM 8 GB, tanpa GPU dedicated, Windows 11 Home",
     "Seluruh pelatihan, evaluasi, dan pengukuran waktu inferensi"],
], [1.0, 2.4, 5.4, 4.9], tengah_kolom=(0,))
judul("3.4.2 Perangkat Lunak", 3)
para(f"Versi perangkat lunak yang dipakai pada seluruh eksperimen disajikan pada {nomor_berikut('Tabel')}.")
tabel("Spesifikasi Perangkat Lunak", ["Perangkat Lunak", "Versi", "Fungsi"], [
    ["Python", "3.13.14", "Bahasa pemrograman utama"],
    ["PyTorch", "2.13.0 (CPU)", "Framework deep learning dan implementasi pruning"],
    ["torchvision", "0.28.0 (CPU)", "Augmentasi citra dan bobot pretrained ImageNet"],
    ["thop", "0.1.1", "Pembanding perhitungan beban komputasi"],
    ["scikit-learn", "1.7.1", "Pembagian data dan metrik evaluasi klasifikasi"],
    ["NumPy", "2.5.1", "Komputasi numerik"],
    ["SciPy", "1.18.0", "Regresi linear dan statistik deskriptif"],
    ["Matplotlib", "3.11.1", "Visualisasi hasil eksperimen"],
    ["Visual Studio Code", "Terkini", "Lingkungan pengembangan"],
], [3.6, 3.0, 7.1])

# ---------------- 3.5 ----------------
judul("3.5 Data Penelitian", 2)
judul("3.5.1 Sumber dan Komposisi Data", 3)
para("Data yang digunakan adalah data sekunder berupa citra daun dari tiga dataset publik di Mendeley Data. "
     "Citra daun padi bersumber dari Rice Leaf Bacterial and Fungal Disease Dataset yang dipublikasikan Hasan "
     "(2023) dengan DOI 10.17632/hx6f852hw4.2. Citra daun tebu bersumber dari Sugarcane Leaf Disease Dataset "
     "yang dipublikasikan Daphal (2022) dengan DOI 10.17632/9424skmnrk.1. Citra daun jagung bersumber dari "
     "Seasonal Corn Leaf Disease Dataset yang dipublikasikan Ahmad (2025) dengan DOI 10.17632/vy629dngm8.1, "
     "dengan hanya menggunakan folder citra asli. Ketiga dataset berlisensi CC BY 4.0.")
para("Pemilihan gabungan ketiga dataset ini didasarkan pada pertimbangan metodologis. Perbedaan antar "
     "kriteria pemangkasan hanya terbaca apabila tugas klasifikasinya memberi ruang bagi perbedaan tersebut. "
     "Pada tugas yang seluruh kelasnya mudah dibedakan, setiap kriteria cenderung menghasilkan akurasi yang "
     "serupa. Gabungan ketiga dataset ini memiliki tiga ciri yang relevan dengan kebutuhan tersebut.")
para("Ciri pertama adalah adanya pasangan kelas yang berdekatan secara visual. Hu dkk. (2024) mencatat bahwa "
     "penyakit daun jagung memiliki kemiripan bercak antar kelas yang tinggi. Daphal dan Koli (2024) mencatat "
     "bahwa bercak penyakit tebu memiliki variasi antar kelas yang besar tetapi variasi dalam kelas yang kecil. "
     "Penggabungan lintas komoditas menambah pasangan kelas yang mirip secara visual tetapi berasal dari "
     "spesies inang berbeda, yaitu Common_Rust_Corn terhadap Rust_Sugarcane, serta tiga kelas sehat dari tiga "
     "spesies berbeda. Ciri kedua adalah keragaman kondisi pengambilan gambar, karena citra berasal dari tiga "
     "proses pengumpulan yang berbeda. Ciri ketiga adalah jumlah sampel per kelas yang tidak berlimpah.")
para(f"Jumlah citra disamakan menjadi 129 citra per kelas agar perbedaan akurasi antar skenario tidak "
     f"tercampur dengan pengaruh ketimpangan jumlah sampel. Angka 129 adalah jumlah citra kelas terkecil, yaitu "
     f"Common Rust pada dataset jagung, sehingga penyeragaman dilakukan tanpa menggandakan citra. Total citra "
     f"berjumlah 1.161. Kesembilan kelas mencakup kelompok patogen cendawan dan virus serta kelas sehat. "
     f"Perbedaan kelompok ini menjadi dasar analisis kesalahan klasifikasi. Komposisi data disajikan pada "
     f"{nomor_berikut('Tabel')}.")
tabel("Komposisi Dataset per Kelas", ["Komoditas", "Kelas", "Kelompok Patogen", "Jumlah Citra"], [
    ["Padi", "Brown_Spot_Rice", "Cendawan", "129"],
    ["Padi", "Healthy_Rice", "Sehat", "129"],
    ["Padi", "Leaf_Blast_Rice", "Cendawan", "129"],
    ["Tebu", "Healthy_Sugarcane", "Sehat", "129"],
    ["Tebu", "Mosaic_Sugarcane", "Virus", "129"],
    ["Tebu", "Rust_Sugarcane", "Cendawan", "129"],
    ["Jagung", "Common_Rust_Corn", "Cendawan", "129"],
    ["Jagung", "Gray_Leaf_Spot_Corn", "Cendawan", "129"],
    ["Jagung", "Healthy_Corn", "Sehat", "129"],
    ["Total", "9 kelas", "3 kelompok", "1.161"],
], [2.6, 4.6, 3.5, 3.0], tengah_kolom=(3,))

judul("3.5.2 Praproses dan Augmentasi", 3)
para("Setiap citra dinormalisasi dengan nilai rata-rata dan simpangan baku ImageNet. Pada subset pelatihan, "
     "citra diubah ukurannya menjadi 256 kali 256 piksel, lalu dipotong acak menjadi 224 kali 224 piksel. "
     "Augmentasi yang diterapkan adalah pembalikan horizontal acak dengan peluang 0,5, rotasi acak sampai 15 "
     "derajat, dan color jitter dengan kecerahan, kontras, dan saturasi 0,2 serta hue 0,1. Pada subset "
     "validasi dan pengujian, citra hanya diubah ukurannya menjadi 224 kali 224 piksel tanpa augmentasi.")

judul("3.5.3 Pembagian Data Hold-out", 3)
para(f"Pembagian hold-out dilakukan secara terstratifikasi per kelas dengan proporsi 70, 15, dan 15 persen "
     f"serta seed 42, sehingga pembagiannya selalu sama ketika diulang. Subset validasi berperan memantau "
     f"pelatihan, memilih epoch terbaik, dan menjadi dasar penentuan bobot. Subset pengujian hanya dipakai pada "
     f"evaluasi akhir. Dengan 175 citra uji, satu citra setara dengan 0,57 poin persen akurasi. Hasil "
     f"pembagian disajikan pada {nomor_berikut('Tabel')}.")
tabel("Pembagian Dataset Hold-out", ["Subset", "Proporsi", "Jumlah Citra", "Peran dalam Penelitian"], [
    ["Pelatihan", "70 persen", "812", "Melatih baseline dan fine-tuning model terpangkas"],
    ["Validasi", "15 persen", "174", "Memantau pelatihan, memilih epoch terbaik, dan menentukan bobot"],
    ["Pengujian", "15 persen", "175", "Evaluasi akhir seluruh skenario, tidak dipakai pada tahap lain"],
    ["Total", "100 persen", "1.161", ""],
], [2.3, 2.3, 2.3, 6.8], tengah_kolom=(1, 2))

judul("3.5.4 Pemeriksaan Citra Duplikat", 3)
para("Setelah seminar proposal, isi setiap berkas citra diperiksa dengan sidik SHA-256. Pemeriksaan ini "
     "menemukan 25 kelompok citra yang identik byte per byte tetapi bernama berbeda, dengan total 26 salinan "
     "berlebih. Setelah salinan berlebih dibuang, tersisa 1.135 citra unik. Tidak ada citra identik yang "
     "berada di kelas berbeda.")
para("Pada pembagian hold-out, 6 dari 175 citra uji memiliki kembaran identik di subset pelatihan atau "
     "validasi, dan 3 dari 174 citra validasi memiliki kembaran di subset pelatihan. Pembagian hold-out tidak "
     "diubah karena sudah dipakai pada seluruh eksperimen hold-out. Sebagai gantinya, seluruh model hold-out "
     "dievaluasi dua kali, yaitu pada 175 citra uji dan pada 169 citra uji tanpa keenam citra tersebut. Cross "
     "validation memakai 1.135 citra unik sehingga bebas dari masalah ini.")

# ---------------- 3.6 ----------------
judul("3.6 Perancangan Sistem", 2)
para("Kontribusi metodologis penelitian ini adalah sistem penskoran multi-kriteria yang menggabungkan tiga "
     "indikator kepentingan channel menjadi satu skor sebagai dasar keputusan pemangkasan, dengan bobot yang "
     "ditentukan untuk setiap rasio pemangkasan. Subbab ini menjabarkan rancangannya.")
judul("3.6.1 Gambaran Umum Arsitektur", 3)
para(f"Gambaran umum arsitektur sistem disajikan pada {nomor_berikut('Gambar')}. Sistem terdiri atas tiga "
     f"komponen, yaitu backbone MobileNetV2 sebagai model klasifikasi dasar, inverted residual block sebagai "
     f"lokus pemangkasan, dan sistem penskoran multi-kriteria sebagai mekanisme keputusan pemangkasan.")
para("Citra masukan berukuran 224 kali 224 kali 3 diteruskan melalui konvolusi awal dan tumpukan inverted "
     "residual block. Pada setiap blok, sistem penskoran menghitung tiga indikator untuk setiap channel "
     "intermediate. Ketiga skor dinormalisasi ke selang nol sampai satu per lapisan, lalu digabungkan dengan "
     "penjumlahan berbobot. Channel dengan skor gabungan terendah dipangkas. Model kemudian direkonstruksi "
     "dengan dimensi channel baru dan dilatih ulang. Proses ini diulang untuk setiap rasio pemangkasan.")
gambar(GAMBAR / "diagram_arsitektur_sistem.png", "Gambaran Umum Arsitektur Sistem", 7.8)

judul("3.6.2 Lokus Pemangkasan pada Channel Intermediate", 3)
para("Pruning terstruktur diterapkan pada channel intermediate, yaitu channel di antara expansion layer dan "
     "projection layer di dalam inverted residual block. Pemangkasan hanya dilakukan pada 16 blok yang memiliki "
     "expansion layer, dengan total 7.104 channel intermediate. Blok pertama tidak dipangkas karena tidak "
     "memiliki expansion layer, sehingga jumlah channel depthwise-nya sama dengan jumlah channel masukan blok.")
para("Lokus ini dipilih karena dua alasan. Alasan pertama bersifat efisiensi. Channel intermediate adalah "
     "dimensi terbesar di dalam blok karena merupakan hasil ekspansi dengan faktor t, sehingga pemangkasan di "
     "titik ini paling banyak mengurangi parameter dan beban komputasi per channel yang dibuang. Alasan kedua "
     "bersifat struktural. Pemangkasan channel intermediate tidak mengubah dimensi masukan dan keluaran blok, "
     "sehingga koneksi residual tetap valid. He dan Xiao (2024) menjelaskan bahwa menjaga konsistensi "
     "dependency antar lapisan diperlukan agar percepatan inferensi terwujud pada perangkat keras standar.")
para("Ketiga indikator diukur pada titik yang berbeda di dalam blok yang sama. Norma L1 dihitung dari bobot "
     "depthwise convolution. Redundansi geometric median dihitung dari bobot expansion convolution satu kali "
     "satu. Entropi dihitung dari peta fitur keluaran depthwise convolution setelah batch normalization dan "
     "aktivasi. Expansion convolution dan depthwise convolution pada blok yang sama memiliki jumlah channel "
     "yang identik, sehingga indeks channel ke-c menunjuk objek yang sama pada ketiga indikator.")

judul("3.6.3 Indikator Pertama: Norma L1 Bobot Filter", 3)
para("Indikator pertama mengukur magnitudo absolut bobot filter sebagai gambaran kapasitas statis channel. "
     "Cheng, Zhang, dan Shi (2024) menempatkan norma L1 sebagai kriteria berbasis magnitudo yang paling banyak "
     "dipakai dalam literatur pruning. Nilainya diambil dari bobot depthwise convolution, karena pada tahap ini "
     "setiap channel intermediate memiliki tepat satu filter berukuran tiga kali tiga. Untuk channel ke-c "
     "dengan bobot filter W_c, skor dihitung sebagai berikut.")
rumus("s1(c) = ||W_c||1 = jumlah |w| untuk seluruh w pada filter channel c")
para("Indikator ini tidak memerlukan data, sehingga nilainya dihitung langsung dari model baseline.")

judul("3.6.4 Indikator Kedua: Redundansi Geometric Median Filter", 3)
para("Indikator kedua mengukur redundansi sebuah filter terhadap filter lain pada lapisan yang sama, mengikuti "
     "gagasan Filter Pruning via Geometric Median dari He dkk. (2019). Skor dihitung sebagai jumlah jarak "
     "Euclidean sebuah filter terhadap seluruh filter lain pada lapisan yang sama.")
rumus("s2(c) = jumlah ||W_c - W_j||2 untuk seluruh j selain c pada lapisan yang sama")
para("Filter dengan jumlah jarak kecil bersifat redundan dan menjadi kandidat pemangkasan. Filter dengan "
     "jumlah jarak besar bersifat unik dan dipertahankan. Nilai ini diambil dari bobot expansion convolution "
     "satu kali satu. Pada depthwise convolution, vektor bobot setiap channel hanya berdimensi sembilan "
     "sehingga jarak antar filter kurang dapat membedakan. Pada expansion convolution, vektor bobot setiap "
     "channel berdimensi sebesar jumlah channel masukan blok. Dalam bab ini indikator tersebut disebut "
     "GM-Ekspansi. Indikator ini juga tidak memerlukan data.")

judul("3.6.5 Indikator Ketiga: Entropi Shannon Peta Fitur", 3)
para("Indikator ketiga bergantung pada data dan mengukur keragaman nilai aktivasi yang dihasilkan channel "
     "saat memproses citra. Liu dkk. (2023) menunjukkan efektivitas entropi peta fitur sebagai kriteria "
     "pemangkasan filter. Nilainya dihitung dari peta fitur keluaran depthwise convolution setelah batch "
     "normalization dan aktivasi ReLU6.")
para("Himpunan kalibrasi terdiri atas 20 citra per kelas, sehingga berjumlah 180 citra. Seluruh citra "
     "kalibrasi diambil dari subset pelatihan dengan pengambilan acak yang ditetapkan oleh seed 42, dan "
     "diproses dengan transformasi evaluasi tanpa augmentasi. Untuk setiap channel c, seluruh nilai aktivasi "
     "channel tersebut dari 180 citra digabungkan menjadi satu kumpulan nilai. Kumpulan ini didiskretkan ke "
     "dalam histogram 256 bin dengan lebar seragam antara nilai terkecil dan terbesarnya, lalu dinormalisasi "
     "menjadi distribusi probabilitas P. Entropi dihitung sebagai berikut.")
rumus("s3(c) = H(P_c) = - jumlah P_c(b) x log2 P_c(b) untuk b = 1 sampai 256")
para("Sebelum dinormalisasi, setiap bin ditambah konstanta 10 pangkat minus 10 agar logaritma selalu "
     "terdefinisi. Channel dengan aktivasi yang beragam menghasilkan entropi tinggi. Channel dengan aktivasi "
     "yang terkonsentrasi, misalnya hampir selalu nol, menghasilkan entropi rendah dan menjadi kandidat "
     "pemangkasan. Rumusan ini berbeda dari rumusan pada proposal yang merata-ratakan entropi per citra. Bab "
     "ini menuliskan rumusan yang benar-benar dipakai pada seluruh eksperimen.")

judul("3.6.6 Normalisasi dan Fungsi Penskoran Gabungan", 3)
para("Ketiga indikator memiliki satuan dan rentang yang berbeda. Karena itu setiap indikator dinormalisasi ke "
     "selang nol sampai satu dengan normalisasi min-maks per lapisan. Normalisasi per lapisan membuat "
     "kepentingan channel dibandingkan dengan channel lain pada lapisan yang sama, bukan dengan seluruh "
     "jaringan. Bila semua channel pada satu lapisan memiliki skor yang sama, skor ternormalisasinya ditetapkan "
     "0,5. Fungsi penskoran gabungan dirumuskan dengan Weighted Sum Model (Fishburn, 1967) sebagai berikut.")
rumus("I(c) = w_L1(r) x s_norm_L1(c) + w_GM(r) x s_norm_GM(c) + w_Ent(r) x s_norm_H(c)")
rumus("dengan w_L1(r) + w_GM(r) + w_Ent(r) = 1 dan setiap bobot lebih besar atau sama dengan nol")
para("Karena bobot berjumlah satu dan setiap skor berada di selang nol sampai satu, I(c) juga berada di selang "
     "nol sampai satu. Skor mentah ketiga indikator tidak bergantung pada rasio pemangkasan dan dihitung sekali "
     "dari model baseline. Yang bergantung pada rasio r hanya bobotnya. Ketiga skenario kriteria tunggal dapat "
     "dinyatakan dengan rumus yang sama, yaitu dengan memberi nilai satu pada salah satu bobot dan nol pada "
     "dua bobot lainnya.")

judul("3.6.7 Penentuan Bobot per Rasio dari Akurasi Validasi", 3)
para("Bobot dihitung terpisah untuk setiap rasio pemangkasan. Masukannya adalah akurasi validasi ketiga "
     "skenario kriteria tunggal pada rasio yang sama, yang diperoleh lebih dulu melalui ablation study. Pada "
     "setiap rasio, akurasi validasi terendah di antara ketiganya dijadikan titik acuan. Selisih akurasi setiap "
     "kriteria terhadap titik acuan ditambah konstanta 0,01 agar kriteria terlemah tetap memperoleh bobot "
     "positif. Ketiga selisih kemudian dibagi dengan jumlahnya sehingga bobot berjumlah satu.")
rumus("d_k(r) = Acc_k(r) - min(Acc_L1(r), Acc_GM(r), Acc_Ent(r)) + 0,01")
rumus("w_k(r) = d_k(r) / (d_L1(r) + d_GM(r) + d_Ent(r))")
para("Akurasi dinyatakan sebagai proporsi antara nol dan satu. Kriteria yang lebih akurat pada suatu rasio "
     "memperoleh bobot lebih besar pada rasio tersebut. Bobot tidak dihaluskan antar rasio dan tidak dirata-rata "
     "antar fold. Akurasi pengujian tidak pernah dipakai untuk menentukan bobot. Pada hold-out, bobot diturunkan "
     "dari satu kali ablation study dengan seed 42 pada 174 citra validasi, lalu dipakai tetap untuk kelima seed. "
     "Pada cross validation, bobot diturunkan ulang di setiap fold dari validasi fold tersebut. Desain ablation "
     f"study disajikan pada {nomor_berikut('Tabel')}.")
tabel("Desain Ablation Study Empat Skenario", ["Skenario", "Nama", "w_L1", "w_GM", "w_Ent", "Tujuan"], [
    ["1", "L1 saja", "1", "0", "0", "Menguji kapasitas statis filter"],
    ["2", "GM-Ekspansi saja", "0", "1", "0", "Menguji redundansi antar filter"],
    ["3", "Entropi saja", "0", "0", "1", "Menguji respons channel terhadap data"],
    ["4", "Bobot per rasio", "w_L1(r)", "w_GM(r)", "w_Ent(r)", "Menguji gabungan tiga kriteria dengan bobot dari "
                                                               "akurasi validasi pada setiap rasio"],
], [1.6, 2.6, 1.5, 1.5, 1.5, 5.0], tengah_kolom=(0, 2, 3, 4))

judul("3.6.8 Penerapan Pemangkasan", 3)
para("Pemangkasan diterapkan pada tujuh rasio, yaitu 10, 20, 30, 40, 50, 60, dan 70 persen. Rentang ini "
     "ditetapkan karena tiga pertimbangan. Pertama, peringkat antar kriteria dapat berubah seiring tingkat "
     "pemangkasan (Cheng, Zhang, dan Shi, 2024), sehingga pengamatan pada satu titik tidak cukup. Kedua, "
     "langkah 10 persen membuat jarak antar titik seragam sehingga bentuk kurva dapat dibaca tanpa distorsi. "
     "Ketiga, batas atas 70 persen dipilih karena pada rasio yang lebih tinggi channel tersisa pada blok kecil "
     "menjadi sangat sedikit.")
para("Pada rasio r, setiap lapisan memangkas sejumlah channel sebesar bilangan bulat ke bawah dari r kali "
     "jumlah channel lapisan itu, dengan sekurang-kurangnya satu channel tersisa. Channel yang dipangkas adalah "
     "channel dengan skor terendah. Karena jumlah channel yang dipangkas per lapisan hanya bergantung pada "
     "rasio, semua skenario pada rasio yang sama menghasilkan arsitektur dengan ukuran tensor yang identik. "
     "Perbedaan antar skenario hanya terletak pada channel mana yang dipertahankan.")
para(f"Ketika sebuah channel intermediate dipangkas, tiga bagian dihapus bersamaan. Bagian pertama adalah "
     f"baris bobot pada expansion convolution beserta parameter batch normalization terkait. Bagian kedua "
     f"adalah filter pada depthwise convolution beserta parameter batch normalization terkait. Bagian ketiga "
     f"adalah kolom input pada projection convolution. Tensor bobot benar-benar mengecil, sehingga pengurangan "
     f"parameter dan beban komputasi terwujud tanpa pustaka komputasi khusus. Pipeline eksperimen disajikan "
     f"pada {nomor_berikut('Gambar')}.")
gambar(GAMBAR / "diagram_pipeline_pruning.png", "Diagram Alir Pipeline Eksperimen Pruning Multi-Kriteria", 9.0)

# ---------------- 3.7 ----------------
judul("3.7 Protokol Pelatihan", 2)
para("Model baseline adalah MobileNetV2 dengan bobot pretrained ImageNet. Lapisan klasifikasinya diganti "
     "dengan dropout 0,2 dan lapisan linear 1.280 ke 9 kelas. Baseline dilatih selama 30 epoch dengan optimizer "
     "Adam, learning rate 0,001, weight decay 0,0001, ukuran batch 32, dan fungsi loss cross entropy. Learning "
     "rate dikalikan 0,1 setiap 10 epoch.")
para("Model hasil pemangkasan berangkat dari baseline yang telah dilatih, lalu di-fine-tune selama 30 epoch "
     "dengan protokol yang sama tetapi learning rate 0,0001. Pada setiap pelatihan, bobot dari epoch dengan "
     "akurasi validasi tertinggi disimpan sebagai model akhir.")
para("Baseline menerima 30 epoch, sedangkan model hasil pemangkasan menerima 30 epoch tambahan. Agar "
     "perbandingan adil, penelitian ini menambahkan skenario kontrol rasio 0 persen, yaitu baseline yang "
     "di-fine-tune 30 epoch dengan protokol yang sama tanpa pemangkasan. Dengan kontrol ini, semua model yang "
     "dibandingkan menerima total 60 epoch. Kontrol rasio 0 persen menjadi acuan untuk mengukur penurunan "
     "akurasi akibat pemangkasan.")
para("Seed acak Python, NumPy, dan PyTorch di-reset di awal setiap run pelatihan. Dengan cara ini setiap run "
     "dapat direproduksi secara terpisah dan tidak bergantung pada run sebelumnya. Satu run yang dijalankan "
     "dua kali dengan seed yang sama menghasilkan bobot model yang identik.")

# ---------------- 3.8 ----------------
judul("3.8 Skenario Percobaan", 2)
para(f"Skenario percobaan disajikan pada {nomor_berikut('Tabel')}. Skenario A sampai E berasal dari proposal, "
     f"dengan skenario A dilengkapi kontrol rasio 0 persen seperti dijelaskan pada Subbab 3.7. Skenario B "
     f"sampai E diuji pada tujuh rasio dan menjadi dasar pengujian hipotesis.")
tabel("Skenario Percobaan", ["Skenario", "Konfigurasi", "Peran", "Desain Evaluasi"], [
    ["A", "Baseline MobileNetV2 tanpa pruning, 30 epoch", "Titik awal pemangkasan", "Hold-out dan CV"],
    ["A0", "Kontrol rasio 0 persen, baseline di-fine-tune 30 epoch tanpa pruning",
     "Acuan penurunan akurasi dengan total epoch setara", "Hold-out dan CV"],
    ["B", "Pruning dengan norma L1 saja", "Pembanding kriteria tunggal (H1, H2)", "Hold-out dan CV"],
    ["C", "Pruning dengan GM-Ekspansi saja", "Pembanding kriteria tunggal (H1, H2)", "Hold-out dan CV"],
    ["D", "Pruning dengan entropi saja", "Pembanding kriteria tunggal (H1, H2)", "Hold-out dan CV"],
    ["E (usulan)", "Pruning dengan bobot per rasio", "Metode yang diuji (H1, H2)", "Hold-out dan CV"],
    ["F", "Pruning dengan bobot seragam 1/3, 1/3, 1/3", "Pembanding tambahan, tidak ikut uji hipotesis",
     "Hold-out dan CV"],
    ["G", "Val-selected, kriteria tunggal dengan akurasi validasi tertinggi pada setiap rasio",
     "Pembanding tambahan, tidak ikut uji hipotesis", "Hold-out dan CV"],
], [1.8, 5.0, 4.3, 2.6], tengah_kolom=(0,))
para("Skenario F dan G ditambahkan setelah proposal untuk memisahkan dua kemungkinan penjelasan. Skenario F "
     "menguji apakah hasil skenario E cukup dicapai dengan menggabungkan ketiga kriteria tanpa bobot khusus. "
     "Skenario G menguji apakah hasil skenario E cukup dicapai dengan memilih satu kriteria terbaik dari "
     "validasi. Skenario G memakai informasi validasi yang sama dengan skenario E. Bila beberapa kriteria seri "
     "di validasi, akurasi uji skenario G adalah rata-rata akurasi uji kriteria yang seri. Pada rasio 10 persen "
     "hold-out, bobot per rasio bernilai sepertiga untuk ketiga kriteria, sehingga skenario F identik dengan "
     "skenario E. Pada cross validation, skenario F dijalankan setelah pengujian hipotesis selesai, dengan "
     "pembagian fold, baseline, skor kriteria, dan protokol pelatihan yang sama dengan skenario E. Rencana "
     "analisisnya dikunci sebelum pelatihan dimulai. Karena bobot per rasio pada cross validation diturunkan "
     "ulang di setiap fold, skenario F berbeda dari skenario E pada seluruh 35 kombinasi fold dan rasio.")

# ---------------- 3.9 ----------------
judul("3.9 Desain Evaluasi", 2)
para(f"Penelitian ini memakai dua desain evaluasi yang dirangkum pada {nomor_berikut('Tabel')}. Cross "
     f"validation lima fold menjadi evaluasi utama. Hold-out dengan lima seed menjadi evaluasi pendukung.")
tabel("Perbandingan Dua Desain Evaluasi", ["Aspek", "Hold-out Lima Seed", "Cross Validation Lima Fold"], [
    ["Peran", "Evaluasi pendukung", "Evaluasi utama"],
    ["Data", "1.161 citra (termasuk duplikat)", "1.135 citra unik"],
    ["Pembagian", "Satu pembagian tetap 812/174/175", "Lima pembagian 734/174/227"],
    ["Sumber variasi", "Seed fine-tuning 42, 123, 2024, 7, 99", "Pembagian data, seed 42 di setiap run"],
    ["Baseline", "Satu baseline untuk semua seed", "Satu baseline baru per fold dari ImageNet"],
    ["Bobot per rasio", "Satu set dari validasi seed 42", "Satu set per fold dari validasi fold"],
    ["Skenario", "A, A0, B sampai G", "A, A0, B sampai E, dan G"],
    ["Jumlah run", "Setiap skenario dan rasio dengan lima seed", "30 run per fold, 150 run"],
    ["Resolusi akurasi", "1 citra = 0,57 poin persen", "1 citra = 0,44 poin persen"],
], [3.0, 5.35, 5.35])

judul("3.9.1 Hold-out dengan Lima Seed", 3)
para("Pada hold-out, setiap skenario pada setiap rasio dilatih dengan lima seed, yaitu 42, 123, 2024, 7, dan "
     "99. Seed 7 dan 99 ditetapkan sebelum pelatihannya dimulai. Pembagian data dan 175 citra uji sama untuk "
     "kelima seed. Variasi seed hanya mengubah proses fine-tuning, yaitu urutan data, augmentasi, dan "
     "inisialisasi lapisan yang dibangun ulang saat pemangkasan. Semua skenario berangkat dari baseline yang "
     "sama dan memakai bobot per rasio yang sama untuk kelima seed.")

judul("3.9.2 Cross Validation Lima Fold", 3)
para("Cross validation ditambahkan setelah seminar proposal atas permintaan pembimbing. Tujuannya adalah "
     "menguji kestabilan hasil terhadap pembagian data. Hold-out hanya memakai satu pembagian data, sehingga "
     "tidak dapat menunjukkan apakah hasilnya bergantung pada citra yang kebetulan masuk ke subset pengujian.")
para("Cross validation memakai 1.135 citra unik dari Subbab 3.5.4. Citra dibagi dengan stratified k-fold "
     "lima fold yang diacak dengan seed 42. Pada setiap fold, satu bagian berisi 227 citra menjadi subset "
     "pengujian. Dari 908 citra sisanya, 174 citra diambil secara terstratifikasi sebagai subset validasi, "
     "sama dengan ukuran validasi hold-out. Sisanya, 734 citra, menjadi subset pelatihan. Setiap citra menjadi "
     "data uji tepat satu kali, dan tidak ada citra identik yang berada di dua subset dalam fold yang sama.")
para("Seluruh rangkaian metode diulang secara terpisah pada setiap fold. Baseline dilatih ulang dari bobot "
     "ImageNet, karena baseline hold-out pernah melihat citra yang menjadi data uji fold lain. Skor ketiga "
     "indikator dihitung dari baseline fold, dengan kalibrasi entropi dari subset pelatihan fold. Ablation "
     "study kriteria tunggal dijalankan pada ketujuh rasio. Bobot per rasio dan pilihan skenario G diturunkan "
     "dari subset validasi fold. Kontrol rasio 0 persen juga dijalankan. Setiap fold terdiri atas 30 run, "
     "yaitu 1 baseline, 1 kontrol, 21 run kriteria tunggal, dan 7 run bobot per rasio, sehingga totalnya 150 "
     "run. Seed 42 di-reset di awal setiap run. Data dan model hold-out dicocokkan dengan sidik SHA-256 di "
     "awal dan akhir setiap sesi pelatihan untuk memastikan cross validation tidak mengubahnya.")

# ---------------- 3.10 ----------------
judul("3.10 Metrik Evaluasi dan Definisi Operasional", 2)
para(f"Definisi operasional variabel disajikan pada {nomor_berikut('Tabel')}. Simpangan baku antar seed "
     f"maupun antar fold dihitung sebagai simpangan baku sampel dengan pembagi n dikurangi satu.")
tabel("Definisi Operasional Variabel", ["Jenis", "Variabel", "Definisi Operasional", "Metode Pengukuran"], [
    ["Bebas", "Kriteria pemangkasan", "Fungsi yang menentukan channel yang dipangkas",
     "L1, GM-Ekspansi, entropi, bobot per rasio, serta pembanding F dan G"],
    ["Bebas", "Rasio pemangkasan", "Persentase channel intermediate yang dibuang dari setiap blok berekspansi",
     "10, 20, 30, 40, 50, 60, dan 70 persen"],
    ["Terikat", "Akurasi", "Proporsi prediksi benar terhadap seluruh data uji", "Dihitung pada subset "
                                                                                "pengujian, dalam persen"],
    ["Terikat", "Precision, recall, F1-score", "Rata-rata tertimbang per kelas", "scikit-learn, rata-rata "
                                                                                  "tertimbang"],
    ["Terikat", "Jumlah parameter", "Total bobot yang dapat dilatih", "Jumlah elemen seluruh parameter model"],
    ["Terikat", "Ukuran model", "Memori parameter dan buffer model", "Jumlah elemen kali ukuran tipe data "
                                                                     "float32, dalam MB"],
    ["Terikat", "Beban komputasi (MACs)", "Jumlah operasi multiply-accumulate untuk satu citra 224 kali 224",
     "Dihitung dari bentuk tensor lapisan konvolusi dan linear. Batch normalization tidak dihitung karena "
     "dilebur ke konvolusi saat inferensi. FLOPs setara dua kali MACs"],
    ["Terikat", "Waktu inferensi", "Lama satu proses inferensi pada CPU", "Median dalam milidetik dengan "
                                                                          "protokol Subbab 3.10"],
    ["Kontrol", "Parameter pelatihan", "Konfigurasi pelatihan yang sama untuk semua skenario",
     "Epoch, learning rate, optimizer, scheduler, ukuran batch, dan seed disamakan"],
    ["Kontrol", "Protokol kalibrasi entropi", "Himpunan kalibrasi yang tetap", "20 citra per kelas dari subset "
                                                                               "pelatihan, transformasi "
                                                                               "evaluasi, seed 42"],
], [1.6, 2.9, 4.2, 5.0])
para("Jumlah parameter, ukuran model, dan MACs hanya bergantung pada rasio pemangkasan, karena semua skenario "
     "pada rasio yang sama menghasilkan ukuran tensor yang identik. Metrik efisiensi karena itu dilaporkan per "
     "rasio, sedangkan metrik kualitas klasifikasi dilaporkan per skenario dan per rasio.")
para("Waktu inferensi diukur dalam satu sesi terkendali setelah pelatihan selesai, pada model hold-out bobot "
     "per rasio di ketujuh rasio dan model tanpa pemangkasan. Pengukuran memakai satu thread CPU, ukuran batch "
     "satu, dan masukan 224 kali 224 piksel. Setiap model diukur dalam tiga putaran. Setiap putaran terdiri "
     "atas 30 inferensi pemanasan dan 300 inferensi terukur. Urutan model dibalik pada setiap putaran agar "
     "pengaruh suhu dan beban sistem terbagi rata. Nilai yang dilaporkan adalah median dan rentang "
     "antarkuartil dari gabungan ketiga putaran. Waktu inferensi yang tercatat selama run pelatihan tidak "
     "dipakai karena kondisinya tidak terkendali.")

# ---------------- 3.11 ----------------
judul("3.11 Analisis Data dan Pengujian Hipotesis", 2)
para("Data hasil eksperimen dianalisis dengan statistik deskriptif dan komparatif. Analisis terdiri atas uji "
     "hipotesis utama, analisis pelengkap, dan analisis lanjutan. Uji hipotesis memakai empat skenario, yaitu "
     "B, C, D, dan E. Skenario A0, F, dan G dilaporkan sebagai pembanding dan tidak ikut diperingkat.")

judul("3.11.1 Uji Hipotesis Utama", 3)
para(f"Uji hipotesis utama memakai kriteria keberhasilan pada proposal yang telah disetujui komisi "
     f"pembimbing. Kriteria tersebut disajikan kembali pada {nomor_berikut('Tabel')}. Uji ini diterapkan pada "
     f"cross validation sebagai evaluasi utama dan pada hold-out sebagai evaluasi pendukung. Pada cross "
     f"validation, satuan ulangannya adalah fold. Pada hold-out, satuan ulangannya adalah seed.")
tabel("Kriteria Keberhasilan Pengujian Hipotesis", ["Hipotesis", "Ukuran yang Digunakan", "Kriteria Diterima"], [
    ["H1", "Selisih akurasi skenario E terhadap kriteria tunggal terbaik pada rasio yang sama, dibandingkan "
           "dengan simpangan baku akurasi antar seed",
     "Pada sekurang-kurangnya lima dari tujuh rasio pemangkasan, selisih akurasi berada di dalam batas "
     "simpangan baku antar seed sehingga tidak dapat ditafsirkan sebagai perbedaan nyata"],
    ["H2", "Simpangan baku akurasi sepanjang tujuh rasio dan akurasi terburuk yang dicapai",
     "Simpangan baku akurasi skenario E paling kecil di antara keempat skenario, disertai akurasi terburuk "
     "yang tidak lebih rendah dari akurasi terburuk skenario kriteria tunggal mana pun"],
], [1.8, 5.6, 6.3], tengah_kolom=(0,))
para("Kriteria pada tabel di atas ditulis sama persis dengan proposal. Pada proposal, ulangan yang dimaksud "
     "adalah seed. Karena cross validation ditambahkan setelah proposal, simpangan baku antar seed pada cross "
     "validation dibaca sebagai simpangan baku antar fold. Proposal juga belum merinci beberapa hal teknis. "
     "Rincian berikut ditetapkan dan dicatat sebelum hasil uji utama dihitung.")
para("Untuk H1, kriteria tunggal terbaik pada rasio r adalah kriteria dengan rata-rata akurasi uji tertinggi "
     "di antara skenario B, C, dan D. Selisih adalah rata-rata akurasi skenario E dikurangi rata-rata akurasi "
     "kriteria terbaik. Batas utama adalah simpangan baku gabungan, yaitu akar dari jumlah kuadrat simpangan "
     "baku skenario E dan simpangan baku kriteria terbaik. Batas pelengkap adalah simpangan baku dari selisih "
     "berpasangan per ulangan. Selisih dinyatakan di dalam batas bila nilai mutlaknya lebih kecil atau sama "
     "dengan batas. Selisih di luar batas ke arah mana pun dihitung tidak di dalam batas. Bila dua kriteria seri "
     "sebagai yang terbaik, dipakai kriteria yang menghasilkan batas terkecil.")
rumus("batas utama(r) = akar( s_E(r)^2 + s_terbaik(r)^2 )")
para("Untuk H2, kurva setiap skenario adalah rata-rata akurasi uji pada ketujuh rasio. Syarat pertama adalah "
     "simpangan baku ketujuh titik kurva skenario E paling kecil di antara keempat skenario. Bila sama dengan "
     "yang terkecil setelah dibulatkan ke empat desimal, syarat ini dinyatakan tidak terpenuhi. Syarat kedua "
     "adalah titik terendah kurva skenario E tidak lebih rendah dari titik terendah kurva setiap kriteria "
     "tunggal. H2 diterima bila kedua syarat terpenuhi.")

judul("3.11.2 Analisis Pelengkap", 3)
para("Analisis pelengkap mengikuti rencana pelaporan cross validation yang ditetapkan pada 17 Oktober 2026, "
     "sebelum fold keempat dan kelima selesai. Rencana ini memuat dua ukuran yang mendekati maksud kedua "
     "hipotesis. Ukuran pertama menilai apakah skenario E pernah menjadi yang terburuk di antara keempat "
     "skenario pada rata-rata fold. Seri dengan yang terburuk dihitung sebagai terburuk. Ukuran kedua menilai "
     "apakah kemiringan kurva skenario E paling landai. Kemiringan adalah koefisien regresi linear akurasi uji "
     "terhadap rasio 10 sampai 70 persen. Seri setelah pembulatan empat desimal dihitung tidak terpenuhi.")
para("Rencana tersebut juga menetapkan metrik yang dilaporkan. Metrik itu adalah akurasi uji per fold, rata-rata "
     "dan simpangan baku lintas fold, peringkat setiap skenario per rasio, rata-rata akurasi 10 sampai 70 persen, "
     "dan penurunan terburuk. Penurunan terburuk adalah akurasi kontrol rasio 0 persen dikurangi akurasi uji "
     "terendah di rasio 10 sampai 70 persen. Nilai utamanya dihitung dari kurva rata-rata fold, dan nilai per "
     "fold dilaporkan sebagai pelengkap. Rencana itu juga memuat selisih berpasangan per fold antara skenario E "
     "dan setiap pembanding, dengan GM-Ekspansi sebagai pembanding utama, serta tabel bobot per rasio per fold. "
     "Selisih terhadap skenario G dan kontrol rasio 0 persen bersifat deskriptif. Sebagai tambahan deskriptif, "
     "dihitung pula jumlah sel fold dan rasio tempat skenario E menjadi yang terburuk.")
para("Analisis di luar daftar tersebut diberi label eksploratori dan tidak dipakai untuk menilai hipotesis. "
     "Salah satunya adalah selisih kemiringan yang dikalikan 60, yaitu lebar rentang 10 sampai 70 persen, agar "
     "dapat dibaca dalam poin persen dan dibandingkan dengan ambang 2 poin persen.")

judul("3.11.3 Ambang Perbedaan Bermakna", 3)
para("Selisih akurasi di bawah 2 poin persen tidak diklaim sebagai keunggulan atau kekalahan. Ambang ini "
     "ditetapkan dengan mempertimbangkan resolusi data uji, yaitu 0,57 poin persen per citra pada hold-out dan "
     "0,44 poin persen per citra pada cross validation, serta variasi akibat pelatihan ulang. Jumlah ulangan "
     "pada kedua desain adalah lima, sehingga uji signifikansi statistik tidak dijadikan dasar keputusan. "
     "Pada hold-out, nilai p uji t berpasangan hanya disertakan sebagai informasi.")

judul("3.11.4 Analisis Lanjutan", 3)
para("Analisis lanjutan terdiri atas dua bagian. Bagian pertama adalah analisis confusion matrix untuk "
     "mengenali pola kesalahan klasifikasi, khususnya pada pasangan kelas yang mirip secara visual, kesalahan "
     "lintas komoditas, dan kesalahan lintas kelompok patogen. Bagian kedua adalah penentuan rasio pemangkasan "
     "yang layak dijadikan titik operasi, berdasarkan keseimbangan antara akurasi yang dipertahankan dan "
     "efisiensi yang diperoleh.")

# ---------------- simpan ----------------
OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(str(OUT))
print(f"[SELESAI] {OUT} | tabel {no_tabel[0]} | gambar {no_gambar[0]}")
