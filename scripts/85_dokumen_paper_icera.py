"""
85_dokumen_paper_icera.py - Draf paper ICERA 2027 dalam Word (dan PDF lewat Word) dengan
tata letak IEEE conference A4 dua kolom. Sumber isi SATU-SATUNYA adalah
outputs/figures_paper/icera2027_pruning.tex, jadi docx dan LaTeX selalu sama isinya.
Laptop tidak punya LaTeX, sehingga draf ini dipakai untuk membaca dan bimbingan. Naskah
yang dikirim ke ICERA tetap hasil kompilasi .tex (Overleaf).

Prasyarat: jalankan skrip 84 dulu (diagram metode dan gambar persamaan).
Jalankan dengan venv_dok/ (python-docx, PyMuPDF), Word terpasang untuk ekspor PDF:
    venv_dok/Scripts/python.exe -u scripts/85_dokumen_paper_icera.py > logs/85_dokumen_paper_icera.log 2>&1
Hasil: outputs/figures_paper/icera2027_pruning_draft.docx dan .pdf

Mode --id (2026-11-26): versi bahasa Indonesia untuk bimbingan dari icera2027_pruning_id.tex
(jalankan skrip 84 --id dulu). Hasil: icera2027_pruning_draft_id.docx dan .pdf.
    venv_dok/Scripts/python.exe -u scripts/85_dokumen_paper_icera.py --id > logs/85_dokumen_paper_icera_id.log 2>&1
"""

import os
import re
import sys
import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Pt, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = ROOT / "outputs" / "figures_paper"
ID = "--id" in sys.argv
SUF = "_id" if ID else ""
TEX = DIR / f"icera2027_pruning{SUF}.tex"
EQ_DIR = DIR / f"docx_eq{SUF}"
OUT_DOCX = DIR / f"icera2027_pruning_draft{SUF}.docx"
OUT_PDF = DIR / f"icera2027_pruning_draft{SUF}.pdf"
TEKS = ({"tabel": "TABEL", "gambar": "Gambar", "abstrak": "Abstrak", "kunci": "Kata Kunci",
         "terima_kasih": "Ucapan Terima Kasih", "pustaka": "Daftar Pustaka"} if ID else
        {"tabel": "TABLE", "gambar": "Fig.", "abstrak": "Abstract", "kunci": "Index Terms",
         "terima_kasih": "Acknowledgment", "pustaka": "References"})
FONT = "Times New Roman"
KOLOM_MM = 86
ROMAWI = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
EQ_DPI = 600

SIMBOL = {"times": "×", "pm": "±", "in": "∈", "dots": "…", "lfloor": "⌊", "rfloor": "⌋",
          "varepsilon": "ε", "theta": "θ", "circ": "°", "lVert": "‖", "rVert": "‖", "{": "{", "}": "}",
          ",": "\u2009", "quad": "\u2003", "qquad": "\u2003\u2003", "sum": "Σ", "infty": "∞"}
TEGAK = {"cos", "min", "max", "log"}


# ---------------------------------------------------------------- utilitas teks
def tutup(s, i):
    """indeks '}' yang menutup '{' di s[i]"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            d += 1
        elif s[j] == "}":
            d -= 1
            if d == 0:
                return j
    raise ValueError(f"kurung tidak seimbang: {s[i:i+60]}")


def ambil(s, i):
    while i < len(s) and s[i] in " \n":
        i += 1
    if i >= len(s) or s[i] != "{":
        return None, i
    j = tutup(s, i)
    return s[i + 1:j], j + 1


class Ctx:
    def __init__(self, cite, ref):
        self.cite, self.ref, self.footnotes = cite, ref, []


def fmt_cite(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)


def math_runs(m, f, tegak=False):
    r, i = [], 0
    while i < len(m):
        c = m[i]
        if c == "\\":
            k = re.match(r"\\([A-Za-z]+|.)", m[i:]).group(1)
            i += len(k) + 1
            if k in ("mathbf", "mathrm", "text", "tilde", "sqrt"):
                isi, i = ambil(m, i)
                if k == "mathbf":
                    r += math_runs(isi, f | {"b"}, True)
                elif k in ("mathrm", "text"):
                    r += math_runs(isi, f, True)
                elif k == "tilde":
                    sub = math_runs(isi, f, tegak)
                    sub[-1] = (sub[-1][0] + "\u0303", sub[-1][1])
                    r += sub
                else:
                    r += [("√(", f)] + math_runs(isi, f, tegak) + [(")", f)]
            elif k in TEGAK:
                r.append((k, f))
            elif k in SIMBOL:
                r.append((SIMBOL[k], f))
        elif c in "_^":
            i += 1
            tag = "sub" if c == "_" else "sup"
            if m[i:i + 5] == "\\circ":
                r.append(("°", f)); i += 5; continue
            if m[i] == "{":
                isi, i = ambil(m, i)
            elif m[i] == "\\":
                k = re.match(r"\\([A-Za-z]+)", m[i:]).group(1); isi = "\\" + k; i += len(k) + 1
            else:
                isi = m[i]; i += 1
            r += math_runs(isi, f | {tag}, tegak or len(re.sub(r"[^A-Za-z]", "", isi)) > 1)
        elif c == "{":
            isi, i = ambil(m, i)
            r += math_runs(isi, f, tegak)
        elif c.isalpha():
            r.append((c, f if tegak else f | {"i"})); i += 1
        elif c == "-":
            r.append(("−", f)); i += 1
        elif c in " \n":
            i += 1
        else:
            r.append((c, f)); i += 1
    return r


def text_runs(s, ctx, f=frozenset()):
    r, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            mm = re.match(r"\\([A-Za-z]+|.)", s[i:])
            k = mm.group(1); i += len(k) + 1
            if k in ("textit", "emph", "textbf", "textsc", "texttt"):
                isi, i = ambil(s, i)
                tag = {"textit": "i", "emph": "i", "textbf": "b", "textsc": "sc", "texttt": "tt"}[k]
                r += text_runs(isi, ctx, f | {tag})
            elif k == "cite":
                isi, i = ambil(s, i)
                r.append((fmt_cite([ctx.cite[x.strip()] for x in isi.split(",")]), f))
            elif k == "ref":
                isi, i = ambil(s, i)
                r.append((str(ctx.ref.get(isi, "??")), f))
            elif k == "url":
                isi, i = ambil(s, i)
                r.append((isi, f))
            elif k == "footnote":
                isi, i = ambil(s, i)
                ctx.footnotes.append(isi)
                r.append((str(len(ctx.footnotes)), f | {"sup"}))
            elif k == "LaTeX":
                r.append(("LaTeX", f))
                if s[i:i + 2] == "{}":
                    i += 2
            elif k in ("%", "&", "_", "#"):
                r.append((k, f))
            elif k == ",":
                r.append(("\u2009", f))
            elif k == "\\":
                r.append((" ", f))
            # perintah lain (ukuran huruf, label) diabaikan
            elif k == "label":
                _, i = ambil(s, i)
        elif c == "$":
            j = s.index("$", i + 1)
            r += math_runs(s[i + 1:j], f)
            i = j + 1
        elif c == "{":
            isi, i = ambil(s, i)
            r += text_runs(isi, ctx, f)
        elif c == "~":
            r.append(("\u00a0", f)); i += 1
        elif s.startswith("``", i):
            r.append(("“", f)); i += 2
        elif s.startswith("''", i):
            r.append(("”", f)); i += 2
        elif s.startswith("--", i):
            r.append(("–", f)); i += 2
        elif c in " \n\t":
            if not (r and r[-1][0].endswith(" ")):
                r.append((" ", f))
            while i < len(s) and s[i] in " \n\t":
                i += 1
        else:
            r.append((c, f)); i += 1
    return r


def gabung(runs):
    out = []
    for t, f in runs:
        if out and out[-1][1] == f:
            out[-1] = (out[-1][0] + t, f)
        else:
            out.append((t, f))
    return out


# ---------------------------------------------------------------- utilitas docx
def tulis(p, runs, ukuran=10, tebal=False, miring=False, sc=False):
    for t, f in gabung(runs):
        if not t:
            continue
        run = p.add_run(t)
        run.font.name = FONT
        run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        run.font.size = Pt(ukuran)
        run.bold = tebal or "b" in f
        run.italic = miring or "i" in f
        run.font.small_caps = sc or "sc" in f
        if "sub" in f:
            run.font.subscript = True
        if "sup" in f:
            run.font.superscript = True
    return p


def paragraf(doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, before=0, after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Mm(3.6) if indent else Mm(0)
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = 1.0
    return p


def kolom(section, n):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(4.22 / 25.4 * 1440)))
    sp.append(cols)


def atur_halaman(section):
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin, section.bottom_margin = Mm(19), Mm(43)
    section.left_margin = section.right_margin = Mm(14.32)


def border_sel(cell, sisi, ukuran):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    e = OxmlElement(f"w:{sisi}")
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(ukuran)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
    b.append(e)


def multicolumn(x):
    """(n, spec, konten) bila x diawali \\multicolumn, selain itu None"""
    if not x.startswith("\\multicolumn"):
        return None
    n, i = ambil(x, len("\\multicolumn"))
    spec, i = ambil(x, i)
    konten, _ = ambil(x, i)
    return int(n), spec, konten


def polos(runs):
    return "".join(t for t, _ in runs)


def pisah_sel(row):
    sel, d, cur = [], 0, ""
    for ch in row:
        if ch == "{":
            d += 1
        elif ch == "}":
            d -= 1
        if ch == "&" and d == 0:
            sel.append(cur); cur = ""
        else:
            cur += ch
    sel.append(cur)
    return [x.strip() for x in sel]


# ---------------------------------------------------------------- blok float
def tabel(doc, blok, ctx, nomor, lebar_penuh, lebar_mm=None, springer=False):
    """springer=True (skrip 87): judul 'Table n' tebal + caption biasa rata kiri, huruf 9/8 pt"""
    cap = re.search(r"\\caption\{", blok)
    caption, _ = ambil(blok, cap.end() - 1)
    if springer:
        ukuran = 8 if "\\footnotesize" in blok else 9
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=8, after=3)
        p.paragraph_format.keep_with_next = True
        tulis(p, [(f"Table {nomor} ", frozenset({"b"}))] + text_runs(caption, ctx), 9)
    else:
        ukuran = 8 if "\\footnotesize" in blok else 7
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, before=6)
        p.paragraph_format.keep_with_next = True
        tulis(p, [(f"{TEKS['tabel']} {nomor}", frozenset())], 8)
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, after=3)
        p.paragraph_format.keep_with_next = True
        tulis(p, text_runs(caption, ctx), 8, sc=True)

    m = re.search(r"\\begin\{tabular\}\{", blok)
    spec, i = ambil(blok, m.end() - 1)
    isi = blok[i:blok.index("\\end{tabular}")]
    align = [ch for ch in re.sub(r"@\{\}", "", spec) if ch in "lcr"]
    ncol = len(align)
    baris, catatan, garis_atas, sesudah_bottom = [], [], None, False
    for chunk in isi.split("\\\\"):
        c = chunk.strip()
        aturan = []
        while True:
            mm = re.match(r"\\(toprule|midrule|bottomrule)\s*", c)
            if not mm:
                break
            aturan.append(mm.group(1)); c = c[mm.end():].strip()
        for a in aturan:
            if a == "bottomrule":
                sesudah_bottom = True
                if baris:
                    baris[-1]["bawah"] = 12
            else:
                garis_atas = 12 if a == "toprule" else 6
        if not c:
            continue
        if sesudah_bottom:
            mc = multicolumn(c)
            catatan.append(mc[2] if mc else c)
            continue
        sel = []
        for x in pisah_sel(c):
            mc = multicolumn(x)
            if mc:
                sel.append((mc[2], mc[0], "l" if "l" in mc[1] else "c"))
            else:
                sel.append((x, 1, None))
        baris.append({"sel": sel, "atas": garis_atas, "bawah": None}); garis_atas = None

    # lebar kolom sebanding panjang teks terpanjang (sel tanpa gabungan), total = lebar kolom halaman
    panjang = [4] * ncol
    for b in baris:
        ci = 0
        for konten, span, _ in b["sel"]:
            if span == 1:
                panjang[ci] = max(panjang[ci], len(polos(text_runs(konten, Ctx(ctx.cite, ctx.ref)))))
            ci += span
    total_mm = lebar_mm or (181 if lebar_penuh else KOLOM_MM)
    lebar = [Mm(total_mm * (p + 2) / sum(q + 2 for q in panjang)) for p in panjang]

    t = doc.add_table(rows=len(baris), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    mar = OxmlElement("w:tblCellMar")  # jarak sel kecil, mirip tabcolsep LaTeX
    for sisi in ("left", "right"):
        e = OxmlElement(f"w:{sisi}"); e.set(qn("w:w"), "57"); e.set(qn("w:type"), "dxa"); mar.append(e)
    t._tbl.tblPr.append(mar)
    for ri, b in enumerate(baris):
        t.rows[ri]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for ci in range(ncol):
            t.cell(ri, ci).width = lebar[ci]
        ci = 0
        for konten, span, al in b["sel"]:
            cell = t.cell(ri, ci)
            if span > 1:
                cell = cell.merge(t.cell(ri, ci + span - 1))
            konten = re.sub(r"\\(scriptsize|footnotesize|small)\s*", "", konten)
            cp = cell.paragraphs[0]
            cp.paragraph_format.alignment = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER,
                                             "r": WD_ALIGN_PARAGRAPH.RIGHT}[al or align[ci]]
            cp.paragraph_format.space_before = cp.paragraph_format.space_after = Pt(0.5)
            cp.paragraph_format.first_line_indent = Mm(0)
            cp.paragraph_format.keep_with_next = ri < len(baris) - 1
            tulis(cp, text_runs(konten, ctx), ukuran)
            ci += span
        for cell in t.rows[ri].cells:
            if b["atas"]:
                border_sel(cell, "top", b["atas"])
            if b["bawah"]:
                border_sel(cell, "bottom", b["bawah"])
    for cell in t.rows[0].cells:
        border_sel(cell, "top", 12)
    for c in catatan:
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False)
        tulis(p, text_runs(re.sub(r"\\(scriptsize|footnotesize)\s*", "", c), ctx), 7)
    paragraf(doc, indent=False, after=2)


def gambar(doc, blok, ctx, nomor, lebar_mm=None, springer=False):
    if "tikzpicture" in blok:
        berkas = DIR / "fig_icera_method.png"
    else:
        berkas = DIR / re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", blok).group(1)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, before=6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(berkas), width=Mm(lebar_mm or KOLOM_MM))
    cap = re.search(r"\\caption\{", blok)
    caption, _ = ambil(blok, cap.end() - 1)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, False, before=2, after=6)
    if springer:
        tulis(p, [(f"Fig. {nomor} ", frozenset({"b"}))] + text_runs(caption, ctx), 9)
    else:
        tulis(p, [(f"{TEKS['gambar']} {nomor}. ", frozenset())] + text_runs(caption, ctx), 8)


def persamaan(doc, nomor, lebar_mm=None, eq_dir=None, ukuran=10):
    berkas = (eq_dir or EQ_DIR) / f"eq{nomor}.png"
    w_px = int.from_bytes(berkas.read_bytes()[16:20], "big")  # lebar dari header IHDR PNG
    t = doc.add_table(rows=1, cols=2)
    t.autofit = False
    lebar = [Mm((lebar_mm or KOLOM_MM) - 9), Mm(9)]
    for c, w in zip(t.rows[0].cells, lebar):
        c.width = w
    p0 = t.cell(0, 0).paragraphs[0]
    p0.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = p0.paragraph_format.space_after = Pt(2)
    p0.add_run().add_picture(str(berkas), width=Mm(w_px / EQ_DPI * 25.4))
    p1 = t.cell(0, 1).paragraphs[0]
    p1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    tulis(p1, [(f"({nomor})", frozenset())], ukuran)
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    for c in t.rows[0].cells:
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


# ---------------------------------------------------------------- utama
def main():
    tex = TEX.read_text(encoding="utf-8")
    tex_tanpa_komentar = "\n".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))

    bib = tex_tanpa_komentar[tex_tanpa_komentar.index("\\begin{thebibliography}"):tex_tanpa_komentar.index("\\end{thebibliography}")]
    entri = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\Z)", bib, flags=re.S)
    cite = {k: n for n, (k, _) in enumerate(entri, 1)}

    mulai_body = tex_tanpa_komentar.index("\\section{", tex_tanpa_komentar.index("\\end{IEEEkeywords}"))
    akhir_body = tex_tanpa_komentar.index("\\section*{")
    body = tex_tanpa_komentar[mulai_body:akhir_body]
    ref, nf, nt = {}, 0, 0
    for mm in re.finditer(r"\\begin\{(figure|table)\*?\}(.*?)\\end\{\1\*?\}", body, flags=re.S):
        lab = re.search(r"\\label\{([^}]*)\}", mm.group(2)).group(1)
        if mm.group(1) == "figure":
            nf += 1; ref[lab] = nf
        else:
            nt += 1; ref[lab] = ROMAWI[nt - 1]
    # urutan rujukan pertama harus sama dengan urutan nomor
    urut_ref = []
    for x in re.findall(r"\\ref\{([^}]*)\}", body):
        if x in ref and x not in urut_ref:
            urut_ref.append(x)
    for jenis in ("fig:", "tab:"):
        a = [x for x in urut_ref if x.startswith(jenis)]
        b = sorted(a, key=lambda x: (ROMAWI.index(ref[x]) if jenis == "tab:" else ref[x]))
        assert a == b, f"urutan rujukan {jenis} tidak sama dengan urutan nomor: {a}"
    ctx = Ctx(cite, ref)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    sec = doc.sections[0]
    atur_halaman(sec)
    kolom(sec, 1)

    judul, _ = ambil(tex, tex.index("\\title{") + 6)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, after=10)
    tulis(p, text_runs(judul, ctx), 24)
    penulis = re.findall(r"\\IEEEauthorblockN\{([^}]*)\}\s*\\IEEEauthorblockA\{(.*?)\}\s*(?=\\and|\}\s*\\maketitle)",
                         tex, flags=re.S)
    t = doc.add_table(rows=1, cols=len(penulis))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, (nama, afil) in zip(t.rows[0].cells, penulis):
        cp = c.paragraphs[0]
        cp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tulis(cp, [(nama, frozenset())], 11)
        for baris in afil.split("\\\\"):
            baris = baris.strip()
            if baris:
                q = c.add_paragraph(); q.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                q.paragraph_format.space_after = Pt(0)
                tulis(q, text_runs(baris, ctx), 9)
    paragraf(doc, indent=False, after=6)

    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    atur_halaman(sec2)
    kolom(sec2, 2)

    abs_ = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")].strip()
    p = paragraf(doc, indent=True, after=4)
    tulis(p, [(TEKS["abstrak"], frozenset({"i"})), ("—", frozenset())], 9, tebal=True)
    tulis(p, text_runs(abs_, ctx), 9, tebal=True)
    kw = tex[tex.index("\\begin{IEEEkeywords}") + 20:tex.index("\\end{IEEEkeywords}")].strip()
    p = paragraf(doc, indent=True, after=6)
    tulis(p, [(TEKS["kunci"], frozenset({"i"})), ("—", frozenset())], 9, tebal=True)
    tulis(p, text_runs(kw, ctx), 9, tebal=True)

    lines = body.splitlines()
    buf, lanjut, nsec, nsub, neq, nfig, ntab = [], False, 0, 0, 0, 0, 0

    def flush():
        nonlocal buf
        teks = " ".join(x.strip() for x in buf).strip()
        if teks:
            p = paragraf(doc, indent=not lanjut)
            mulai = len(ctx.footnotes)
            tulis(p, text_runs(teks, ctx))
            for k in range(mulai, len(ctx.footnotes)):
                q = paragraf(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, False, before=2, after=2)
                tulis(q, [(str(k + 1), frozenset({"sup"})), (" ", frozenset())] + text_runs(ctx.footnotes[k], ctx), 8)
        buf = []

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("\\section{"):
            flush(); lanjut = False
            nsec += 1; nsub = 0
            isi, _ = ambil(s, s.index("{"))
            p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, before=8, after=4)
            p.paragraph_format.keep_with_next = True  # judul tidak tertinggal di dasar halaman
            tulis(p, [(f"{ROMAWI[nsec - 1]}. {isi}", frozenset())], 10, sc=True)
        elif s.startswith("\\subsection{"):
            flush(); lanjut = False
            nsub += 1
            isi, _ = ambil(s, s.index("{"))
            p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=6, after=3)
            p.paragraph_format.keep_with_next = True
            tulis(p, [(f"{chr(64 + nsub)}. ", frozenset())] + text_runs(isi, ctx), 10, miring=True)
        elif s.startswith("\\label{"):
            pass
        elif re.match(r"\\begin\{(figure|table)\*?\}", s):
            flush()
            jenis = re.match(r"\\begin\{(figure|table)(\*?)\}", s)
            akhir = f"\\end{{{jenis.group(1)}{jenis.group(2)}}}"
            j = i
            while akhir not in lines[j]:
                j += 1
            blok = "\n".join(lines[i:j + 1])
            if jenis.group(1) == "figure":
                nfig += 1
                gambar(doc, blok, ctx, nfig)
            else:
                ntab += 1
                if jenis.group(2):
                    s1 = doc.add_section(WD_SECTION.CONTINUOUS); atur_halaman(s1); kolom(s1, 1)
                    tabel(doc, blok, ctx, ROMAWI[ntab - 1], True)
                    s2 = doc.add_section(WD_SECTION.CONTINUOUS); atur_halaman(s2); kolom(s2, 2)
                else:
                    tabel(doc, blok, ctx, ROMAWI[ntab - 1], False)
            i = j
        elif s.startswith("\\begin{equation}"):
            flush()
            j = i
            while "\\end{equation}" not in lines[j]:
                j += 1
            neq += 1
            persamaan(doc, neq)
            lanjut = True
            i = j
        elif s == "":
            flush(); lanjut = False
        else:
            buf.append(s)
        i += 1
    flush()

    _, awal_ack = ambil(tex_tanpa_komentar, akhir_body + len("\\section*"))
    ack = tex_tanpa_komentar[awal_ack:tex_tanpa_komentar.index("\\begin{thebibliography}")].strip()
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, before=8, after=4)
    tulis(p, [(TEKS["terima_kasih"], frozenset())], 10, sc=True)
    p = paragraf(doc)
    tulis(p, text_runs(ack, ctx))

    p = paragraf(doc, WD_ALIGN_PARAGRAPH.CENTER, False, before=8, after=4)
    tulis(p, [(TEKS["pustaka"], frozenset())], 10, sc=True)
    for n, (k, isi) in enumerate(entri, 1):
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, False, after=1)
        p.paragraph_format.left_indent = Mm(6)
        p.paragraph_format.first_line_indent = Mm(-6)
        p.paragraph_format.tab_stops.add_tab_stop(Mm(6))
        tulis(p, [(f"[{n}]\t", frozenset())] + text_runs(isi.strip(), ctx), 8)

    doc.save(OUT_DOCX)
    print(f"[DOCX] {OUT_DOCX}")
    print(f"  bagian {nsec}, gambar {nfig}, tabel {ntab}, persamaan {neq}, referensi {len(entri)}, catatan kaki {len(ctx.footnotes)}")
    assert neq == len(list(EQ_DIR.glob("eq*.png"))), "jumlah persamaan tidak sama dengan gambar skrip 84"
    dikutip = set(int(x) for x in re.findall(r"\d+", " ".join(
        fmt_cite([cite[k.strip()] for k in grp.split(",")]) for grp in re.findall(r"\\cite\{([^}]*)\}", tex))))
    assert dikutip == set(range(1, len(entri) + 1)), "ada referensi yang tidak dikutip"

    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{OUT_DOCX}'); $d.ExportAsFixedFormat('{OUT_PDF}', 17); "
          f"$n = $d.ComputeStatistics(2); $d.Close($false); $w.Quit(); Write-Output \"halaman_word=$n\"")
    hasil = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(hasil.stdout.strip(), hasil.stderr.strip()[:500])
    import pymupdf
    with pymupdf.open(OUT_PDF) as pdf:
        print(f"[PDF] {OUT_PDF} | {pdf.page_count} halaman")


if __name__ == "__main__":
    main()
