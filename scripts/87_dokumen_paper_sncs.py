"""
87_dokumen_paper_sncs.py - Draf Word (dan PDF lewat Word) naskah SN Computer Science dengan tata letak
satu kolom mirip template Springer Nature. Sumber isi SATU-SATUNYA: outputs/figures_paper/sncs_pruning.tex
(template sn-jnl). Fungsi teks, tabel, gambar, dan persamaan dipakai ulang dari skrip 85.
Laptop tidak punya LaTeX, jadi draf ini untuk dibaca dan bimbingan. Naskah yang dikirim tetap hasil
kompilasi .tex (Overleaf, template Springer Nature).

Prasyarat: skrip 84 --sncs (gambar persamaan) dan skrip 86 (gambar per fold).
Jalankan dengan venv_dok/:
    venv_dok/Scripts/python.exe -u scripts/87_dokumen_paper_sncs.py > logs/87_dokumen_paper_sncs.log 2>&1
Hasil: outputs/figures_paper/sncs_pruning_draft.docx dan .pdf
"""

import re
import subprocess
import importlib.util
from pathlib import Path

from docx import Document
from docx.shared import Pt, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dok85", HERE / "85_dokumen_paper_icera.py")
d85 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d85)
ambil, text_runs, tulis, Ctx, fmt_cite = d85.ambil, d85.text_runs, d85.tulis, d85.Ctx, d85.fmt_cite

DIR = d85.DIR
TEX = DIR / "sncs_pruning.tex"
EQ_DIR = DIR / "docx_eq_sncs"
OUT_DOCX = DIR / "sncs_pruning_draft.docx"
OUT_PDF = DIR / "sncs_pruning_draft.pdf"
LEBAR = 160  # mm, lebar teks A4 dengan margin 25 mm
FONT = d85.FONT
UK = 11  # ukuran teks badan


def paragraf(doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, before=0, after=3):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Mm(5) if indent else Mm(0)
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = 1.1
    return p


def main():
    tex = TEX.read_text(encoding="utf-8")
    tex = "\n".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))

    bib = tex[tex.index("\\begin{thebibliography}"):tex.index("\\end{thebibliography}")]
    entri = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\Z)", bib, flags=re.S)
    cite = {k: n for n, (k, _) in enumerate(entri, 1)}

    body = tex[tex.index("\\section{Introduction}"):tex.index("\\backmatter")]
    # nomor bab, subbab, tabel, gambar untuk \ref
    ref, ns, nt, nf = {}, 0, 0, 0
    for mm in re.finditer(r"\\section\{[^}]*\}\\label\{([^}]*)\}|\\section\{|\\begin\{(figure|table)\}(.*?)\\end\{\2\}",
                          body, flags=re.S):
        if mm.group(0).startswith("\\section"):
            ns += 1
            if mm.group(1):
                ref[mm.group(1)] = str(ns)
        else:
            lab = re.search(r"\\label\{([^}]*)\}", mm.group(3)).group(1)
            if mm.group(2) == "figure":
                nf += 1; ref[lab] = nf
            else:
                nt += 1; ref[lab] = nt
    ctx = Ctx(cite, ref)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(UK)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Mm(25)

    # judul, penulis, afiliasi
    judul, _ = ambil(tex, re.search(r"\\title(\[[^\]]*\])?\{", tex).end() - 1)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=10)
    tulis(p, text_runs(judul, ctx), 17, tebal=True)
    penulis = re.findall(r"\\author(\*?)\[(\d+)\]\{\\fnm\{([^}]*)\} \\sur\{([^}]*)\}\}\\email\{([^}]*)\}", tex)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=4)
    for i, (bintang, af, fn, sn, _) in enumerate(penulis):
        if i:
            tulis(p, [(" \u00b7 ", frozenset())], 12)
        tulis(p, [(f"{fn} {sn}", frozenset()), (af + ("*" if bintang else ""), frozenset({"sup"}))], 12)
    for af in re.findall(r"\\affil\*?\[(\d+)\]\{(.*?)\}\s*\n", tex):
        teks = re.sub(r"\\(orgdiv|orgname|city|country|orgaddress)\{", "", af[1]).replace("}", "")
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=1)
        tulis(p, [(af[0], frozenset({"sup"})), (teks, frozenset())], 9)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=10)
    tulis(p, [("*Corresponding author. E-mail: ", frozenset())] +
          [(", ".join(e for *_, e in penulis), frozenset())], 9)

    # abstrak dan kata kunci
    ab, _ = ambil(tex, tex.index("\\abstract{") + 9)
    p = paragraf(doc, indent=False, after=4)
    tulis(p, [("Abstract ", frozenset({"b"}))] + text_runs(ab, ctx), 10)
    kw, _ = ambil(tex, tex.index("\\keywords{") + 9)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=12)
    tulis(p, [("Keywords ", frozenset({"b"}))] + text_runs(kw.replace(", ", " \u00b7 "), ctx), 10)

    # badan
    lines = body.splitlines()
    buf, lanjut, nsec, nsub, neq, nfig, ntab = [], False, 0, 0, 0, 0, 0

    def flush():
        nonlocal buf
        teks = " ".join(x.strip() for x in buf).strip()
        if teks:
            p = paragraf(doc, indent=not lanjut)
            mulai = len(ctx.footnotes)
            tulis(p, text_runs(teks, ctx), UK)
            for k in range(mulai, len(ctx.footnotes)):
                q = paragraf(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, False, before=2, after=4)
                tulis(q, [(str(k + 1), frozenset({"sup"})), (" ", frozenset())] + text_runs(ctx.footnotes[k], ctx), 8)
        buf = []

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("\\section{"):
            flush(); lanjut = False
            nsec += 1; nsub = 0
            isi, _ = ambil(s, s.index("{"))
            p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=12, after=4)
            p.paragraph_format.keep_with_next = True
            tulis(p, [(f"{nsec} {isi}", frozenset())], 12, tebal=True)
        elif s.startswith("\\subsection{"):
            flush(); lanjut = False
            nsub += 1
            isi, _ = ambil(s, s.index("{"))
            p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=8, after=3)
            p.paragraph_format.keep_with_next = True
            tulis(p, [(f"{nsec}.{nsub} ", frozenset())] + text_runs(isi, ctx), UK, tebal=True)
        elif re.match(r"\\begin\{(figure|table)\}", s):
            flush()
            jenis = re.match(r"\\begin\{(figure|table)\}", s).group(1)
            j = i
            while f"\\end{{{jenis}}}" not in lines[j]:
                j += 1
            blok = "\n".join(lines[i:j + 1])
            blok = blok.replace(".pdf}", ".png}")  # Word tidak bisa menyisipkan PDF, pakai PNG kembarannya
            if jenis == "figure":
                nfig += 1
                lebar = 115 if ("tikzpicture" in blok or "0.7" in blok) else LEBAR
                d85.gambar(doc, blok, ctx, nfig, lebar_mm=lebar, springer=True)
            else:
                ntab += 1
                d85.tabel(doc, blok, ctx, ntab, False, lebar_mm=LEBAR, springer=True)
            i = j
        elif s.startswith("\\begin{equation}"):
            flush()
            j = i
            while "\\end{equation}" not in lines[j]:
                j += 1
            neq += 1
            d85.persamaan(doc, neq, lebar_mm=LEBAR, eq_dir=EQ_DIR, ukuran=UK)
            lanjut = True
            i = j
        elif s == "" or s.startswith("\\label{"):
            if s == "":
                flush(); lanjut = False
        else:
            buf.append(s)
        i += 1
    flush()

    # backmatter
    back = tex[tex.index("\\backmatter"):tex.index("\\begin{thebibliography}")]
    ack = back[back.index("\\bmhead{Acknowledgements}") + len("\\bmhead{Acknowledgements}"):back.index("\\section*{Declarations}")].strip()
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=12, after=3)
    tulis(p, [("Acknowledgements", frozenset())], UK, tebal=True)
    tulis(paragraf(doc, indent=False), text_runs(ack, ctx), UK)
    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=12, after=3)
    p.paragraph_format.keep_with_next = True
    tulis(p, [("Declarations", frozenset())], 12, tebal=True)
    for item in re.findall(r"\\item\s+(.*?)(?=\\item|\\end\{itemize\})", back, flags=re.S):
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.JUSTIFY, False, after=2)
        p.paragraph_format.left_indent = Mm(5)
        p.paragraph_format.first_line_indent = Mm(-4)
        tulis(p, [("\u2022 ", frozenset())] + text_runs(item.strip(), ctx), 10)

    p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, before=12, after=4)
    tulis(p, [("References", frozenset())], 12, tebal=True)
    for n, (k, isi) in enumerate(entri, 1):
        p = paragraf(doc, WD_ALIGN_PARAGRAPH.LEFT, False, after=2)
        p.paragraph_format.left_indent = Mm(7)
        p.paragraph_format.first_line_indent = Mm(-7)
        p.paragraph_format.tab_stops.add_tab_stop(Mm(7))
        tulis(p, [(f"{n}.\t", frozenset())] + text_runs(isi.strip(), ctx), 9)

    doc.save(OUT_DOCX)
    print(f"[DOCX] {OUT_DOCX}")
    print(f"  bab {nsec}, gambar {nfig}, tabel {ntab}, persamaan {neq}, referensi {len(entri)}, catatan kaki {len(ctx.footnotes)}")
    assert neq == len(list(EQ_DIR.glob("eq*.png"))), "jumlah persamaan tidak sama dengan gambar skrip 84 --sncs"
    assert "??" not in "".join(p.text for p in doc.paragraphs), "ada \\ref yang tidak ditemukan"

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
