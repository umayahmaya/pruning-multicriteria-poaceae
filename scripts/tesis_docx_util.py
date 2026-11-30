"""
tesis_docx_util.py - Pembantu python-docx untuk dokumen tesis (dipakai skrip 80).
Gaya mengikuti skrip 78: templat proposal final, 18,20 x 25,70 cm, margin 2,25 cm,
Arial 10 pt, spasi 1,15, isi rata kiri-kanan dengan indentasi 0,75 cm, caption
tebal di tengah, rumus miring di tengah, tabel 9 pt dengan header abu-abu E7E7E7.
Penomoran tabel dan gambar per bab (Tabel 4.1, Gambar 4.1).
"""

from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
TEMPLAT = ROOT.parent / "BERKAS PROPOSAL" / "PROPOSAL PRUNING MAYA FINAL FIX.docx"
LEBAR_TEKS_CM = 18.20 - 2 * 2.25


def angka(x, d=2, tanda=False):
    """Format Indonesia: koma desimal, minus tipografis."""
    s = f"{x:+.{d}f}" if tanda else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


class DokumenBab:
    def __init__(self, bab):
        self.bab = bab
        self.doc = Document(str(TEMPLAT))
        body = self.doc.element.body
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        sec = self.doc.sections[-1]
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = Cm(18.20), Cm(25.70)
        for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, s, Cm(2.25))
        normal = self.doc.styles["Normal"]
        normal.font.name = "Arial"
        normal.font.size = Pt(10)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        normal.paragraph_format.line_spacing = 1.15
        for h in ("Heading 1", "Heading 2", "Heading 3"):
            st = self.doc.styles[h]
            st.font.name = "Arial"
            st.font.color.rgb = RGBColor(0, 0, 0)
        self.no = {"Tabel": 0, "Gambar": 0}

    def judul(self, teks, level):
        p = self.doc.add_paragraph(teks, style=f"Heading {level}")
        if level == 1:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return p

    def para(self, teks, indent=True):
        """Teks di antara [[ dan ]] ditandai kuning sebagai isian untuk penulis."""
        assert ";" not in teks and "—" not in teks and "–" not in teks, teks
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if indent:
            p.paragraph_format.first_line_indent = Cm(0.75)
        bagian = teks.split("[[")
        p.add_run(bagian[0])
        for b in bagian[1:]:
            isi, sisa = b.split("]]", 1)
            r = p.add_run(isi)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            p.add_run(sisa)
        return p

    def rumus(self, teks):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(teks).italic = True

    def berikut(self, jenis):
        return f"{jenis} {self.bab}.{self.no[jenis] + 1}"

    def _caption(self, jenis, teks):
        self.no[jenis] += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = jenis == "Tabel"
        p.add_run(f"{jenis} {self.bab}.{self.no[jenis]}. {teks}").bold = True

    @staticmethod
    def _sel(sel, teks, tebal=False, tengah=False):
        sel.text = ""
        p = sel.paragraphs[0]
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.first_line_indent = Cm(0)
        if tengah:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(teks)
        r.font.size = Pt(9)
        r.bold = tebal

    def tabel(self, judul_tabel, header, baris, lebar_cm, tengah_kolom=(), catatan=None):
        for b in [header] + baris:
            for v in b:
                assert ";" not in v and "—" not in v, v
        self._caption("Tabel", judul_tabel)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        b = OxmlElement("w:tblBorders")
        for sisi in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{sisi}")
            for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "0"), ("w:color", "000000")):
                e.set(qn(k), v)
            b.append(e)
        t._tbl.tblPr.append(b)
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            self._sel(c, h, tebal=True, tengah=True)
            shd = OxmlElement("w:shd")
            for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", "E7E7E7")):
                shd.set(qn(k), v)
            c._tc.get_or_add_tcPr().append(shd)
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        t.rows[0]._tr.get_or_add_trPr().append(th)
        for row in baris:
            assert len(row) == len(header), (judul_tabel, row)
            cells = t.add_row().cells
            for i, v in enumerate(row):
                self._sel(cells[i], v, tengah=i in tengah_kolom)
        assert abs(sum(lebar_cm) - LEBAR_TEKS_CM) < 0.05, (judul_tabel, sum(lebar_cm))
        for row in t.rows:
            for i, w in enumerate(lebar_cm):
                row.cells[i].width = Cm(w)
        if catatan:
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(catatan)
            r.font.size = Pt(8.5)
            r.italic = True
        self.doc.add_paragraph()

    def gambar(self, path, teks, lebar_cm):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(lebar_cm))
        self._caption("Gambar", teks)

    def simpan(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
