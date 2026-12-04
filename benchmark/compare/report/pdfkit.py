"""Small layer over reportlab for the report: styles, figures, tables, page template."""
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image,
                                Table, TableStyle, KeepTogether, PageBreak, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

W = 6.5 * inch
BLUE = colors.HexColor("#0072B2"); GRAYLINE = colors.HexColor("#BBBBBB"); HEAD = colors.HexColor("#E8F1F8")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.6, leading=13.2, spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=10.6, spaceAfter=3)
cap = ParagraphStyle("cap", parent=body, fontSize=8.2, leading=10.4, textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=14, spaceAfter=7, textColor=BLUE, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.2, leading=14.5, spaceBefore=10, spaceAfter=4, keepWithNext=1)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.0, leading=9.8)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
code = ParagraphStyle("code", fontName="Courier", fontSize=7.8, leading=9.8, leftIndent=8, spaceAfter=6,
                      backColor=colors.HexColor("#F5F5F5"), borderPadding=4)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=24, leading=29, spaceAfter=10, textColor=BLUE)
subtitle = ParagraphStyle("subtitle", fontName="Helvetica", fontSize=12.5, leading=17, textColor=colors.HexColor("#333333"))
toc1 = ParagraphStyle("toc1", fontName="Helvetica", fontSize=9.6, leading=13, leftIndent=0)
toc2 = ParagraphStyle("toc2", fontName="Helvetica", fontSize=8.8, leading=11.5, leftIndent=14)

class Doc(BaseDocTemplate):
    def __init__(self, path, title_text, **kw):
        super().__init__(path, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.85 * inch,
                         bottomMargin=0.85 * inch, title=title_text, author="PaRSEC.jl", **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self._decorate)])
        self.title_text = title_text
    def _decorate(self, canv, doc):
        canv.saveState()
        if doc.page > 1:
            canv.setFont("Helvetica", 7.5); canv.setFillColor(colors.HexColor("#777777"))
            canv.drawString(inch, 0.55 * inch, self.title_text)
            canv.drawRightString(letter[0] - inch, 0.55 * inch, f"{doc.page}")
            canv.setStrokeColor(GRAYLINE); canv.setLineWidth(0.4)
            canv.line(inch, 0.68 * inch, letter[0] - inch, 0.68 * inch)
        canv.restoreState()
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            level = 0 if f.style.name == "h1" else 1
            key = "h%d" % id(f)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.getPlainText(), key, level=level, closed=False)
            self.notify("TOCEntry", (level, f.getPlainText(), self.page, key))

def P(text, st=body): return Paragraph(text, st)
def bullets(items): return [Paragraph(t, bullet, bulletText="•") for t in items]

def figure(path, caption, width=W):
    im = PILImage.open(path); w, h = im.size
    img = Image(path, width=width, height=width * h / w)
    return KeepTogether([img, Paragraph(caption, cap)])

def table(rows, widths=None, header=True, align_right_from=1, zebra=True, caption=None, bold_rows=(), keep=True):
    data = []
    for r, row in enumerate(rows):
        st = cellb if (header and r == 0) or r in bold_rows else cell
        data.append([c if not isinstance(c, str) else Paragraph(c, st) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("LINEBELOW", (0, -1), (-1, -1), 0.5, GRAYLINE),
             ("LINEABOVE", (0, 0), (-1, 0), 0.5, GRAYLINE)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), HEAD), ("LINEBELOW", (0, 0), (-1, 0), 0.5, GRAYLINE)]
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#FAFAFA")))
    t.setStyle(TableStyle(style))
    if not keep: return t          # long tables split across pages, header repeated
    out = [t]
    if caption: out.append(Paragraph(caption, cap))
    else: out.append(Spacer(1, 8))
    return KeepTogether(out)
