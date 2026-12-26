"""Raporun ortak düzeni: yazı tipi, stiller, şekil, tablo ve akış şeması. Vize raporundaki düzenle aynıdır."""

from html import escape
from math import atan2, cos, pi, sin
from pathlib import Path
import os

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Flowable, Image, KeepTogether, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = A4
SIDE_MARGIN = 64
CONTENT_WIDTH = WIDTH - 2 * SIDE_MARGIN
INK = colors.HexColor("#1b1b1b")
THIN_RULE = colors.HexColor("#a0a0a0")
LINK_COLOR = "#1f4e79"
MINUS = "−"


def register_fonts():
    """Windows'ta Cambria'yı, başka sistemlerde Matplotlib ile gelen DejaVu Serif'i kaydeder."""
    windows_fonts = Path(os.environ.get("WINDIR", "")) / "Fonts"
    if (windows_fonts / "cambria.ttc").exists():
        faces = {"Serif": ("cambria.ttc", 0), "SerifBold": ("cambriab.ttf", None),
                 "SerifItalic": ("cambriai.ttf", None), "SerifBoldItalic": ("cambriaz.ttf", None)}
        font_dir = windows_fonts
    else:
        import matplotlib
        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        faces = {"Serif": ("DejaVuSerif.ttf", None), "SerifBold": ("DejaVuSerif-Bold.ttf", None),
                 "SerifItalic": ("DejaVuSerif-Italic.ttf", None),
                 "SerifBoldItalic": ("DejaVuSerif-BoldItalic.ttf", None)}
    for name, (filename, index) in faces.items():
        options = {} if index is None else {"subfontIndex": index}
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename), **options))
    pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="SerifBold", italic="SerifItalic",
                                   boldItalic="SerifBoldItalic")


register_fonts()


def style(name, size, leading, font="Serif", **options):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading, textColor=INK, **options)


STYLES = {
    "title": style("title", 17, 21, "SerifBold", spaceAfter=8),
    "meta": style("meta", 10.5, 14),
    "section": style("section", 12.5, 16, "SerifBold", spaceBefore=13, spaceAfter=5, keepWithNext=True),
    "sub": style("sub", 10.5, 14, "SerifBold", spaceBefore=7, spaceAfter=2, keepWithNext=True),
    "body": style("body", 10.5, 14.6, alignment=TA_JUSTIFY, spaceAfter=6, allowWidows=0, allowOrphans=0),
    "caption": style("caption", 9.5, 12.4, alignment=TA_JUSTIFY, spaceBefore=4, spaceAfter=10),
    "table_title": style("table_title", 9.5, 12.4, spaceBefore=4, spaceAfter=4, keepWithNext=True),
    "note": style("note", 8.8, 11.6, alignment=TA_JUSTIFY, spaceAfter=9),
    "reference": style("reference", 9.8, 13, leftIndent=20, firstLineIndent=-20, spaceAfter=4),
}

story = []


def p(text, style_name="body"):
    story.append(Paragraph(text, STYLES[style_name]))


def section(text):
    story.append(CondPageBreak(90))
    p(text, "section")


def sub(text):
    p(text, "sub")


def figure(number, path, caption, width=CONTENT_WIDTH, max_height=520):
    """`path` depo köküne göredir. Veri seti görüntüsü içeren şekiller outputs/ altındadır."""
    source = ROOT / path
    if not source.exists():
        raise SystemExit(f"{source} bulunamadı. Önce üç defteri README'deki sırayla çalıştırın.")
    with Raster.open(source) as image:
        px_width, px_height = image.size
    scale = min(width / px_width, max_height / px_height)
    story.append(KeepTogether([
        Image(str(source), width=px_width * scale, height=px_height * scale, hAlign="CENTER"),
        Paragraph(f"<b>Şekil {number}.</b> {caption}", STYLES["caption"]),
    ]))


def table(number, title, headers, data, widths, left=(0,), bold_rows=(), rules_after=(), size=9.2,
          foot=None):
    """Üstte, başlık altında ve en altta çizgi olan, dolgusuz bir tablo ekler."""
    p(f"<b>Tablo {number}.</b> {title}", "table_title")
    cells = []
    for index, row in enumerate([headers, *data]):
        bold = index == 0 or index - 1 in bold_rows
        cells.append([
            Paragraph(escape(str(value)), style(
                "cell", size, size + 2.6, "SerifBold" if bold else "Serif",
                alignment=TA_LEFT if col in left else TA_CENTER,
            ))
            for col, value in enumerate(row)
        ])
    grid = Table(cells, colWidths=[CONTENT_WIDTH * w for w in widths], repeatRows=1, hAlign="LEFT")
    commands = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    commands += [("LINEBELOW", (0, row + 1), (-1, row + 1), 0.3, THIN_RULE) for row in rules_after]
    grid.setStyle(TableStyle(commands))
    story.append(grid)
    story.append(Spacer(1, 4 if foot else 10))
    if foot:
        p(foot, "note")


def dec(value, places=2, sign=False):
    text = f"{float(value):{'+' if sign else ''}.{places}f}".replace(".", ",")
    return text.replace("-", MINUS)


def link(url, label=None):
    return f'<link href="{escape(url)}" color="{LINK_COLOR}">{escape(label or url)}</link>'


def arrow(canvas, x1, y1, x2, y2, head=4.5):
    canvas.line(x1, y1, x2, y2)
    angle = atan2(y2 - y1, x2 - x1)
    for side in (-1, 1):
        wing = angle + pi + side * 0.45
        canvas.line(x2, y2, x2 + head * cos(wing), y2 + head * sin(wing))


class ParallelDiagram(Flowable):
    """İki yöntemin ortak girdisini, ayrı segmentasyonunu ve aynı kodla yürüyen sonraki adımlarını çizer."""

    BOX, GAP, STEP = 32, 14, 46

    def __init__(self, first, second, shared_top, shared):
        super().__init__()
        self.columns, self.shared_top, self.shared = (first, second), shared_top, shared
        self.width = CONTENT_WIDTH
        self.height = self.STEP * (1 + max(len(first), len(second)) + len(shared)) - self.GAP + 4

    def _box(self, x, y, width, name, setting):
        canvas = self.canv
        canvas.rect(x, y, width, self.BOX, stroke=1, fill=0)
        canvas.setFont("SerifBold", 9.2)
        canvas.drawCentredString(x + width / 2, y + 19, name)
        canvas.setFont("Serif", 8.4)
        canvas.drawCentredString(x + width / 2, y + 7, setting)

    def draw(self):
        canvas = self.canv
        canvas.setStrokeColor(INK)
        canvas.setFillColor(INK)
        canvas.setLineWidth(0.6)
        half = (self.width - 24) / 2
        centers = (half / 2, half + 24 + half / 2)
        y = self.height - self.BOX - 2
        self._box(0, y, self.width, *self.shared_top)
        for center in centers:
            arrow(canvas, center, y - 2, center, y - self.GAP + 2, 3.5)
        for row in range(max(map(len, self.columns))):
            y -= self.STEP
            for center, steps in zip(centers, self.columns):
                self._box(center - half / 2, y, half, *steps[row])
                arrow(canvas, center, y - 2, center, y - self.GAP + 2, 3.5)
        for index, step in enumerate(self.shared):
            y -= self.STEP
            self._box(0, y, self.width, *step)
            if index < len(self.shared) - 1:
                for center in centers:
                    arrow(canvas, center, y - 2, center, y - self.GAP + 2, 3.5)


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 9)
    canvas.setFillColor(INK)
    canvas.drawCentredString(WIDTH / 2, 30, str(doc.page))
    canvas.restoreState()
