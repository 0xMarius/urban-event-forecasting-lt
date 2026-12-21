"""Lay out the pandoc-built slides.pptx on one grid (run by build_pptx.sh after pandoc).

Pandoc places tables, pictures and text with fixed default geometry, so long text runs off the
slide, tables get small fonts and narrow columns break words, and pictures next to text are
small. This script, for every slide except the title slide:

- titles: same position, 26 pt bold, template blue;
- body text: the largest size (18 pt down to 14 pt; references 13 pt down to 10 pt) whose wrapped
  height fits the content area, measured with the real Georgia metrics; uniform paragraph spacing;
- tables: full content width, the largest font (14 pt down to 10 pt) that fits, columns at least
  as wide as their longest word, dark header row and light banded rows;
- pictures: fitted into the content area (picture-only slides) or into the right column next to
  the text (text + picture slides), keeping the aspect ratio.

Text widths are measured with C:/Windows/Fonts/georgia*.ttf (the template's theme font). Without
those files the script still lays out the slides, using a fixed character-width estimate.

Usage: uv run --with python-pptx --with pillow python polish_pptx.py slides.pptx
"""
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.util import Emu, Inches, Pt

EMU = 914400
# Grid (inches) on the 10 x 5.625 in template.
LEFT, CONTENT_W = 0.69, 8.62
TITLE_TOP, TITLE_H = 0.62, 0.62
TOP, BOTTOM = 1.45, 5.2
CONTENT_H = BOTTOM - TOP
GAP = 0.3
TEXT_COL_W = 3.5                         # text column on text + picture slides
PIC_COL_W = CONTENT_W - TEXT_COL_W - GAP

TITLE_PT = 26
BODY_SIZES = [20, 19, 18, 17, 16, 15, 14]
SIDE_SIZES = [16, 15, 14]               # text next to a picture
REF_SIZES = [13, 12, 11, 10]
TABLE_SIZES = [14, 13, 12, 11, 10]
LINE = 1.17                              # Georgia line height as a multiple of the font size
WIDTH_SLACK = 0.95                       # wrap 5% early: PowerPoint may break lines slightly differently
FILL = 0.7                               # short slides: widen bullet gaps until text fills this much
MAX_GAP = 1.2                            # ... but never more than this many times the font size
INSET_LR, INSET_TB = 0.1, 0.05           # text frame insets (inches)
CELL_LR, CELL_TB = 0.08, 0.04            # table cell margins (inches)

BLUE = RGBColor(0x22, 0x6E, 0xA7)        # VDU blue from the template's title slide
TEXT = RGBColor(0x22, 0x22, 0x22)
BAND = (RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xEB, 0xF2, 0xF9))

FONT_DIR = Path("C:/Windows/Fonts")
_fonts = {}


def _font(bold: bool):
    if bold not in _fonts:
        try:
            from PIL import ImageFont
            _fonts[bold] = ImageFont.truetype(str(FONT_DIR / ("georgiab.ttf" if bold else "georgia.ttf")), 100)
        except (OSError, ImportError):
            _fonts[bold] = None
    return _fonts[bold]


def text_width(text: str, size: float, bold: bool = False) -> float:
    """Width in inches of text in Georgia at size pt."""
    f = _font(bold)
    if f is None:
        return len(text) * size * (0.55 if bold else 0.5) / 72
    return f.getlength(text) * size / 100 / 72


def words(paragraph):
    """(word, bold) tokens of a paragraph, keeping run boldness."""
    out = []
    for r in paragraph.runs:
        bold = bool(r.font.bold)
        out += [(w, bold) for w in re.split(r"[ \t\n]+", r.text) if w]
    return out


def n_lines(tokens, width: float, size: float) -> int:
    if not tokens:
        return 1
    space = text_width(" ", size)
    lines, cur = 1, 0.0
    for w, bold in tokens:
        ww = text_width(w, size, bold)
        if cur and cur + space + ww > width:
            lines, cur = lines + 1, ww
        else:
            cur = cur + space + ww if cur else ww
    return lines


def para_indent(p) -> float:
    marl = p._pPr.get("marL") if p._pPr is not None else None
    return int(marl) / EMU if marl is not None else 0.3 * (p.level + 1)


def body_layout(tf, size: float, width: float, gap: float = 0.5):
    """Apply size/spacing to a body text frame and return its height in inches.

    gap: space before each top-level paragraph, as a multiple of the font size.
    """
    sub = max(size - 3, 11)
    height = 2 * INSET_TB
    for i, p in enumerate(tf.paragraphs):
        sz = size if p.level == 0 else sub
        before = 0 if i == 0 else (gap * size if p.level == 0 else 0.25 * size)
        p.space_before, p.space_after, p.line_spacing = Pt(before), Pt(0), 1.0
        for r in p.runs:
            r.font.size = Pt(sz)
        avail = (width - 2 * INSET_LR - para_indent(p)) * WIDTH_SLACK
        height += before / 72 + n_lines(words(p), avail, sz) * sz * LINE / 72
    return height


def fit_body(shape, width: float, height: float, sizes, fill: bool = True):
    tf = shape.text_frame
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.TOP
    for attr, val in (("margin_left", INSET_LR), ("margin_right", INSET_LR),
                      ("margin_top", INSET_TB), ("margin_bottom", INSET_TB)):
        setattr(tf, attr, Inches(val))
    for size in sizes:
        h = body_layout(tf, size, width)
        if h <= height:
            break
    else:
        return size, h
    # short slides: spread the bullets a little instead of leaving the lower half empty
    n_gaps = sum(1 for i, p in enumerate(tf.paragraphs) if i and p.level == 0)
    if fill and n_gaps and h < FILL * height:
        extra = (FILL * height - h) * 72 / n_gaps / size      # in multiples of the font size
        gap = min(0.5 + extra, MAX_GAP)
        h = body_layout(tf, size, width, gap)
    return size, h


NBSP = "\u00a0"
KEEP_TOGETHER = [  # (pattern, replacement): never break a value from its error, unit or reference
    (re.compile(r" ± "), NBSP + "±" + NBSP),
    (re.compile(r"(\d) - (\d)"), r"\1" + NBSP + "-" + NBSP + r"\2"),   # date ranges
    (re.compile(r"(\d) (months?|days?|M)\b"), r"\1" + NBSP + r"\2"),
    (re.compile(r"(\d%?) \(1 run\)"), r"\1" + NBSP + "(1" + NBSP + "run)"),
    (re.compile(r" \[(\d+)\]"), NBSP + r"[\1]"),
    (re.compile(r"approx\. (\d)"), "approx." + NBSP + r"\1"),
    (re.compile(r"(\w) ≈ (\d)"), r"\1" + NBSP + "≈" + NBSP + r"\2"),
]


def keep_together(shape_or_cell):
    for p in shape_or_cell.text_frame.paragraphs:
        for r in p.runs:
            text = r.text
            for pat, sub in KEEP_TOGETHER:
                text = pat.sub(sub, text)
            if text != r.text:
                r.text = text


def cell_tokens(cell):
    return [t for p in cell.text_frame.paragraphs for t in words(p)]


def table_layout(table, size: float):
    """Column widths (inches) and row heights for one font size, or None if it cannot fit.

    Auto-layout: every column gets its natural one-line width (header cells may wrap); if
    those do not all fit, columns are narrowed towards their longest word in proportion to
    how much text they could wrap. A column is never narrower than its longest word.
    """
    ncol = len(table.columns)
    pad = 2 * CELL_LR + 0.03
    natural, minw = [], []
    for j in range(ncol):
        nat = mw = 0.0
        for i, row in enumerate(table.rows):
            toks = cell_tokens(row.cells[j])
            bold_row = i == 0
            word_w = [text_width(w, size, b or bold_row) for w, b in toks]
            if word_w:
                mw = max(mw, max(word_w))
                if not bold_row:
                    nat = max(nat, sum(word_w) + text_width(" ", size) * (len(word_w) - 1))
        natural.append(max(nat / WIDTH_SLACK, mw) + pad)
        minw.append(mw + pad)
    if sum(minw) > CONTENT_W:
        return None
    if sum(natural) <= CONTENT_W:
        spare = CONTENT_W - sum(natural)
        widths = [n + spare * n / sum(natural) for n in natural]
    else:
        # columns that need little extra room get their full one-line width first;
        # the rest share what is left in proportion to how much text they could wrap
        widths = list(minw)
        room = CONTENT_W - sum(minw)
        slack = {j: natural[j] - minw[j] for j in range(ncol)}
        for j in sorted(slack, key=slack.get):
            share = room / len(slack)
            if slack[j] <= share:
                widths[j] += slack[j]
                room -= slack.pop(j)
        total = sum(slack.values())
        for j, sl in slack.items():
            widths[j] += room * sl / total
    heights = []
    for i, row in enumerate(table.rows):
        lines = max(n_lines(cell_tokens(row.cells[j]), (widths[j] - 2 * CELL_LR) * WIDTH_SLACK, size)
                    for j in range(ncol))
        heights.append(lines * size * LINE / 72 + 2 * CELL_TB)
    return widths, heights


def fit_table(shape):
    table = shape.table
    for row in table.rows:
        for cell in row.cells:
            keep_together(cell)
    for size in TABLE_SIZES:
        layout = table_layout(table, size)
        if layout is not None:
            widths, heights = layout
            if sum(heights) <= 0.95 * CONTENT_H:   # rendered rows run a little taller than estimated
                break
    for j, w in enumerate(widths):
        table.columns[j].width = Emu(int(w * EMU))
    for i, (row, h) in enumerate(zip(table.rows, heights)):
        # one line high: the renderer grows rows that wrap, so single-line rows stay even
        row.height = Emu(int((size * LINE / 72 + 2 * CELL_TB) * EMU))
        for cell in row.cells:
            cell.margin_left = cell.margin_right = Inches(CELL_LR)
            cell.margin_top = cell.margin_bottom = Inches(CELL_TB)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE if i == 0 else MSO_ANCHOR.TOP
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else BAND[i % 2]
            for p in cell.text_frame.paragraphs:
                p.space_before = p.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else TEXT
                    if i == 0:
                        r.font.bold = True
    shape.left, shape.top = Inches(LEFT), Inches(TOP)
    shape.width, shape.height = Inches(CONTENT_W), Emu(int(sum(heights) * EMU))
    return size, sum(heights)


def trim_whitespace(pic) -> float:
    """Crop the picture's white border (keeping a small pad); return the visible aspect ratio."""
    try:
        import io
        from PIL import Image, ImageOps
        im = Image.open(io.BytesIO(pic.image.blob)).convert("L")
    except Exception:
        return pic.width / pic.height
    W, H = im.size
    box = ImageOps.invert(im).point(lambda v: 255 if v > 12 else 0).getbbox()
    if not box:
        return W / H
    pad = int(0.01 * max(W, H))
    l, t = max(box[0] - pad, 0), max(box[1] - pad, 0)
    r, b = min(box[2] + pad, W), min(box[3] + pad, H)
    pic.crop_left, pic.crop_top = l / W, t / H
    pic.crop_right, pic.crop_bottom = (W - r) / W, (H - b) / H
    return (r - l) / (b - t)


def fit_picture(pic, x, y, w, h, valign="middle", text_h=None):
    ar = trim_whitespace(pic)
    pw, ph = (w, w / ar) if w / ar <= h else (h * ar, h)
    left = x + (w - pw) / 2
    if valign == "middle":
        top = y + (h - ph) / 2
    else:                                  # centre on the text block when that is taller
        top = y + max(0.0, ((text_h or ph) - ph) / 2)
    pic.left, pic.top, pic.width, pic.height = (Emu(int(v * EMU)) for v in (left, top, pw, ph))


def style_title(shape, issues, n):
    shape.left, shape.top = Inches(LEFT), Inches(TITLE_TOP)
    shape.width, shape.height = Inches(CONTENT_W), Inches(TITLE_H)
    tf = shape.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.BOTTOM
    tf.margin_left = tf.margin_right = Inches(INSET_LR)
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size, r.font.bold, r.font.color.rgb = Pt(TITLE_PT), True, BLUE
    w = text_width(shape.text_frame.text, TITLE_PT, True)
    if w > CONTENT_W - 2 * INSET_LR:
        issues.append(f"slide {n}: title too long for one line ({w:.2f} in)")


def polish(path: Path) -> None:
    prs = Presentation(str(path))
    issues = []
    ref_sizes = REF_SIZES
    refs = [sh for sl in prs.slides for sh in sl.shapes
            if sl.shapes.title is not None and sl.shapes.title.text_frame.text.startswith("References")
            and sh.has_text_frame and sh != sl.shapes.title and sh.text_frame.text.strip()]
    for size in REF_SIZES:
        if all(body_layout(r.text_frame, size, CONTENT_W) <= CONTENT_H for r in refs):
            ref_sizes = [size]
            break
    for n, slide in enumerate(prs.slides, 1):
        if slide.slide_layout.name == "Title Slide":
            continue
        title = slide.shapes.title
        if title is not None:
            style_title(title, issues, n)
        bodies = [s for s in slide.shapes if s.has_text_frame and s != title and s.text_frame.text.strip()]
        pics = [s for s in slide.shapes if s.shape_type == MSO_SHAPE_TYPE.PICTURE]
        tables = [s for s in slide.shapes if s.has_table]
        is_ref = title is not None and title.text_frame.text.startswith("References")
        if tables:
            if bodies or pics or len(tables) > 1:
                issues.append(f"slide {n}: a table shares the slide with other content (left as is)")
            size, h = fit_table(tables[0])
            if h > CONTENT_H:
                issues.append(f"slide {n}: table needs {h:.2f} in at {size} pt (has {CONTENT_H:.2f})")
            continue
        if not is_ref:
            for b in bodies:
                keep_together(b)
        if pics and bodies:
            body = bodies[0]
            body.left, body.top = Inches(LEFT), Inches(TOP)
            body.width, body.height = Inches(TEXT_COL_W), Inches(CONTENT_H)
            size, h = fit_body(body, TEXT_COL_W, CONTENT_H, SIDE_SIZES)
            if h > CONTENT_H:
                issues.append(f"slide {n}: text needs {h:.2f} in at {size} pt (has {CONTENT_H:.2f})")
            fit_picture(pics[0], LEFT + TEXT_COL_W + GAP, TOP, PIC_COL_W, CONTENT_H, "text", h)
        elif pics:
            fit_picture(pics[0], LEFT, TOP, CONTENT_W, CONTENT_H)
        elif bodies:
            body = bodies[0]
            body.left, body.top = Inches(LEFT), Inches(TOP)
            body.width, body.height = Inches(CONTENT_W), Inches(CONTENT_H)
            size, h = fit_body(body, CONTENT_W, CONTENT_H, ref_sizes if is_ref else BODY_SIZES, fill=not is_ref)
            if h > CONTENT_H:
                issues.append(f"slide {n}: text needs {h:.2f} in at {size} pt (has {CONTENT_H:.2f})")
    prs.save(str(path))
    for msg in issues:
        print("polish_pptx:", msg, file=sys.stderr)
    print(f"polished {path} ({len(prs.slides)} slides, {len(issues)} issues)")


if __name__ == "__main__":
    polish(Path(sys.argv[1] if len(sys.argv) > 1 else "slides.pptx"))
