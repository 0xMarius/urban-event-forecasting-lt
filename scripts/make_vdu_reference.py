#!/usr/bin/env python
"""Create docs/slides/vdu_reference.pptx from the VDU template.

Pandoc's pptx writer looks up slide layouts by <p:cSld name="..."> and needs
these names: Title Slide, Section Header, Title and Content, Two Content,
Comparison, Content with Caption, Blank.

It also fills placeholders by *type*:
  Title Slide          : ctrTitle, subTitle, dt
  Title and Content    : title + one UNTYPED ph (obj, 0th)
  Two Content          : title + two UNTYPED phs (obj 0th/1st, doc order)
  Comparison           : title + body 0/1 + obj 0/1   (unused by this deck)
  Content with Caption : title + body 0th + one UNTYPED ph (the picture)
  Blank                : nothing

The VDU template uses its own layout names and types every body ph with
type="body", which pandoc does not treat as a content placeholder.
This script builds a derived reference doc that renames layouts, fixes
placeholder types, resizes the title-slide name box into a subtitle box,
adds a dt placeholder for the date, and clones "Text slide" into real
two-column layouts named "Two Content" and "Comparison".
"""
import re, zipfile

SRC = r"C:\Users\Marius\university\term_paper\docs\templates\VDU_ppt_sablonas_IF-2022-EN.pptx"
DST = r"C:\Users\Marius\university\term_paper\docs\slides\vdu_reference.pptx"

RENAME = {
    "ppt/slideLayouts/slideLayout1.xml":  ("Title slide (1.1)", "Title Slide"),
    "ppt/slideLayouts/slideLayout2.xml":  ("Title slide (1.2)", "Section Header"),
    "ppt/slideLayouts/slideLayout7.xml":  ("Text slide", "Title and Content"),
    "ppt/slideLayouts/slideLayout8.xml":  ("Text slide with a picture", "Content with Caption"),
    "ppt/slideLayouts/slideLayout11.xml": ("Blank slide", "Blank"),
}

LAYOUT_CT = ("<Override PartName=\"/ppt/slideLayouts/slideLayout{n}.xml\" "
             "ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>")

def rename_layout(xml, old, new):
    pat = f'<p:cSld name="{old}"'
    assert pat in xml, f"{old} not found"
    return xml.replace(pat, f'<p:cSld name="{new}"', 1)

def sp_block(xml, needle):
    for m in re.finditer(r'<p:sp>.*?</p:sp>', xml, re.S):
        if needle in m.group(0):
            return m
    raise ValueError(f"no sp containing {needle}")

def set_xfrm(block, x=None, y=None, cx=None, cy=None):
    def rep_off(m):
        ox, oy = m.group(1), m.group(2)
        return f'<a:off x="{x if x is not None else ox}" y="{y if y is not None else oy}"/>'
    def rep_ext(m):
        ecx, ecy = m.group(1), m.group(2)
        return f'<a:ext cx="{cx if cx is not None else ecx}" cy="{cy if cy is not None else ecy}"/>'
    block = re.sub(r'<a:off x="(\d+)" y="(\d+)"/>', rep_off, block, count=1)
    block = re.sub(r'<a:ext cx="(\d+)" cy="(\d+)"/>', rep_ext, block, count=1)
    return block

def get_lststyle(block):
    m = re.search(r'<a:lstStyle>(.*?)</a:lstStyle>', block, re.S)
    return m.group(1) if m else None

z = zipfile.ZipFile(SRC)

# ---------------------------------------------------------------- title slide
lay1 = z.read("ppt/slideLayouts/slideLayout1.xml").decode()
lay1 = rename_layout(lay1, *RENAME["ppt/slideLayouts/slideLayout1.xml"])
# title -> ctrTitle (the only ph with type="title" on this layout)
lay1 = lay1.replace('<p:ph type="title"', '<p:ph type="ctrTitle"', 1)
# body idx=10 ("Full name" strip) -> subTitle, enlarged to hold
# "Term paper · Supervisor..." + author on up to two lines
b10 = sp_block(lay1, 'idx="10"').group(0)
new_b10 = b10.replace('<p:ph type="body"', '<p:ph type="subTitle"', 1)
new_b10 = set_xfrm(new_b10, x=628650, y=3100000, cx=4700000, cy=550000)
lay1 = lay1.replace(b10, new_b10, 1)
# add a dt placeholder for the date, under the subtitle box
dt_sp = (new_b10
         .replace('<p:ph type="subTitle"', '<p:ph type="dt"', 1)
         .replace('idx="10"', 'idx="14"', 1))
dt_sp = re.sub(r'<p:cNvPr id="\d+" name="[^"]*"',
               '<p:cNvPr id="90" name="Date Placeholder"', dt_sp, count=1)
dt_sp = set_xfrm(dt_sp, y=3680000, cy=300000)
# clear the prompt text so the layout does not show "Full name"
dt_sp = re.sub(r'<a:p>.*?</a:p>',
               '<a:p><a:pPr lvl="0"/><a:endParaRPr lang="lt-LT"/></a:p>',
               dt_sp, count=1, flags=re.S)
lay1 = lay1.replace(new_b10, new_b10 + dt_sp, 1)

# --------------------------------------------------- title and content layout
lay7 = z.read("ppt/slideLayouts/slideLayout7.xml").decode()
lay7_named = rename_layout(lay7, *RENAME["ppt/slideLayouts/slideLayout7.xml"])
# main content box idx=11 -> untyped (obj) so pandoc fills it
b11 = sp_block(lay7_named, 'idx="11"').group(0)
b11_obj = b11.replace('<p:ph type="body"', '<p:ph', 1)
lay7_named = lay7_named.replace(b11, b11_obj, 1)

# -------------------------------------------------- content with caption layout
lay8 = z.read("ppt/slideLayouts/slideLayout8.xml").decode()
lay8 = rename_layout(lay8, *RENAME["ppt/slideLayouts/slideLayout8.xml"])
# pic idx=12 -> untyped (obj): pandoc inserts the image there
p12 = None
for m in re.finditer(r'<p:sp>.*?</p:sp>', lay8, re.S):
    if 'type="pic"' in m.group(0) and 'idx="12"' in m.group(0):
        p12 = m
        break
if p12 is None:  # pic ph may live on <p:pic> element
    for m in re.finditer(r'<p:pic>.*?</p:pic>', lay8, re.S):
        if 'type="pic"' in m.group(0):
            p12 = m
            break
assert p12 is not None, "pic ph idx=12 not found in layout8"
p12_obj = p12.group(0).replace(' type="pic"', '', 1)
lay8 = lay8.replace(p12.group(0), p12_obj, 1)

# --------------------------------------------------- two-column clone layouts
GAP = 274320  # 0.30 in gutter
m_off = re.search(r'<a:off x="(\d+)" y="(\d+)"/>', b11)
m_ext = re.search(r'<a:ext cx="(\d+)" cy="(\d+)"/>', b11)
BX, BY, BCX, BCY = map(int, m_off.groups() + m_ext.groups())
COLW = (BCX - GAP) // 2
RX = BX + COLW + GAP
b12 = sp_block(lay7, 'idx="12"').group(0)
b11_style = get_lststyle(b11)
print(f"cols: x={BX} y={BY} w={COLW} rightX={RX} h={BCY}")

def make_two_col(name):
    xml = lay7_named  # start from already-typed Title and Content variant
    xml = xml.replace('<p:cSld name="Title and Content"',
                      f'<p:cSld name="{name}"', 1)
    # left column: untyped body 11 shrunk to half width
    new11 = set_xfrm(b11_obj, cx=COLW)
    xml = xml.replace(b11_obj, new11, 1)
    # right column: body 12 untyped, moved to right half, content text style
    new12 = b12.replace('<p:ph type="body"', '<p:ph', 1)
    new12 = set_xfrm(new12, x=RX, y=BY, cx=COLW, cy=BCY)
    new12 = re.sub(r'(<a:lstStyle>).*?(</a:lstStyle>)',
                   lambda m: m.group(1) + (b11_style or "") + m.group(2),
                   new12, count=1, flags=re.S)
    xml = xml.replace(b12, new12, 1)
    return xml

lay12 = make_two_col("Two Content")
lay13 = make_two_col("Comparison")

# ---------------------------------------------------------------- blank/others
lay2 = rename_layout(z.read("ppt/slideLayouts/slideLayout2.xml").decode(),
                     *RENAME["ppt/slideLayouts/slideLayout2.xml"])
lay11 = rename_layout(z.read("ppt/slideLayouts/slideLayout11.xml").decode(),
                      *RENAME["ppt/slideLayouts/slideLayout11.xml"])

# -------------------------------------------------------------------- master
master = z.read("ppt/slideMasters/slideMaster1.xml").decode()
assert "</p:sldLayoutIdLst>" in master
master = master.replace(
    "</p:sldLayoutIdLst>",
    '<p:sldLayoutId id="2147483707" r:id="rId18"/>'
    '<p:sldLayoutId id="2147483708" r:id="rId19"/></p:sldLayoutIdLst>', 1)

mrels = z.read("ppt/slideMasters/_rels/slideMaster1.xml.rels").decode()
assert 'Id="rId18"' not in mrels and 'Id="rId19"' not in mrels
LT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout"
mrels = mrels.replace(
    "</Relationships>",
    f'<Relationship Id="rId18" Type="{LT}" Target="../slideLayouts/slideLayout12.xml"/>'
    f'<Relationship Id="rId19" Type="{LT}" Target="../slideLayouts/slideLayout13.xml"/>'
    "</Relationships>", 1)

lay7rels = z.read("ppt/slideLayouts/_rels/slideLayout7.xml.rels").decode()

ct = z.read("[Content_Types].xml").decode()
ct = ct.replace("</Types>", LAYOUT_CT.format(n=12) + LAYOUT_CT.format(n=13) + "</Types>", 1)

# --------------------------------------------------------------------- write
REPLACED = {
    "ppt/slideLayouts/slideLayout1.xml": lay1,
    "ppt/slideLayouts/slideLayout2.xml": lay2,
    "ppt/slideLayouts/slideLayout7.xml": lay7_named,
    "ppt/slideLayouts/slideLayout8.xml": lay8,
    "ppt/slideLayouts/slideLayout11.xml": lay11,
    "ppt/slideMasters/slideMaster1.xml": master,
    "ppt/slideMasters/_rels/slideMaster1.xml.rels": mrels,
    "[Content_Types].xml": ct,
}
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as out:
    for item in z.namelist():
        data = REPLACED.get(item)
        out.writestr(item, data.encode() if isinstance(data, str) else z.read(item))
    out.writestr("ppt/slideLayouts/slideLayout12.xml", lay12)
    out.writestr("ppt/slideLayouts/_rels/slideLayout12.xml.rels", lay7rels)
    out.writestr("ppt/slideLayouts/slideLayout13.xml", lay13)
    out.writestr("ppt/slideLayouts/_rels/slideLayout13.xml.rels", lay7rels)

print("wrote", DST)
