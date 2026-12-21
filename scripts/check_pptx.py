import re, sys, zipfile, os, tempfile
import xml.etree.ElementTree as ET

PPTX = r"C:\Users\Marius\university\term_paper\docs\slides\slides.pptx"
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}

z = zipfile.ZipFile(PPTX)
tmp = tempfile.mkdtemp(prefix="pptx_")
z.extractall(tmp)
print("extracted to", tmp)

names = z.namelist()
slides = sorted(
    [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
    key=lambda n: int(re.search(r"\d+", n).group()),
)
print(f"\nslide count: {len(slides)}")
media = [n for n in names if n.startswith("ppt/media/")]
print(f"media files: {len(media)} -> {[os.path.basename(m) for m in sorted(media)]}")

# map layout files -> layout display name
def layout_name(path):
    root = ET.parse(path).getroot()
    csld = root.find("p:cSld", NS)
    return csld.get("name") if csld is not None else "?"

layout_names = {}
for n in names:
    m = re.fullmatch(r"ppt/slideLayouts/slideLayout(\d+)\.xml", n)
    if m:
        layout_names["slideLayout" + m.group(1)] = layout_name(os.path.join(tmp, n))

print("\nslide layouts used in deck:", {k: v for k, v in sorted(layout_names.items(), key=lambda kv: int(kv[0].replace('slideLayout',''))) if v})

def slide_layout(path):
    relp = os.path.join(os.path.dirname(path), "_rels", os.path.basename(path) + ".rels")
    rroot = ET.parse(relp).getroot()
    for r in rroot:
        if r.get("Type", "").endswith("/slideLayout"):
            base = os.path.basename(r.get("Target"))
            return layout_names.get(base.replace(".xml", ""), base)
    return "?"

def texts(el):
    return "".join(t.text or "" for t in el.iter("{%s}t" % NS["a"]))

print("\n--- per-slide report ---")
for i, s in enumerate(slides, 1):
    path = os.path.join(tmp, s)
    root = ET.parse(path).getroot()
    layout = slide_layout(path)
    # find title placeholder
    title = None
    body_el = None
    n_bullets = 0
    n_rows_tbl = 0
    bold_txt = []
    for sp in root.iter("{%s}sp" % NS["p"]):
        ph = sp.find(".//p:ph", NS)
        txt = texts(sp)
        if ph is not None and ph.get("type") in ("title", "ctrTitle"):
            title = txt
        elif ph is not None and ph.get("type") == "subTitle":
            title = (title or "") + " | subtitle: " + txt
        else:
            # count paragraphs with text as bullet-ish lines
            for para in sp.iter("{%s}p" % NS["a"]):
                pt = texts(para).strip()
                if pt:
                    n_bullets += 1
    for tbl in root.iter("{%s}tbl" % NS["a"]):
        n_rows_tbl += 1
        for r in tbl.iter("{%s}r" % NS["a"]):
            rpr = r.find("{%s}rPr" % NS["a"])
            if rpr is not None and rpr.get("b") == "1":
                bold_txt.append(texts(r))
    print(f"{i:2d}. layout={layout!r:22} title={title!r}  body_lines={n_bullets} tables={n_rows_tbl} bold={bold_txt}")

# check a:blip image embeds per slide
print("\n--- images per slide ---")
for i, s in enumerate(slides, 1):
    path = os.path.join(tmp, s)
    root = ET.parse(path).getroot()
    blips = [b.get("{%s}embed" % NS["r"]) for b in root.iter("{%s}blip" % NS["a"])]
    if blips:
        print(f"{i:2d}. {len(blips)} image(s)")
