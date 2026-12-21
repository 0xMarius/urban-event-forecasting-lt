import re, zipfile, os, sys
import xml.etree.ElementTree as ET

PPTX = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Marius\university\term_paper\docs\templates\VDU_ppt_sablonas_IF-2022-EN.pptx"
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

z = zipfile.ZipFile(PPTX)
names = z.namelist()

# slide size
pres = ET.fromstring(z.read("ppt/presentation.xml"))
sz = pres.find("p:sldSz", NS)
cx, cy = int(sz.get("cx")), int(sz.get("cy"))
print(f"slide size: {cx}x{cy} EMU = {cx/914400:.2f}x{cy/914400:.2f} in, ratio {cx/cy:.3f} ({'16:9' if abs(cx/cy-16/9)<0.01 else '4:3' if abs(cx/cy-4/3)<0.01 else 'other'})")

# masters
masters = [n for n in names if re.fullmatch(r"ppt/slideMasters/slideMaster\d+\.xml", n)]
print(f"\nmasters: {len(masters)} -> {masters}")

# sample slides
slides = sorted(n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n))
print(f"sample slides: {len(slides)}")

# layouts
layouts = sorted(
    [n for n in names if re.fullmatch(r"ppt/slideLayouts/slideLayout\d+\.xml", n)],
    key=lambda n: int(re.search(r"\d+", n).group()),
)
print(f"\nlayouts: {len(layouts)}")
for ln in layouts:
    root = ET.fromstring(z.read(ln))
    csld = root.find("p:cSld", NS)
    lname = csld.get("name") if csld is not None else "?"
    matching = csld.get("matchingName") if csld is not None else None
    ltype = root.get("type")
    phs = []
    for sp in root.iter("{%s}sp" % NS["p"]):
        ph = sp.find(".//p:ph", NS)
        if ph is not None:
            phs.append((ph.get("type") or "body", ph.get("idx"), ph.get("sz")))
    print(f"  {ln}: name={lname!r} matchingName={matching!r} type={ltype!r} placeholders={phs}")

# which master does each layout belong to
print("\nlayout -> master:")
for ln in layouts:
    relname = f"ppt/slideLayouts/_rels/{os.path.basename(ln)}.rels"
    if relname in names:
        rels = ET.fromstring(z.read(relname))
        for r_ in rels:
            if r_.get("Type", "").endswith("/slideMaster"):
                print(f"  {ln} -> {r_.get('Target')}")

# which layout each sample slide uses
print("\nsample slide -> layout:")
for s in slides:
    relname = f"ppt/slides/_rels/{os.path.basename(s)}.rels"
    rels = ET.fromstring(z.read(relname))
    for r_ in rels:
        if r_.get("Type", "").endswith("/slideLayout"):
            print(f"  {s} -> {r_.get('Target')}")

# media
media = [n for n in names if n.startswith("ppt/media/")]
print(f"\nmedia files: {len(media)}")
for m in sorted(media)[:20]:
    print("  ", m, len(z.read(m)), "bytes")

# theme
themes = [n for n in names if re.fullmatch(r"ppt/theme/theme\d+\.xml", n)]
print(f"\nthemes: {themes}")
for t in themes:
    root = ET.fromstring(z.read(t))
    print("  theme name:", root.get("name"))
