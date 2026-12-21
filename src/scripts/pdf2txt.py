import sys
from pathlib import Path

import pymupdf

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/txt")
out.mkdir(parents=True, exist_ok=True)

for pdf in sorted(src.rglob("*.pdf")):
    target = out / pdf.relative_to(src).with_suffix(".txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as doc:
        text = "\n".join(page.get_text() for page in doc)
    target.write_text(text, encoding="utf-8")
    print(f"{pdf} -> {target} ({len(text)} chars)")