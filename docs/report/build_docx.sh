#!/usr/bin/env bash
# Convert report.adoc to report.docx in the VDU template layout
# (needs pandoc >= 3.8.3 for the AsciiDoc reader, and uv for the post-processing step).
# Usage (Git Bash, from anywhere):  bash docs/report/build_docx.sh [output.docx]
#   (default output: docs/report/report.docx; close it in Word/ONLYOFFICE first)
#
# 1. pandoc: body text with the template's styles (reference doc), CONTENT table
#    of contents, real page breaks and unnumbered Abstract/appendix headings (pagebreak.lua);
# 2. apply_template.py: the template's cover page, abstract and santrauka tables,
#    bordered tables and caption format.
# Appendix C shows the signed topic document as images (appendix/*.png), rendered from
# docs/admin/Topic-formalization-1-signed-term.pdf; re-render them if that PDF changes.
# Open the result in Word and update fields (F9) to fill the table of contents and page count.
set -euo pipefail
OUT="$(realpath -m "${1:-$(dirname "$0")/report.docx}")"
cd "$(dirname "$0")"
PANDOC="${PANDOC:-../../tools/pandoc/pandoc-3.13/pandoc.exe}"
TEMPLATE="../templates/reportTemplate-bachelor-EN-2021 (1).docx"
"$PANDOC" report.adoc -f asciidoc -t docx+native_numbering \
  -o "$OUT" \
  --reference-doc="$TEMPLATE" \
  --toc --toc-depth=2 -M toc-title=CONTENT \
  --resource-path=../.. \
  --lua-filter=pagebreak.lua
uv run --with python-docx python apply_template.py "$OUT"
echo "wrote $OUT"
