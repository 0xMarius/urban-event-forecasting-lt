#!/usr/bin/env bash
# Convert slides.md to slides.pptx (PowerPoint, 39 slides).
# Usage (Git Bash, from anywhere):  bash docs/slides/build_pptx.sh
# figures/nvsc_correlations.png is drawn by make_slide_figures.py (rerun it if nvsc.csv changes).
set -euo pipefail
cd "$(dirname "$0")"
PANDOC="${PANDOC:-../../tools/pandoc/pandoc-3.13/pandoc.exe}"
"$PANDOC" slides.md -t pptx --slide-level=1 --resource-path=.:../.. \
  --reference-doc=vdu_reference.pptx -o slides.pptx
# Lay out titles, text, tables and pictures on one grid (see polish_pptx.py).
uv run --quiet --with python-pptx --with pillow python polish_pptx.py slides.pptx
echo "wrote $(pwd)/slides.pptx"
