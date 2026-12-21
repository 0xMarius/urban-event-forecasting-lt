#!/usr/bin/env bash
# Convert slides.org to slides.pdf via Emacs Org Beamer export.
# Requires Emacs (Org >= 9.6) and a LaTeX distribution (TeX Live or MiKTeX)
# with pdflatex/latexmk on PATH.
# Usage (Git Bash, from anywhere):  bash docs/slides/build_beamer.sh
set -euo pipefail
cd "$(dirname "$0")" && emacs --batch slides.org --eval "(require 'ox-beamer)" -f org-beamer-export-to-pdf
