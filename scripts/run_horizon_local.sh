#!/bin/bash
# Local multi-horizon run: trains only the models missing from results_local/horizon/*.json
# (TabNet + FT-Transformer after the --fast pass). Small panels first, NVSC last.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
mkdir -p logs
for d in bpc ket notam nvsc; do
  echo "=== $d start $(date)"
  uv run python horizon_experiment.py --only $d > logs/horizon_$d.log 2>&1 || echo "!!! $d failed (see logs/horizon_$d.log)"
  echo "=== $d done $(date)"
done
uv run python horizon_experiment.py --plot-only > logs/horizon_plot.log 2>&1
echo "=== ALL DONE $(date)"
