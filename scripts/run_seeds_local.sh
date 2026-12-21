#!/usr/bin/env bash
# 5-seed horizon-1 stability check (seed 0 reuses results_local/horizon/*_h1.json).
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
mkdir -p logs
for d in bpc ket notam; do
  echo "=== $d start $(date)"
  uv run python horizon_experiment.py --seeds 5 --only $d > logs/seeds_$d.log 2>&1
  echo "=== $d done $(date)"
done
echo "=== nvsc start $(date)"
uv run python horizon_experiment.py --seeds 5 --only nvsc \
  --models XGBoost "Embedding MLP" TabNet FT-Transformer > logs/seeds_nvsc.log 2>&1
echo "=== nvsc done $(date)"
uv run python horizon_experiment.py --seeds 5 --plot-only
echo "=== ALL DONE $(date)"
