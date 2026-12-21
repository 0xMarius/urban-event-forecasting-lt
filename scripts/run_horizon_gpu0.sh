#!/bin/bash
# Multi-horizon experiment, NVSC only (the big panel) on GPU 0.
# Copy results_local/horizon/*.json back afterwards and run
#   uv run python horizon_experiment.py --plot-only
cd /workspace/term_paper
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 .venv/bin/python horizon_experiment.py --only nvsc > logs/horizon_nvsc.log 2>&1
touch logs/HORIZON_NVSC_DONE
