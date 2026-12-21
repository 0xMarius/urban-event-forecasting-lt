#!/bin/bash
# Multi-horizon experiment, BPC + KET + NOTAM on GPU 1.
cd /workspace/term_paper
mkdir -p logs
export CUDA_VISIBLE_DEVICES=1
for d in bpc ket notam; do
  .venv/bin/python horizon_experiment.py --only $d > logs/horizon_$d.log 2>&1
done
touch logs/HORIZON_OTHERS_DONE
