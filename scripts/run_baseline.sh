#!/usr/bin/env bash
# Phase 1 (RQ1), end to end. Every step is resumable: re-run after a disconnect.
#   1. train ResNet-18 for seeds 0,1,2        -> checkpoints/resnet18_s{0,1,2}.pt, results/train.jsonl
#   2. FGSM / PGD-10 / PGD-50 epsilon sweep    -> results/eps_sweep.jsonl, results/examples/fig1b_examples.npz
#   3. sanity checks, RQ1 table, Fig. 1, 1b    -> results/tables/rq1_summary.md, figures/fig1_*.pdf/png
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.train     --config configs/train.yaml
python -m src.eps_sweep --config configs/eps_sweep.yaml
python -m src.figures   --phase 1
