#!/usr/bin/env bash
# Phase 2 (RQ2), end to end. Resumable: existing patches are skipped; eval rows are
# append-only and the figure script keeps the latest row per setting.
#   1. 12 EOT patches (4 sizes x 3 seeds) + 3 no-EOT ablation patches -> results/patches/
#   2. evaluation on stop_test (controls, EOT, per-transform, sweeps)   -> results/patch.jsonl
#   3. sanity checks, Table 1, Figs. 2-3                                -> results/tables/rq2_summary.md, figures/
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.patch   --config configs/patch.yaml --stage train
python -m src.patch   --config configs/patch.yaml --stage eval
python -m src.figures --phase 2
