#!/usr/bin/env bash
# Phase 5 (RQ5): from misclassification to driving behaviour. Every step is resumable.
#   1. Phase 4 follow-up: the adaptive patch against the adversarially trained model, re-run with 3x the
#      iterations (variant whitebox_long), then evaluated -> results/defense.jsonl, Table 3 refreshed
#   2. approach simulator: 3 seeds x 5 patch sizes x k in {1,3,5}, 50 runs each, + harsh-lighting
#      sensitivity                                                -> results/planner.jsonl, traces .npz
#   3. Table 4 + Figs. 5-6                                        -> results/tables/rq5_summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${ADVPATCH_OUT:-.}"
if [ -f "$OUT/checkpoints/resnet18_s0_adv.pt" ]; then
  python -m src.defense_eval --config configs/patch.yaml configs/defense.yaml --stage patch_train --defense adv_training
  python -m src.defense_eval --config configs/patch.yaml configs/defense.yaml --stage patch_eval --defense adv_training
  python -m src.figures --phase 4
else
  echo "!! checkpoints/resnet18_s0_adv.pt not found - skipping the Phase 4 follow-up." >&2
  echo "   On Kaggle: + Add Input -> Notebook Output Files -> the Phase 4 version of this notebook." >&2
fi
python -m src.planner --config configs/patch.yaml configs/planner.yaml
python -m src.figures --phase 5
