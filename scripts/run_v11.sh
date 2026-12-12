#!/usr/bin/env bash
# v1.1 follow-up (design + hypotheses H6-H11 pre-registered in NOTES.md, commit f5de7f4). Every step resumable.
#   1. resolution-adaptive 10% patch per seed (attacker who knows about Stop memory) + per-image eval
#                                                                  -> results/patches/10pct_s*_far.pt, v11.jsonl
#   2. simulator: shrink (v1.0) vs detector-crop distance model x {adv, grey, noise, far} patches x
#      {no memory, latch} x k; d_ref sensitivity; robust model in the loop; false stops on non-Stop signs
#                                                                  -> results/v11.jsonl, examples/v11_traces.npz
#   3. summary                                                     -> results/tables/v11_summary.md
# Needs checkpoints/resnet18_s{0,1,2}.pt and checkpoints/resnet18_s0_adv.pt (Phase 4 output) as inputs.
# Optional H11 (occlusion-augmented retraining, ~45 min more): bash scripts/run_phase.sh 11
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${ADVPATCH_OUT:-.}"
if [ ! -f "$OUT/checkpoints/resnet18_s0_adv.pt" ]; then
  echo "!! checkpoints/resnet18_s0_adv.pt not found (needed for the pre-registered robust-model rows)." >&2
  echo "   On Kaggle: + Add Input -> Notebook Output Files -> the Phase 4 (or Phase 5) version of this notebook." >&2
  exit 1
fi
echo "found checkpoints/resnet18_s0_adv.pt"
python -m src.followup --config configs/patch.yaml configs/planner.yaml configs/v11.yaml --stage far
python -m src.planner --config configs/patch.yaml configs/planner.yaml configs/v11.yaml --v11
python -m src.figures --phase 10
