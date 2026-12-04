#!/usr/bin/env bash
# Phase 2b (follow-up): a stronger 10% patch. Design pre-registered in configs/strong.yaml. Resumable.
#   1. 4 variants (loss x placement) x 3 seeds, optimised on 80% of stop_train, validated on 20%,
#      evaluated on stop_test with the Phase 2 viewing draws        -> results/patch_strong.jsonl
#   2. the same 150 paired Phase 5 approaches with every new patch    -> results/planner.jsonl (attack=...)
#   3. summary table                                                  -> results/tables/rq2b_summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.patch_strong --config configs/patch.yaml configs/strong.yaml
python -m src.planner --config configs/patch.yaml configs/planner.yaml configs/strong.yaml --strong
python -m src.figures --phase 9
