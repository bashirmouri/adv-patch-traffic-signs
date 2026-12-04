#!/usr/bin/env bash
# Regenerate EVERY figure and summary table from the committed results/*.jsonl (no GPU, ~1 min).
#   figures/fig{1,1b,2,3,4,5,6}_*.pdf|png   results/tables/rq{1,2,2b,3,4,5}_summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
for phase in 1 2 3 4 5 9; do      # 9 = Phase 2b (stronger-patch follow-up)
  python -m src.figures --phase "$phase" > /dev/null
  echo "phase $phase: done"
done
