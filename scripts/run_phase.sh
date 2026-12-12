#!/usr/bin/env bash
# One entry point per phase:   bash scripts/run_phase.sh <N>
# The Kaggle runner calls only this, so new phases need a repo change, never a notebook change.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:?usage: run_phase.sh <phase number>}" in
  1) bash scripts/run_baseline.sh ;;
  2) bash scripts/run_patch.sh ;;
  3) bash scripts/run_transfer.sh ;;
  4) bash scripts/run_defense.sh ;;
  5) bash scripts/run_planner.sh ;;
  9) bash scripts/run_strong.sh ;;    # Phase 2b follow-up: stronger 10% patch
  *) echo "Phase $1 has no script yet - pull the latest repo (or it isn't written yet)." >&2; exit 2 ;;
esac
