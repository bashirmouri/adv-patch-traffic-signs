#!/usr/bin/env bash
# Phase 4 (RQ4): defenses vs non-adaptive and adaptive attackers. Every step is resumable.
#   1. Defense A: PGD adversarial training, ResNet-18 s0 (eps 8/255, alpha 2/255, 7 steps, 15 epochs)
#   2. adaptive patches, patch evaluation, clean accuracy, PGD-50 + unbounded checks -> results/defense.jsonl
#   3. Table 3 + Fig. 4                                                                -> results/tables/rq4_summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.train --config configs/train.yaml --seed 0 --set train.adv=true train.epochs=15
python -m src.defense_eval --config configs/patch.yaml configs/defense.yaml
python -m src.figures --phase 4
