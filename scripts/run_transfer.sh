#!/usr/bin/env bash
# Phase 3 (RQ3) + the Phase 2 convergence check. Every step is resumable.
#   1. train MobileNetV2 and VGG-11 (seed 0, 15 epochs)      -> checkpoints/, results/train.jsonl
#   2. 10% EOT patches on them + ensemble; transfer matrix    -> results/patches/, results/transfer.jsonl
#   3. 5% convergence check (3x iterations; sigmoid param)    -> results/convergence.jsonl
#   4. Table 2 + convergence table                            -> results/tables/rq3_summary.md
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.train --config configs/train.yaml --seed 0 --set train.model=mobilenetv2 train.epochs=15
python -m src.train --config configs/train.yaml --seed 0 --set train.model=vgg11 train.epochs=15
python -m src.transfer --config configs/patch.yaml configs/transfer.yaml
python -m src.patch --config configs/patch.yaml configs/convergence.yaml --stage convergence
python -m src.figures --phase 3
