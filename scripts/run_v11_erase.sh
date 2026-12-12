#!/usr/bin/env bash
# v1.1, OPTIONAL (H11): ResNet-18 s0-2 retrained with occlusion augmentation (noise-filled rectangles),
# then grey / noise 10% patches and a fresh 10% EOT patch against each.  Resumable.  -> results/v11.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.followup --config configs/train.yaml configs/patch.yaml configs/v11.yaml --stage erase
python -m src.figures --phase 10
