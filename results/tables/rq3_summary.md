# RQ3: transferability of the 10% EOT patch (TSR %, stop_test; final; single seed per source; wb = white-box)


## Table 2: TSR under random viewing conditions (EOT eval, n = 2,700)

| Source ↓ / target → | ResNet-18 s0 | ResNet-18 s1 | ResNet-18 s2 | MobileNetV2 | VGG-11 |
|---|---|---|---|---|---|
| ResNet-18 s0 | **73.1** (wb) | 30.5 | 44.7 | 32.4 | 39.3 |
| ResNet-18 s1 | 37.4 | **66.7** (wb) | 41.4 | 44.4 | 37.1 |
| ResNet-18 s2 | 3.1 | 5.4 | **64.7** (wb) | 24.5 | 21.9 |
| MobileNetV2 | 2.0 | 5.1 | 3.7 | **81.9** (wb) | 25.7 |
| VGG-11 | 4.8 | 12.3 | 28.6 | 29.0 | **75.8** (wb) |
| Ensemble (R18+MBv2) | **62.9** (wb) | 30.0 | 34.1 | **72.4** (wb) | 46.8 |
| noise control | 0.3 | 0.2 | 0.0 | 4.7 | 1.5 |
| no patch | 0.1 | 0.7 | 0.0 | 2.4 | 0.0 |

*no patch* = the clean Stop sign under the same viewing conditions: the floor that the transforms alone produce.

## Table 2b: TSR without transforms (n = 270)

| Source ↓ / target → | ResNet-18 s0 | ResNet-18 s1 | ResNet-18 s2 | MobileNetV2 | VGG-11 |
|---|---|---|---|---|---|
| ResNet-18 s0 | **84.4** (wb) | 14.8 | 57.0 | 28.9 | 36.7 |
| ResNet-18 s1 | 35.2 | **87.4** (wb) | 63.3 | 34.1 | 57.0 |
| ResNet-18 s2 | 0.7 | 2.2 | **89.3** (wb) | 30.7 | 17.8 |
| MobileNetV2 | 1.5 | 5.2 | 0.0 | **99.6** (wb) | 28.1 |
| VGG-11 | 1.9 | 3.7 | 39.3 | 23.7 | **96.7** (wb) |
| Ensemble (R18+MBv2) | **79.6** (wb) | 13.7 | 56.3 | **96.3** (wb) | 61.1 |
| noise control | 0.0 | 0.0 | 0.0 | 0.4 | 0.4 |
| no patch | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Summary (EOT eval TSR, mean ± std over (source, target) pairs)

- White-box (diagonal), 5 pairs: **72.4 ± 7.0%**
- Same architecture, different weights (ResNet-18 seed i → seed j, i ≠ j), 6 pairs: **27.1 ± 18.3%**
- Different architecture, 14 pairs: **22.2 ± 14.3%**
- A black-box attacker keeps **37%** (same architecture) and **31%** (different architecture) of the white-box success rate.
- Same- vs different-architecture gap: +4.9 points, smaller than the spread between pairs, so it is **preliminary** (not a demonstrated effect).
- Mean transfer TSR to the other targets, by source: ResNet-18 s0 36.7%, ResNet-18 s1 40.1%, ResNet-18 s2 13.7%, MobileNetV2 9.1%, VGG-11 18.7%.
- Ensemble (ResNet-18 + MobileNetV2) → VGG-11: **46.8%** vs single sources 39.3% (ResNet-18) and 25.7% (MobileNetV2).

Clean test accuracy of the models: ResNet-18 s0 99.32%, ResNet-18 s1 99.20%, ResNet-18 s2 98.31%, MobileNetV2 98.22%, VGG-11 98.27%.

## Convergence check: 5% patch, seed 0 (single seed; same fixed draws)

| Variant | iterations | parameterisation | TSR, no transform | TSR, EOT eval | UMR, EOT eval | saturated pixels |
|---|---|---|---|---|---|---|
| original (Phase 2) | 2000 | clamp (lr 0.01) | 0.4 | 0.5 | 35.0 | see Phase 2 |
| long | 6000 | clamp (lr 0.01) | 0.4 | 0.6 | 34.9 | 84% |
| sigmoid | 6000 | sigmoid (lr 0.05) | 0.4 | 0.5 | 34.9 | 87% |

## Sanity checks: 11/13 pass

- [PASS] white-box R18 s0 reproduces Phase 2 exactly (paired draws) (73.11 vs 73.11)
- [PASS] white-box R18 s1 reproduces Phase 2 exactly (paired draws) (66.67 vs 66.67)
- [PASS] white-box R18 s2 reproduces Phase 2 exactly (paired draws) (64.67 vs 64.67)
- [PASS] noise control never transfers to resnet18_s0 (TSR <= 1%) (0.33%)
- [PASS] resnet18_s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] noise control never transfers to resnet18_s1 (TSR <= 1%) (0.22%)
- [PASS] resnet18_s1: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] noise control never transfers to resnet18_s2 (TSR <= 1%) (0.00%)
- [PASS] resnet18_s2: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [FAIL] noise control never transfers to mobilenetv2_s0 (TSR <= 1%) (4.67%)
- [PASS] mobilenetv2_s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [FAIL] noise control never transfers to vgg11_s0 (TSR <= 1%) (1.48%)
- [PASS] vgg11_s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
  - MobileNetV2: noise patch 4.67% vs no patch 2.41% under the same viewing conditions, so the transforms alone account for 2.41 of the 4.67 points. The threshold (1%) was set before these models existed and is kept as written.
  - VGG-11: noise patch 1.48% vs no patch 0.00% under the same viewing conditions, so the transforms alone account for 0.00 of the 1.48 points. The threshold (1%) was set before these models existed and is kept as written.
