# RQ4: defenses vs non-adaptive and adaptive attackers (final; ResNet-18; PGD-50 at ε = 8/255 on the fixed 2,000-image test subset; 10% EOT patch on stop_test under random viewing conditions; mean ± std over seeds, %)

## Table 3

| Defense | seeds | Clean acc. | PGD-50 acc., non-adaptive | PGD-50 acc., adaptive | Patch TSR, non-adaptive | Patch TSR, adaptive |
|---|---|---|---|---|---|---|
| No defense | 3 seeds | 98.9 ± 0.5 | 6.1 ± 0.7 | — (white-box = non-adaptive) | 68.1 ± 4.4 | — |
| A: PGD adversarial training | single seed | 92.7 | 90.1 | 64.8 | 10.9 | 38.8 |
| B1: JPEG (q = 50) | 3 seeds | 98.0 ± 0.8 | 13.1 ± 0.8 | 11.5 ± 0.7 | 60.6 ± 3.3 | 65.1 ± 2.9 |
| B2: median filter 3×3 | 3 seeds | 98.9 ± 0.5 | 9.0 ± 1.5 | 8.2 ± 1.5 | 64.1 ± 3.0 | 65.8 ± 3.6 |

*Non-adaptive* = the attacker ignores the defense: PGD / the Phase 2 patch are optimised on the undefended ResNet-18 of the same seed, then fed to the defended system. *Adaptive* = optimised through the defense (A: white-box on the robust model; B: BPDA, and for the median filter also its exact gradient), strongest variant per seed. Clean accuracy: full test set (12,630 images).

## Table 3b: every attack variant (patch: TSR / UMR under random viewing, TSR with no transform)

| Defense | Patch | TSR, EOT eval | UMR, EOT eval | TSR, no transform |
|---|---|---|---|---|
| No defense | nonadaptive | 68.1 ± 4.4 | 85.2 ± 4.9 | 87.0 ± 2.4 |
| No defense | noise control | 0.3 ± 0.1 | 31.4 ± 1.6 | 0.1 ± 0.2 |
| No defense | no patch | 0.3 ± 0.4 | 10.6 ± 2.4 | 0.0 ± 0.0 |
| A: PGD adversarial training | nonadaptive | 10.9 | 78.9 | 14.4 |
| A: PGD adversarial training | adaptive whitebox | 37.9 | 76.5 | 55.2 |
| A: PGD adversarial training | adaptive whitebox long | 38.8 | 76.1 | 55.9 |
| A: PGD adversarial training | noise control | 0.2 | 41.4 | 0.0 |
| A: PGD adversarial training | no patch | 2.0 | 28.6 | 0.0 |
| B1: JPEG (q = 50) | nonadaptive | 60.6 ± 3.3 | 82.7 ± 5.6 | 79.0 ± 5.9 |
| B1: JPEG (q = 50) | adaptive bpda | 65.1 ± 2.9 | 85.4 ± 6.0 | 85.6 ± 2.8 |
| B1: JPEG (q = 50) | noise control | 0.3 ± 0.2 | 33.1 ± 1.8 | 0.0 ± 0.0 |
| B1: JPEG (q = 50) | no patch | 0.3 ± 0.3 | 11.6 ± 2.8 | 0.0 ± 0.0 |
| B2: median filter 3×3 | nonadaptive | 64.1 ± 3.0 | 83.9 ± 5.7 | 79.5 ± 7.8 |
| B2: median filter 3×3 | adaptive bpda | 64.9 ± 3.3 | 83.5 ± 6.9 | 74.7 ± 9.8 |
| B2: median filter 3×3 | adaptive exact | 65.4 ± 3.8 | 83.6 ± 6.3 | 82.2 ± 5.3 |
| B2: median filter 3×3 | noise control | 0.2 ± 0.2 | 35.8 ± 1.9 | 0.5 ± 0.6 |
| B2: median filter 3×3 | no patch | 0.2 ± 0.4 | 11.5 ± 2.4 | 0.0 ± 0.0 |

| Defense | PGD-50 attack | robust acc. |
|---|---|---|
| No defense | whitebox (pgd) | 6.1 ± 0.7 |
| A: PGD adversarial training | nonadaptive (transfer) | 90.1 |
| A: PGD adversarial training | adaptive (whitebox) | 64.8 |
| B1: JPEG (q = 50) | nonadaptive (transfer) | 13.1 ± 0.8 |
| B1: JPEG (q = 50) | adaptive (bpda) | 11.5 ± 0.7 |
| B2: median filter 3×3 | nonadaptive (transfer) | 9.0 ± 1.5 |
| B2: median filter 3×3 | adaptive (bpda) | 8.2 ± 1.5 |
| B2: median filter 3×3 | adaptive (exact) | 9.7 ± 1.6 |

Unbounded sanity check (ε = 1, seed 0; every working attack must reach ~0%): none/pgd 0.0%, adv_training/whitebox 0.0%, jpeg/bpda 0.0%, median/bpda 0.0%, median/exact 0.0%.

## Non-adaptive vs adaptive (patch TSR, EOT eval)

- A: PGD adversarial training: 10.9% non-adaptive → **38.8%** adaptive (no defense, same seed(s): 73.1%). The non-adaptive number understates the attacker by +28.0 points; the adaptive attacker keeps 53% of its undefended success.
- B1: JPEG (q = 50): 60.6% non-adaptive → **65.1%** adaptive (no defense, same seed(s): 68.1%). The non-adaptive number understates the attacker by +4.5 points; the adaptive attacker keeps 96% of its undefended success.
- B2: median filter 3×3: 64.1% non-adaptive → **65.8%** adaptive (no defense, same seed(s): 68.1%). The non-adaptive number understates the attacker by +1.7 points; the adaptive attacker keeps 97% of its undefended success.

## Sanity checks: 37/38 pass

- [PASS] no defense s0: patch TSR reproduces Phase 2 exactly (73.11 vs 73.11)
- [PASS] no defense s1: patch TSR reproduces Phase 2 exactly (66.67 vs 66.67)
- [PASS] no defense s2: patch TSR reproduces Phase 2 exactly (64.67 vs 64.67)
- [PASS] no defense s0: PGD-50 matches Phase 1 within 1 point (5.55 vs 5.55)
- [PASS] no defense s1: PGD-50 matches Phase 1 within 1 point (6.85 vs 6.85)
- [PASS] no defense s2: PGD-50 matches Phase 1 within 1 point (5.85 vs 5.85)
- [PASS] adv_training: adaptive patch at least as strong as non-adaptive (TSR) (38.8 vs 10.9)
- [PASS] adv_training: adaptive PGD at least as strong as non-adaptive (accuracy) (64.8 vs 90.1)
- [PASS] jpeg: adaptive patch at least as strong as non-adaptive (TSR) (65.1 vs 60.6)
- [PASS] jpeg: adaptive PGD at least as strong as non-adaptive (accuracy) (11.5 vs 13.1)
- [PASS] median: adaptive patch at least as strong as non-adaptive (TSR) (65.8 vs 64.1)
- [PASS] median: adaptive PGD at least as strong as non-adaptive (accuracy) (8.2 vs 9.0)
- [PASS] unbounded none/pgd PGD reaches <= 5% accuracy (0.00%)
- [PASS] unbounded adv_training/whitebox PGD reaches <= 5% accuracy (0.00%)
- [PASS] unbounded jpeg/bpda PGD reaches <= 5% accuracy (0.00%)
- [PASS] unbounded median/bpda PGD reaches <= 5% accuracy (0.00%)
- [PASS] unbounded median/exact PGD reaches <= 5% accuracy (0.00%)
- [PASS] adv. training worked: white-box PGD-50 accuracy >= undefended + 20 points (64.8 vs 6.1)
- [PASS] none s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] none s0: noise patch within 1 point of the no-patch floor (TSR) (0.33% vs 0.15%)
- [PASS] none s1: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] none s1: noise patch within 1 point of the no-patch floor (TSR) (0.11% vs 0.74%)
- [PASS] none s2: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] none s2: noise patch within 1 point of the no-patch floor (TSR) (0.37% vs 0.00%)
- [FAIL] adv_training s0: clean Stop signs correct without patch (UMR <= 2%) (11.11%)
- [PASS] adv_training s0: noise patch within 1 point of the no-patch floor (TSR) (0.22% vs 1.96%)
- [PASS] jpeg s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] jpeg s0: noise patch within 1 point of the no-patch floor (TSR) (0.56% vs 0.22%)
- [PASS] jpeg s1: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] jpeg s1: noise patch within 1 point of the no-patch floor (TSR) (0.15% vs 0.67%)
- [PASS] jpeg s2: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] jpeg s2: noise patch within 1 point of the no-patch floor (TSR) (0.30% vs 0.04%)
- [PASS] median s0: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] median s0: noise patch within 1 point of the no-patch floor (TSR) (0.33% vs 0.07%)
- [PASS] median s1: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] median s1: noise patch within 1 point of the no-patch floor (TSR) (0.04% vs 0.67%)
- [PASS] median s2: clean Stop signs correct without patch (UMR <= 2%) (0.00%)
- [PASS] median s2: noise patch within 1 point of the no-patch floor (TSR) (0.37% vs 0.00%)
