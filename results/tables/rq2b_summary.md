# Phase 2b: a stronger 10% patch (final; ResNet-18 seeds 0, 1, 2, white-box; 3000 iterations, cosine lr decay; optimised on 80% of stop_train, selected on the other 20%; stop_test with the SAME viewing draws as Phase 2; mean ± std over seeds, %)

Pre-registered in `configs/strong.yaml` before the run: per placement, the variant with the higher mean validation EOT TSR is the headline; all four variants are reported. The Phase 2 result (68.1%) remains the pre-registered H2 result.

## Headline

| Threat model | Attack | TSR, EOT eval | TSR, no transform | UMR, EOT eval |
|---|---|---|---|---|
| Phase 2 (random placement) | Phase 2 patch (log-prob, constant lr, 2,000 it.) | 68.1 ± 4.4 | 87.0 ± 2.4 | 85.2 ± 4.9 |
| random placement (PDF) | **logprob_random** (selected on validation) | **68.8 ± 5.1** | 86.9 ± 1.3 | 85.6 ± 5.3 |
| attacker-chosen placement (centre ± 3 px) | **logprob_fixed** (selected on validation) | **84.1 ± 3.1** | 99.6 ± 0.4 | 96.7 ± 2.2 |

## Every variant

| Variant | Loss | Placement | Validation TSR, EOT | Test TSR, EOT | Test TSR, no transform | Test UMR, EOT |
|---|---|---|---|---|---|---|
| logprob_random ✓ | logprob | random | 64.2 ± 4.7 | 68.8 ± 5.1 | 86.9 ± 1.3 | 85.6 ± 5.3 |
| margin_random | margin | random | 63.4 ± 3.5 | 68.2 ± 3.1 | 88.5 ± 0.7 | 86.6 ± 5.4 |
| logprob_fixed ✓ | logprob | fixed | 85.2 ± 3.1 | 84.1 ± 3.1 | 99.6 ± 0.4 | 96.7 ± 2.2 |
| margin_fixed | margin | fixed | 84.2 ± 3.1 | 83.0 ± 3.1 | 100.0 ± 0.0 | 96.9 ± 2.1 |

## References and controls on stop_test (TSR, EOT eval)

| Patch | at random placement | at attacker-chosen placement |
|---|---|---|
| Phase 2 patch (not re-optimised) | 68.1 ± 4.4 | 81.8 ± 3.4 |
| random-noise patch | 0.3 ± 0.1 | 0.2 ± 0.1 |
| no patch | 0.3 ± 0.4 | 0.3 ± 0.4 |

## Effects (test TSR, EOT eval; difference per seed, then mean ± std)

- margin vs log-prob loss: random placement -0.6 ± 2.0, attacker-chosen placement -1.1 ± 0.1 points
- attacker-chosen vs random placement: log-prob 15.3 ± 2.6, margin 14.8 ± 1.4 points
- cosine lr + 3,000 it. on 80% of stop_train vs Phase 2 (same loss and placement): 0.7 ± 0.7 points

## Behaviour: the same 150 paired approaches (Phase 5 simulator), 10% patch

| Attack | stop failure, k=1 | stop failure, k=5 | speed at line, k=1 (km/h) |
|---|---|---|---|
| Phase 2 patch | 93.3 ± 1.2 | 92.7 ± 1.2 | 60.1 ± 1.9 |
| logprob_random | 93.3 ± 1.2 | 92.7 ± 1.2 | 60.4 ± 2.5 |
| margin_random | 94.0 ± 0.0 | 92.7 ± 1.2 | 60.9 ± 2.4 |
| logprob_fixed | 100.0 ± 0.0 | 99.3 ± 1.2 | 67.0 ± 1.9 |
| margin_fixed | 100.0 ± 0.0 | 100.0 ± 0.0 | 67.4 ± 0.9 |

## Sanity checks: 9/9 pass

- [PASS] s0: Phase 2 patch re-evaluated by the new code reproduces Phase 2 exactly (73.11 vs 73.11)
- [PASS] s1: Phase 2 patch re-evaluated by the new code reproduces Phase 2 exactly (66.67 vs 66.67)
- [PASS] s2: Phase 2 patch re-evaluated by the new code reproduces Phase 2 exactly (64.67 vs 64.67)
- [PASS] logprob_random: test result for every seed (3/3)
- [PASS] margin_random: test result for every seed (3/3)
- [PASS] logprob_fixed: test result for every seed (3/3)
- [PASS] margin_fixed: test result for every seed (3/3)
- [PASS] random placement: noise patch within 1 point of the no-patch floor (TSR) (0.27% vs 0.30%)
- [PASS] fixed placement: noise patch within 1 point of the no-patch floor (TSR) (0.23% vs 0.30%)
