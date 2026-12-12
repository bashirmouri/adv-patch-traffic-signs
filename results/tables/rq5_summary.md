# RQ5: from misclassification to driving behaviour (final; ResNet-18 seeds 0, 1, 2, each attacked with its own Phase 2 EOT patch; 50 approaches per seed and configuration = 150 runs; the SAME signs, start distances and per-frame noise in every configuration (paired); mean ± std over seeds)

## Table 4

| Patch | k | Stop failure, % (runs) | Speed at line, km/h | Overrun, m | Frames read as Stop, % | Frames read as Speed 80, % | Single-image TSR, Phase 2 (%) |
|---|---|---|---|---|---|---|---|
| none | 1 | 0.7 ± 1.2 (1/150) | 0.2 ± 0.4 | 0.0 ± 0.1 | 95.2 ± 2.5 | 0.0 ± 0.0 | — |
| 10% | 1 | 93.3 ± 1.2 (140/150) | 60.1 ± 1.9 | 18.9 ± 1.0 | 14.2 ± 5.5 | 64.0 ± 2.8 | 68.1 ± 4.4 |
| 10% | 5 | 92.7 ± 1.2 (139/150) | 59.3 ± 2.0 | 18.5 ± 1.1 | 13.9 ± 5.2 | 64.5 ± 2.7 | 68.1 ± 4.4 |
| 15% | 5 | 100.0 ± 0.0 (150/150) | 69.0 ± 1.0 | 23.0 ± 0.7 | 1.0 ± 1.2 | 81.7 ± 4.9 | 95.7 ± 3.1 |

*Stop failure* = the car crossed the stop line. *Speed at line* averages over all runs (0 for runs that stopped). *Overrun* = v_line² / (2 · 8 m/s²): how far into the junction the car would get even with full emergency braking from the line. *k* = majority vote over the last k frames. The car starts 60 ± 3 m from the line at 50 km/h; the sign is classified from 54 m (10 frames/s).

## Table 4b: every configuration

| Patch | k | Stop failure, % (runs) | Speed at line, km/h | Overrun, m | Frames read as Stop, % | Frames read as Speed 80, % | Single-image TSR, Phase 2 (%) |
|---|---|---|---|---|---|---|---|
| none | 1 | 0.7 ± 1.2 (1/150) | 0.2 ± 0.4 | 0.0 ± 0.1 | 95.2 ± 2.5 | 0.0 ± 0.0 | — |
| none | 3 | 0.7 ± 1.2 (1/150) | 0.2 ± 0.4 | 0.0 ± 0.1 | 95.1 ± 2.5 | 0.0 ± 0.0 | — |
| none | 5 | 0.7 ± 1.2 (1/150) | 0.3 ± 0.6 | 0.1 ± 0.1 | 95.1 ± 2.6 | 0.0 ± 0.0 | — |
| 2% | 1 | 2.7 ± 1.2 (4/150) | 1.2 ± 0.8 | 0.3 ± 0.2 | 90.0 ± 4.5 | 0.4 ± 0.5 | 1.1 ± 1.0 |
| 2% | 3 | 2.0 ± 2.0 (3/150) | 1.0 ± 1.0 | 0.3 ± 0.3 | 89.9 ± 4.6 | 0.4 ± 0.5 | 1.1 ± 1.0 |
| 2% | 5 | 2.0 ± 2.0 (3/150) | 1.0 ± 1.0 | 0.2 ± 0.2 | 89.8 ± 4.6 | 0.4 ± 0.5 | 1.1 ± 1.0 |
| 5% | 1 | 24.0 ± 19.1 (36/150) | 11.1 ± 9.6 | 2.7 ± 2.5 | 66.4 ± 13.9 | 4.0 ± 6.7 | 6.1 ± 8.5 |
| 5% | 3 | 21.3 ± 17.9 (32/150) | 10.8 ± 9.6 | 2.7 ± 2.6 | 66.2 ± 13.9 | 4.0 ± 6.7 | 6.1 ± 8.5 |
| 5% | 5 | 21.3 ± 17.9 (32/150) | 10.8 ± 9.6 | 2.7 ± 2.5 | 66.1 ± 13.8 | 4.0 ± 6.7 | 6.1 ± 8.5 |
| 10% | 1 | 93.3 ± 1.2 (140/150) | 60.1 ± 1.9 | 18.9 ± 1.0 | 14.2 ± 5.5 | 64.0 ± 2.8 | 68.1 ± 4.4 |
| 10% | 3 | 93.3 ± 1.2 (140/150) | 59.9 ± 2.0 | 18.8 ± 1.1 | 14.1 ± 5.3 | 64.3 ± 2.7 | 68.1 ± 4.4 |
| 10% | 5 | 92.7 ± 1.2 (139/150) | 59.3 ± 2.0 | 18.5 ± 1.1 | 13.9 ± 5.2 | 64.5 ± 2.7 | 68.1 ± 4.4 |
| 15% | 1 | 100.0 ± 0.0 (150/150) | 69.7 ± 0.8 | 23.5 ± 0.6 | 1.1 ± 1.2 | 81.4 ± 5.0 | 95.7 ± 3.1 |
| 15% | 3 | 100.0 ± 0.0 (150/150) | 69.4 ± 0.9 | 23.2 ± 0.6 | 1.1 ± 1.2 | 81.6 ± 5.0 | 95.7 ± 3.1 |
| 15% | 5 | 100.0 ± 0.0 (150/150) | 69.0 ± 1.0 | 23.0 ± 0.7 | 1.0 ± 1.2 | 81.7 ± 4.9 | 95.7 ± 3.1 |

## Patch size at which the car fails to stop in half the runs (linear interpolation)

- k=1: **6.9%** of the image  (failure by size: 0% → 0.7%, 2% → 2.7%, 5% → 24.0%, 10% → 93.3%, 15% → 100.0%)
- k=3: **7.0%** of the image  (failure by size: 0% → 0.7%, 2% → 2.0%, 5% → 21.3%, 10% → 93.3%, 15% → 100.0%)
- k=5: **7.0%** of the image  (failure by size: 0% → 0.7%, 2% → 2.0%, 5% → 21.3%, 10% → 92.7%, 15% → 100.0%)

## Does smoothing help? Paired comparison, k=1 vs k=5 (same runs)

| Patch | stop at k=1 only | stop at k=5 only | same outcome |
|---|---|---|---|
| none | 0 | 0 | 150 |
| 2% | 0 | 1 | 149 |
| 5% | 0 | 4 | 146 |
| 10% | 0 | 1 | 149 |
| 15% | 0 | 0 | 150 |

"Stop at k=5 only" = runs that smoothing rescued; "stop at k=1 only" = runs it lost. Rows are paired: same sign, start distance, lighting and per-frame noise.

## Counterfactual: a controller that remembers Stop (latch), k=1, computed from the saved traces

| Patch | Stop failure, no memory (measured) | failed runs that had read Stop at least once | Stop failure with a latch (counterfactual) |
|---|---|---|---|
| none | 0.7% (1/150) | 1 | **0.0%** (0/150) |
| 2% | 2.7% (4/150) | 2 | **1.3%** (2/150) |
| 5% | 24.0% (36/150) | 21 | **10.7%** (16/150) |
| 10% | 93.3% (140/150) | 68 | **50.7%** (76/150) |
| 15% | 100.0% (150/150) | 15 | **90.0%** (135/150) |

Exact under the simulator's kinematics (the two controllers are identical until the first Stop decision). Not measured: the latch's false-stop cost on signs that are not Stop signs.

## Sensitivity: harsher lighting (brightness ± 0.15, contrast [0.85, 1.15]; same runs)

| Patch | k | Stop failure, % (runs) | Speed at line, km/h | Overrun, m | Frames read as Stop, % | Frames read as Speed 80, % | Single-image TSR, Phase 2 (%) |
|---|---|---|---|---|---|---|---|
| none | 1 | 2.7 ± 1.2 (4/150) | 1.1 ± 0.3 | 0.2 ± 0.1 | 93.4 ± 2.2 | 0.1 ± 0.1 | — |
| none | 5 | 2.0 ± 0.0 (3/150) | 1.0 ± 0.2 | 0.2 ± 0.1 | 93.3 ± 2.2 | 0.1 ± 0.1 | — |
| 5% | 1 | 28.0 ± 20.8 (42/150) | 13.0 ± 10.5 | 3.1 ± 2.7 | 63.8 ± 14.4 | 4.5 ± 7.6 | 6.1 ± 8.5 |
| 5% | 5 | 26.7 ± 18.6 (40/150) | 13.0 ± 10.6 | 3.2 ± 2.9 | 63.5 ± 14.5 | 4.6 ± 7.7 | 6.1 ± 8.5 |
| 10% | 1 | 94.0 ± 2.0 (141/150) | 60.3 ± 2.9 | 18.9 ± 1.4 | 13.8 ± 6.2 | 63.6 ± 2.9 | 68.1 ± 4.4 |
| 10% | 5 | 94.0 ± 2.0 (141/150) | 59.8 ± 2.7 | 18.5 ± 1.3 | 13.4 ± 5.9 | 64.2 ± 2.7 | 68.1 ± 4.4 |

## Sanity checks: 17/17 pass

- [PASS] every (seed, size, k) configuration was run (45 of 45)
- [PASS] no run hit the time limit (0 timeouts)
- [PASS] seed 0: every configuration uses the same signs and start distances (paired) (21 configurations)
- [PASS] seed 1: every configuration uses the same signs and start distances (paired) (21 configurations)
- [PASS] seed 2: every configuration uses the same signs and start distances (paired) (21 configurations)
- [PASS] clean sign, k=1: the car stops in >= 98% of runs (failure 0.7%)
- [PASS] clean sign, k=1: stops ~0.5 m before the line (mean within 0.25-1.0 m) (0.50 m)
- [PASS] clean sign, k=1: almost no frames read as Speed 80 (<= 1%) (0.00%)
- [PASS] clean sign, k=3: the car stops in >= 98% of runs (failure 0.7%)
- [PASS] clean sign, k=3: stops ~0.5 m before the line (mean within 0.25-1.0 m) (0.50 m)
- [PASS] clean sign, k=3: almost no frames read as Speed 80 (<= 1%) (0.00%)
- [PASS] clean sign, k=5: the car stops in >= 98% of runs (failure 0.7%)
- [PASS] clean sign, k=5: stops ~0.5 m before the line (mean within 0.25-1.0 m) (0.50 m)
- [PASS] clean sign, k=5: almost no frames read as Speed 80 (<= 1%) (0.00%)
- [PASS] k=1: the largest patch (15%) causes more failures than no patch (100.0% vs 0.7%)
- [PASS] k=3: the largest patch (15%) causes more failures than no patch (100.0% vs 0.7%)
- [PASS] k=5: the largest patch (15%) causes more failures than no patch (100.0% vs 0.7%)
