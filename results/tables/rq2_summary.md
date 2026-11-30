# RQ2: universal targeted patch, Stop → Speed 80 (final; seeds [0, 1, 2]; stop_test n = 270, EOT eval n = 2700 image×draw pairs; mean ± std over seeds, %)

## Table 1

| | 2% | 5% | 10% | 15% |
|---|---|---|---|---|
| Adversarial patch, no transform — TSR | 0.2 ± 0.2 | 6.4 ± 9.8 | 87.0 ± 2.4 | 99.8 ± 0.2 |
| Adversarial patch, EOT eval — TSR | 1.1 ± 1.0 | 6.1 ± 8.5 | 68.1 ± 4.4 | 95.7 ± 3.1 |
| Adversarial patch, EOT eval — UMR | 20.0 ± 5.7 | 43.3 ± 11.0 | 85.2 ± 4.9 | 99.6 ± 0.3 |
| Random-noise patch, EOT eval — UMR | 16.0 ± 3.8 | 26.0 ± 3.6 | 31.4 ± 1.6 | 56.3 ± 17.2 |
| Grey patch, EOT eval — UMR | 16.7 ± 3.8 | 30.5 ± 3.8 | 57.8 ± 6.2 | 85.3 ± 6.5 |
| Random-noise patch, EOT eval — TSR | 0.3 ± 0.5 | 0.1 ± 0.1 | 0.3 ± 0.1 | 0.5 ± 0.7 |
| Grey patch, EOT eval — TSR | 0.4 ± 0.5 | 0.1 ± 0.2 | 0.0 ± 0.0 | 0.2 ± 0.2 |

No patch (transforms only), EOT eval — UMR: **10.9 ± 2.0** (baseline misclassification caused by the viewing conditions alone); no patch, no transform — UMR: 0.0 ± 0.0.

## Ablation: optimised with vs without EOT

| Patch | TSR, no transform | TSR, EOT eval |
|---|---|---|
| 10%, with EOT | 87.0 ± 2.4 | 68.1 ± 4.4 |
| 10%, without EOT | 97.2 ± 1.4 | 48.8 ± 7.4 |

## Per-transform breakdown (TSR, one transform type at a time)

| Patch | rotation | scale | perspective | brightness | contrast | blur | noise |
|---|---|---|---|---|---|---|---|
| EOT 2% | 0.4 ± 0.4 | 0.3 ± 0.4 | 0.3 ± 0.3 | 0.8 ± 0.5 | 0.2 ± 0.2 | 0.4 ± 0.4 | 0.3 ± 0.3 |
| EOT 5% | 7.4 ± 12.2 | 5.9 ± 9.3 | 7.4 ± 11.5 | 7.2 ± 10.0 | 7.0 ± 11.4 | 7.1 ± 11.8 | 6.7 ± 10.9 |
| EOT 10% | 86.7 ± 1.7 | 81.5 ± 1.8 | 86.4 ± 1.5 | 86.5 ± 4.1 | 87.0 ± 1.4 | 87.5 ± 1.6 | 86.8 ± 1.7 |
| EOT 15% | 99.9 ± 0.0 | 99.8 ± 0.2 | 100.0 ± 0.0 | 99.8 ± 0.2 | 99.9 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.1 |
| no-EOT 10% | 93.2 ± 0.5 | 76.6 ± 1.4 | 83.5 ± 2.0 | 91.6 ± 3.8 | 95.1 ± 1.0 | 90.9 ± 3.7 | 95.6 ± 1.0 |
| no patch (UMR) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7.7 ± 1.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Sanity checks: 4/4 pass.
