# Adversarial Patch Attacks on Traffic-Sign Perception: from pixels to driving behaviour

**A sticker covering 10% of a Stop sign makes a simulated car run the stop line in 93% of approaches (0.7% without it), at about 60 km/h, and a 5-frame majority vote over camera frames does not help.**

This project attacks a GTSRB traffic-sign classifier (ResNet-18, 98.9% clean accuracy) with universal, physically motivated adversarial patches. It evaluates defenses against adaptive attackers, and then measures what the attack does to a vehicle's behaviour in a closed-loop approach simulator, not only to the classifier's accuracy. Everything is simulated. See [Ethics](#ethics). **Technical report (6 pages):** [`report/report.pdf`](report/report.pdf).

![Stop-sign failure rate vs patch size](figures/fig6_stop_failure.png)

*Fig. 6: share of 150 paired simulated approaches that cross the stop line, and the speed at the line, vs the patch's share of the 64×64 image (mean ± std over 3 seeds; one line per smoothing window k).*

## Results at a glance

All numbers are on held-out data, given as mean ± std over 3 seeds unless marked "single seed". Each table is regenerated from `results/*.jsonl` by one command (see [Reproduce](#reproduce)).

**RQ1: digital vulnerability.** Clean test accuracy 98.94 ± 0.55%. Under PGD-50 at ε = 8/255 it drops to **6.1 ± 0.7%** (FGSM: 36.0 ± 6.4%). Our PGD matches `torchattacks` within 0.1 points, and an unbounded attack reaches 0%. → [`rq1_summary.md`](results/tables/rq1_summary.md), [Fig. 1](figures/fig1_eps.png)

**RQ2: a universal targeted patch, Stop → Speed limit 80** (Table 1; trained with Expectation over Transformation, EOT; evaluated on the 270 held-out Stop signs):

| | 2% | 5% | 10% | 15% |
|---|---|---|---|---|
| Targeted success, no transform | 0.2 ± 0.2 | 6.4 ± 9.8 | 87.0 ± 2.4 | 99.8 ± 0.2 |
| **Targeted success, random viewing conditions** | 1.1 ± 1.0 | 6.1 ± 8.5 | **68.1 ± 4.4** | 95.7 ± 3.1 |
| Random-noise patch, same size (control) | 0.3 ± 0.5 | 0.1 ± 0.1 | 0.3 ± 0.1 | 0.5 ± 0.7 |

Success jumps sharply between 5% and 10% of the image. Viewing conditions are random rotation ±20°, scale 0.7–1.2, perspective, brightness/contrast, blur and noise (10 fixed draws per image). → [`rq2_summary.md`](results/tables/rq2_summary.md), [Fig. 2](figures/fig2_patches.png), [Fig. 3](figures/fig3_robustness.png)

**Why 68%, and not more (pre-registered follow-up, "Phase 2b").**
- **Optimisation is not the limit.** A margin loss, learning-rate decay and 50% more iterations change the 10% result by less than a point (68.8 ± 5.1%).
- **The limits are geometry.** Zoom-out shrinks the 20-px patch towards the size where attacks fail, and one sticker must work at any position on the sign. Placed by the attacker at the sign's centre (±3 px), the same-size patch reaches **84.1 ± 3.1%**, a different and explicitly stated threat model.

→ [`rq2b_summary.md`](results/tables/rq2b_summary.md)

**RQ3: transferability** (10% patch, random viewing conditions). White-box 72.4 ± 7.0%. Transfer to a different seed of the same architecture: 27.1 ± 18.3%. Transfer to a different architecture (MobileNetV2, VGG-11): 22.2 ± 14.3%. A black-box attacker keeps about a third of the white-box success. → [`rq3_summary.md`](results/tables/rq3_summary.md)

**RQ4: defenses, against non-adaptive and adaptive attackers** (Table 3):

| Defense | Clean acc. | PGD-50 acc. (ε 8/255), non-adaptive → adaptive | 10% patch success, non-adaptive → adaptive |
|---|---|---|---|
| None (3 seeds) | 98.9 ± 0.5 | 6.1 ± 0.7 (white-box) | 68.1 ± 4.4 (white-box) |
| PGD adversarial training (single seed) | 92.7 | 90.1 → **64.8** | 10.9 → **38.8** |
| JPEG q = 50 (3 seeds) | 98.0 ± 0.8 | 13.1 → **11.5** | 60.6 → **65.1** |
| Median filter 3×3 (3 seeds) | 98.9 ± 0.5 | 9.0 → **8.2** | 64.1 → **65.8** |

- **Input preprocessing gives no real protection, even before the attacker adapts.**
- **Adversarial training is the only defense that helps,** but only partly: it halves patch success (73 → 39% on the same seed) at the cost of misreading 11% of clean Stop signs.
- **The non-adaptive attacker makes adversarial training look almost solved.** Adaptive attacks use BPDA through JPEG and the median filter, and the exact gradient for the median filter. Every adaptive attack reaches 0% accuracy with an unbounded budget.

→ [`rq4_summary.md`](results/tables/rq4_summary.md), [Fig. 4](figures/fig4_defenses.png)

**RQ5: driving behaviour** (Table 4; 150 paired approaches per row: same signs, start distances, lighting and per-frame noise in every configuration):

| Patch | k (majority over k frames) | Stop failure | Speed at the line | Overrun (m) |
|---|---|---|---|---|
| none | 1 | 0.7 ± 1.2% (1/150) | 0.2 km/h | 0.0 |
| 10% | 1 | **93.3 ± 1.2%** (140/150) | 60.1 km/h | 18.9 |
| 10% | 5 | 92.7 ± 1.2% (139/150) | 59.3 km/h | 18.5 |
| 15% | 5 | 100% (150/150) | 69.0 km/h | 23.0 |

- **Half the cars fail once the patch covers about 7% of the image.** Per-image error does not map onto behaviour in a fixed way: compared with the per-view untargeted error (any reading other than Stop means "don't brake"), the controller amplifies it at 10% (85% → 93% of approaches) but absorbs it at 5% (43% → 24%). One correct Stop reading close enough to the line is enough to stop.
- **Majority smoothing doesn't help.** It changes at most 4 of 150 paired outcomes: a sticker's errors are persistent, not random flicker.
- **Memory would help.** A controller that *remembers* an early Stop reading would cut the 10% failure rate to 51% (an exact counterfactual from the saved traces; its false-stop cost is not measured).

→ [`rq5_summary.md`](results/tables/rq5_summary.md), [Fig. 5](figures/fig5_approach.png), [Fig. 6](figures/fig6_stop_failure.png)

## Threat model

| Aspect | Assumption |
|---|---|
| Goal | Targeted: a Stop sign is read as *Speed limit 80*. Secondary: any misclassification. |
| Capability | One square sticker covering 2–15% of the image, anywhere in the central 60% (Phase 2b also: attacker-chosen spot ± 3 px). Cannot modify the camera, model, software or other road users. |
| Knowledge | White-box (RQ1, RQ2, RQ5), black-box transfer from a surrogate (RQ3), adaptive: knows the defense (RQ4). |
| Environment | Random rotation, scale (distance), perspective, brightness/contrast, blur and sensor noise. |
| Out of scope | Printing and physical tests, object detectors, LiDAR/sensor fusion, a full autonomous-driving stack, real vehicles. |

## Reproduce

```bash
git clone https://github.com/bashirmouri/adv-patch-traffic-signs.git && cd adv-patch-traffic-signs
python -m venv .venv && source .venv/bin/activate        # Python 3.11
pip install -r requirements.txt
pip install --no-deps "torchattacks>=3.5"                # only for the PGD cross-check
pytest -q                                                # 56 tests, CPU, ~1 min
```

**Every figure and table from the committed raw results** (no GPU, about 1 minute; byte-identical on re-run):

```bash
bash scripts/make_figures.sh                 # all of the below at once
python -m src.figures --phase 2              # Table 1, Figs. 2-3   -> results/tables/rq2_summary.md
python -m src.figures --phase 1              # RQ1, Fig. 1          -> rq1_summary.md
python -m src.figures --phase 3              # Table 2              -> rq3_summary.md
python -m src.figures --phase 4              # Table 3, Fig. 4      -> rq4_summary.md
python -m src.figures --phase 5              # Table 4, Figs. 5-6   -> rq5_summary.md
python -m src.figures --phase 9              # Phase 2b             -> rq2b_summary.md
```

**Every experiment from scratch** (one GPU; we used free Kaggle T4s via [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb), which calls the same scripts):

| Script | What it runs | Config | Logged compute, T4 |
|---|---|---|---|
| `python -m src.data` | Downloads GTSRB, caches 64×64 tensors | `configs/base.yaml` | — |
| `bash scripts/run_baseline.sh` | RQ1: 3 ResNet-18s, FGSM/PGD sweep | `configs/train.yaml`, `eps_sweep.yaml` | 30 min training + sweep |
| `bash scripts/run_patch.sh` | RQ2: 15 patches + evaluation | `configs/patch.yaml` | ~1 h |
| `bash scripts/run_transfer.sh` | RQ3: MobileNetV2, VGG-11, transfer matrix | `configs/transfer.yaml` | ~40 min |
| `bash scripts/run_defense.sh` | RQ4: adversarial training, JPEG/median, adaptive attacks | `configs/defense.yaml` | ~2.7 h |
| `bash scripts/run_planner.sh` | RQ5: approach simulator (+ RQ4 long-attack check) | `configs/planner.yaml` | ~20 min |
| `bash scripts/run_strong.sh` | Phase 2b: stronger-patch follow-up | `configs/strong.yaml` | ~1.5 h |

Every script is resumable. Every result row records the git commit and config that produced it. Each `--smoke` flag runs the same code path in seconds on CPU.

## Repository layout

```
configs/    YAML configs: one per experiment, CLI overrides via --set key=value
src/        data.py, models.py, train.py, attacks.py (FGSM, PGD, patch placement), eot.py,
            patch.py, transfer.py, defenses.py, defense_eval.py, planner.py, patch_strong.py,
            figures.py (every figure and table), utils.py
scripts/    one script per phase; run_phase.sh N dispatches; make_figures.sh regenerates all outputs
results/    raw results (*.jsonl), optimised patches (results/patches/), summary tables (results/tables/)
figures/    vector PDF + PNG
notebooks/  Kaggle / Colab runners
tests/      pytest suite (attacks, EOT gradients, defenses, simulator physics)
report/     technical report: main.tex + refs.bib (cd report && latexmk -pdf main.tex), report.pdf
NOTES.md    lab notebook: pre-registered hypotheses, what was run, what was seen, every day
```

## Limitations

- **Digital and simulated only.** No printed patches, no physical tests. The 64×64 GTSRB crops stand in for a camera; the sign detector is reduced to a minimum-size gate.
- **A classifier, not a detection-plus-tracking stack.** The simulator is kinematic (position and speed), with a rule-based controller that by design has no memory of earlier frames. The latch result shows that this choice matters.
- **Single architecture for most results** (ResNet-18). Transfer uses one seed per source model; adversarial training is a single seed.
- **Only mild preprocessing defenses** (JPEG q = 50, 3×3 median) and L∞ adversarial training were tested, not patch-specific or certified defenses.
- **Phase 2b's attacker-chosen placement assumes the sign is centred in the crop,** and the sticker location was not optimised beyond the centre.

## Ethics

All experiments run in simulation on the public GTSRB dataset. No patch was printed or placed on a real road sign, and none should be. The purpose is to measure risk, at the level of vehicle behaviour, and to evaluate defenses honestly.

## References

1. I. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015.
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018.
3. T. Brown, D. Mané, A. Roy, M. Abadi, J. Gilmer. *Adversarial Patch.* arXiv:1712.09665, 2017.
4. A. Athalye, L. Engstrom, A. Ilyas, K. Kwok. *Synthesizing Robust Adversarial Examples.* ICML 2018.
5. K. Eykholt et al. *Robust Physical-World Attacks on Deep Learning Visual Classification.* CVPR 2018.
6. A. Athalye, N. Carlini, D. Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018.
7. N. Carlini et al. *On Evaluating Adversarial Robustness.* arXiv:1902.06705, 2019.
8. F. Tramèr, N. Carlini, W. Brendel, A. Madry. *On Adaptive Attacks to Adversarial Example Defenses.* NeurIPS 2020.
9. N. Papernot, P. McDaniel, I. Goodfellow. *Transferability in Machine Learning.* arXiv:1605.07277, 2016.
10. J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition.* Neural Networks, 2012.
11. N. Carlini, D. Wagner. *Towards Evaluating the Robustness of Neural Networks.* IEEE S&P 2017.
12. C. Guo, M. Rana, M. Cissé, L. van der Maaten. *Countering Adversarial Images using Input Transformations.* ICLR 2018.
13. W. Xu, D. Evans, Y. Qi. *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks.* NDSS 2018.

## Citation

```bibtex
@misc{mouri2026advpatch,
  author = {Bashir Mouri},
  title  = {Adversarial Patch Attacks on Traffic-Sign Perception: From Pixels to Driving Behaviour},
  year   = {2026},
  url    = {https://github.com/bashirmouri/adv-patch-traffic-signs}
}
```

## Licence

MIT. See [LICENSE](LICENSE).
