# Lab notebook

Three lines per day: what ran, what I saw, what's next.

## Pre-registered hypotheses (written 26 Nov 2026, before any experiment)

- **H1:** PGD accuracy drops below 10% by ε = 8/255, and PGD is always at least as strong as FGSM.
- **H2:** a 10% EOT patch reaches ≥ 80% targeted success (Stop → Speed limit 80) on held-out Stop images; a random-noise patch of the same size stays near 0%.
- **H3:** transfer success is much lower than white-box success, but not zero.
- **H4:** L∞ adversarial training gives little protection against patches. JPEG/median preprocessing looks effective against a non-adaptive attack and largely fails against an adaptive one.
- **H5:** speed at the stop line rises sharply once the patch size crosses a threshold. Temporal smoothing (majority over k frames) raises that threshold but doesn't remove it.

A refuted hypothesis is a result too: report what happened.

---

## Thu 26 Nov 2026 — Phase 0 (setup)

- **Ran:** repo skeleton, `src/utils.py` (seeds, configs, JSONL logger, metrics), `src/data.py` (GTSRB → 64×64 uint8 cache, [0,1] pixels, no normalisation in the loader), unit tests, Colab runner notebook.
- **Saw:** 26,640 train / 12,630 test, 43 classes. Stop = 14 (540 train / 270 test), Speed 80 = 5 (1,260 / 630), both verified by name and by eye (`figures/class_check.png`). Classes are imbalanced (150–1,500 per class). Train mean/std (RGB) = [0.342, 0.313, 0.322] / [0.276, 0.264, 0.270]. Training smoke test: loss 3.80 ≈ ln 43 after 2 steps, so the pipeline is sane.
- **Next:** Phase 1: models with `Normalize` as the first layer, training script, baseline ResNet-18 × 3 seeds on Colab.

## Fri 27 – Sat 28 Nov 2026 — Phase 1 (baseline + FGSM/PGD, RQ1)

- **Ran:** ResNet-18 (64×64 stem), 20 epochs × seeds 0/1/2 on a Colab T4 (~30 s/epoch with AMP, ~10 min/seed). ε-sweep {1,2,4,8,16}/255 × {FGSM, PGD-10, PGD-50} on a fixed 2,000-image test subset, cross-check against torchattacks, unbounded-attack sanity check. All rows from commit `e2f4de7`.
- **Saw:** clean test accuracy **98.94 ± 0.55%** (99.32 / 99.20 / 98.31); Stop-class accuracy 100% on all seeds. At ε = 8/255: FGSM 35.97 ± 6.37%, PGD-10 9.68 ± 1.53%, **PGD-50 6.08 ± 0.68%**. Even ε = 1/255 (one intensity level) costs 15 points under PGD-50. Our PGD matches torchattacks within 0.1 points (6/6 comparisons); the unbounded attack reaches 0.00% on every seed; **33/33 sanity checks pass**. **H1 holds:** PGD-50 < 10% at 8/255 and PGD ≤ FGSM at every ε and seed (PGD-10 is borderline at 9.7%, and seed 1 is 11.3%). FGSM's gap to PGD widens with ε (5 → 30 points), and its seed-to-seed variance is ~4× larger than PGD's.
- **Next:** Phase 2: apply_patch + EOT sampler + universal targeted patch (Stop → Speed 80) at 2/5/10/15% × 3 seeds, with noise/grey controls and the no-EOT ablation.

## Sun 29 – Mon 30 Nov 2026 — Phase 2 (universal targeted EOT patch, RQ2)

- **Ran:** 15 patches on a Colab T4 (~4 min each): 4 sizes (2/5/10/15% = 9/14/20/25 px) × 3 seeds with EOT, plus 3 × 10% without EOT. Patch seed s attacks ResNet-18 seed s. Evaluated on the 270 held-out Stop images (`stop_test`) with fixed paired randomness: no transform, 10 EOT draws/image (2,700 pairs), each transform alone, rotation and scale sweeps; random-noise, grey and no-patch controls. All rows from commit `4619727`; table reproduces locally.
- **Saw:** a **sharp size threshold** in targeted success (EOT eval): 2% → 1.1 ± 1.0%, 5% → 6.1 ± 8.5%, **10% → 68.1 ± 4.4%**, 15% → 95.7 ± 3.1%. Controls never produce Speed 80 (TSR ≤ 0.5%) but DO cause untargeted errors through occlusion (grey 10%: UMR 57.8% under EOT, 30.5% with no transform), so TSR is the clean adversarial metric. Viewing conditions alone cost 10.9% UMR (mostly brightness). The **EOT ablation** shows a trade-off: the no-EOT patch is better with no transform (97.2 vs 87.0%) but much worse under random viewing (48.8 vs 68.1%); it collapses when zoomed out (scale 0.7: 12% vs 57%) because its fine pattern is lost when downsampled. The EOT patch holds 74–89% across ±30° rotation, beyond its ±20° training range, but weakens when zoomed in (scale 1.4: 32%), where the no-EOT patch stays at 89%. **H2 partly refuted:** the 10% patch reaches ≥80% only without transforms (87%); under random viewing it gets 68%. Noise patch stays near 0% as predicted. 40–92% of patch pixels are saturated at 0/1 (worst at 5%), so the 5% result may be under-optimised.
- **Next:** Phase 3 (transfer: MobileNetV2 + VGG-11, 10% patches, Table 2), plus a 5% convergence check bundled into the same Colab session (3× iterations; sigmoid parameterisation).

## Mon 30 Nov 2026 — Phase 3 (transferability, RQ3) + Phase 2 convergence check

- **Ran:** MobileNetV2 and VGG-11-BN (seed 0, 15 epochs, Phase 1 recipe): 98.22% / 98.27% clean test accuracy, 100% on clean Stop signs. 10% EOT source patches on each (same settings as Phase 2), plus an ensemble patch on ResNet-18 s0 + MobileNetV2. Every source × 5 targets (ResNet-18 s0/s1/s2, MobileNetV2, VGG-11) on `stop_test` with the Phase 2 fixed draws, plus noise and no-patch controls per target. 5% seed-0 patch re-optimised with 3× iterations and with a sigmoid parameterisation. All rows from commit `753c0a3`; table reproduces locally.
- **Saw:** white-box 72.4 ± 7.0% → same architecture, different seed 27.1 ± 18.3% → different architecture 22.2 ± 14.3% (EOT TSR, mean ± std over pairs). A black-box attacker keeps ~37% / ~31% of white-box success. The same-vs-cross gap (+4.9) is smaller than the spread, so preliminary. **Transfer is very asymmetric:** ResNet-18 s0 → s2 44.7% but s2 → s0 3.1%; R18 s0/s1 are good sources (37–40%) and hard targets (12–13%), while s2/MBv2/VGG are poor sources (9–19%) and easy targets (30–33%). Ensemble → VGG-11 46.8% vs 39.3% / 25.7% for the single sources (preliminary, single seed). Untargeted damage transfers better than the label: off-diagonal UMR 64.5% vs white-box 88.9%. White-box R18 cells reproduce Phase 2 exactly. **11/13 checks:** the noise patch exceeds the pre-set 1% TSR on MobileNetV2 (4.67%) and VGG-11 (1.48%). MobileNetV2 already says Speed 80 for 2.41% of Stop signs under the transforms with no patch at all. Threshold kept as written; "no patch" row added to Table 2. **H3 holds.** **Convergence check:** 3× iterations and sigmoid both land on the same pattern, loss (4.67 → 4.60) and TSR (~0.5%) as the original, from a different initialisation, so the 5% failure on seed 0 is a capacity limit, not the optimiser (seed 2 still reaches 16% at 5%: victim-dependent).
- **Next:** Phase 4: PGD adversarial training (start first, ~2 h on a T4), JPEG/median preprocessing with BPDA, non-adaptive vs adaptive patch attacks; Table 3, Fig. 4.

## Tue 1 – Fri 4 Dec 2026 — Phase 4 (defenses vs adaptive attacks, RQ4)

- **Ran:** Colab's free tier stopped working, so moved to Kaggle (T4; inputs from a private dataset; `scripts/run_phase.sh`). PGD adversarial training of ResNet-18 s0 (ε 8/255, α 2/255, 7 steps, 15 epochs, 56 min). JPEG (q 50) and 3×3 median preprocessing on R18 s0–s2. Non-adaptive attacker (Phase 1 PGD-50 images and Phase 2 patches from the undefended model) vs adaptive attacker (white-box on the robust model; BPDA, plus the exact gradient for the median; 10 new patches). All 125 rows from commit `bbe55de`; table reproduces locally.
- **Saw:** the no-defense row reproduces Phase 2 patch TSR and Phase 1 PGD-50 *exactly*, so the Kaggle migration changed nothing. **Preprocessing does almost nothing even non-adaptively:** patch TSR 68.1 → JPEG 60.6 (adaptive 65.1), median 64.1 (adaptive 65.8); PGD-50 accuracy 6.1 → 13.1 / 9.0 (adaptive 11.5 / 8.2). The EOT patch is already robust to blur and noise. **Adversarial training is the only real defense, and it's partial:** white-box PGD-50 accuracy 64.8% (vs 5.6% for seed 0), adaptive patch TSR 37.9% (vs 73.1%), but UMR is still 76.5%, clean accuracy is 92.7% (−6.6), and clean Stop accuracy is 88.9% (29% of Stop signs missed under the viewing transforms with no attack, vs 9%). **Misleading without the adaptive attack:** adversarial training's non-adaptive numbers (90.1% PGD accuracy, 10.9% patch TSR) come from weak transfer, not gradient masking. All unbounded adaptive attacks reach 0.0%. **37/38 checks:** the FAIL is the robust model's 11.1% error on clean Stop signs (a real cost, kept). **H4 mixed:** (a) adversarial training gives some protection (halves TSR), partly refuting "little protection"; (b) JPEG/median never looked effective, so "looks effective non-adaptively" is refuted, and "fails adaptively" holds. The adaptive patch against the robust model may be under-optimised (loss 2.75 vs 1.2–1.8), so 37.9% is a lower bound.
- **Next:** Phase 5: `src/planner.py` approach simulator, 50 runs × patch {0,2,5,10,15}% × k {1,3,5}; Table 4, Figs. 5–6. Optional: bundle a 3×-iteration re-run of the patch against the robust model into the same Kaggle run.
