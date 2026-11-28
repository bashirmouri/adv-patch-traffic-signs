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
