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
