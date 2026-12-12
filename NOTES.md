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

## Fri 4 Dec 2026 — Phase 5 (behavioural impact, RQ5) + Phase 4 follow-up

- **Ran:** `src/planner.py` approach simulator: car starts 60 ± 3 m before the line at 50 km/h, 10 frames/s, sign scale 27/d (classified from 54 m), mild per-run lighting and per-frame jitter, rule-based controller (Stop → brake to line; speed limit → track; other → keep speed) on the majority of the last k frames, no memory. 3 seeds × 50 runs × patch {0, 2, 5, 10, 15}% × k {1, 3, 5}, all paired (same signs, start distances and noise in every configuration), plus a harsher-lighting sensitivity run; 9,450 approaches, 3 min on a Kaggle T4. Plus the 3×-iteration adaptive patch against the adversarially trained model. All rows from commit `eec4a25`; tables reproduce locally.
- **Saw:** stop failure (k = 1) **0.7 → 2.7 → 24.0 → 93.3 → 100%**; 50%-failure patch size ≈ **7% of the sign**; speed at the line 11 → 60 km/h between 5% and 10%, and failed runs *accelerate* to 64–70 km/h (they obey the fake Speed 80). Behaviour is worse than per-image success (5%: 6% TSR → 24% failures, through non-target labels; 10%: 68% → 93%). **Majority smoothing doesn't help:** k = 5 changes ≤ 4/150 paired outcomes, threshold 6.9 → 7.0%: the sticker's errors are persistent, not transient. **Memory would:** a latch ("remember Stop") cuts 10% failures 93 → 51% (counterfactual, exact from the traces; false-stop cost unmeasured), because the patch is weak while the sign is smaller than its EOT scale range (< 0.7, i.e. > 39 m). Harsher lighting: clean 2.7%, conclusions unchanged. **17/17 checks.** **H5: half holds** (sharp threshold), **half refuted** (majority smoothing doesn't raise it; memory would). Phase 4 follow-up: 6,000 iterations give 38.8% vs 37.9% at the same plateau loss → the Phase 4 result stands.
- **Next:** Phase 6: README, technical report (4–6 pages, 6 figures, 4 tables), CV entry, figure regeneration check, rigor checklist, tag v1.0.

## Fri 4 Dec 2026 — Phase 2b (stronger 10% patch, follow-up)

- **Ran:** pre-registered (in `configs/strong.yaml`, committed before the run) 2 × 2 follow-up to H2: log-prob vs margin (Carlini–Wagner) loss × random vs attacker-chosen placement (sign centre ± 3 px), all with cosine lr and 3,000 iterations, 3 seeds; optimised on 80% of stop_train, headline per placement chosen on the other 20%, all four evaluated on stop_test with the Phase 2 viewing draws; Phase 5's 150 paired approaches re-run with every patch. All rows from commit `7c7ccc8`; table reproduces locally; 9/9 checks.
- **Saw:** under random placement nothing helps: 68.8 ± 5.1% (margin −0.6, cosine + more iterations +0.7 points, both within noise), so 68% is the ceiling of a patch that must work anywhere on the sign, not an optimiser failure. **Attacker-chosen placement: 84.1 ± 3.1%** under viewing changes, 99.6% without (+15 points; the untouched Phase 2 patch already gets 81.8% at the centre; a noise patch there stays at 0.2%). The 87% target was not reached. Behaviour: 100% stop failure at k = 1 (vs 93.3%). H2 stays partly refuted as pre-registered; the placed-patch number is reported as a separate, stated threat model.
- **Next:** Phase 6 write-up.


## Fri 4 Dec 2026 — Phase 6 (write-up)

- **Ran:** Phase 2b breakdown stage (CPU): the Phase 2 10% patch's TSR by placement distance and by each viewing factor, on the same fixed draws; overall TSR matches the GPU numbers within 0.1 points (12/12 checks). `scripts/make_figures.sh` regenerates every figure and table (phases 1–5 and 2b) from `results/*.jsonl`; after the final commit a full re-run leaves `git status` clean (byte-identical). README rewritten; 6-page LaTeX report (`report/report.pdf`, 14 references, one reproduce line per table); CV entry drafted with the real numbers. Rigor checklist (plan §3) gone through item by item; all items hold. 56 tests pass.
- **Saw:** why the 10% patch stops at ~68% under random placement: **placement** (84.5% within 3 px of the centre vs 59.3% at 7–9 px; 77.4% at 7–9 px even with no viewing change) and **apparent size** (31.1% at scale 0.7–0.8 vs ~84% at scale ≥ 1). Rotation, contrast, blur and noise barely matter (66–70% in every bin). Greyscale check of Figs. 1, 3–6 passes (markers, dashes, hatching).
- **Next:** [B] reads the report and gets one outside reader for the README; [B] approves the CV entry; then tag `v1.0`.

## Sat 12 Dec 2026 — v1.1 follow-up: pre-registration (written before any v1.1 code or run)

Prompted by an outside review of v1.0 (tagged as the version the application describes). Design and hypotheses fixed here; the configs go in `configs/v11.yaml`. Everything is reported, whichever way it comes out.

**Design.**
- **Distance model.** v1.0 ("shrink") draws the sign smaller *inside* the 64×64 frame. v1.1 adds "crop", a detector-crop model: the sign at distance d has apparent size p(d) = 64·d_ref/d px (capped at 64), the whole crop is downsampled to p×p (area averaging), sensor noise is added at p×p, and the result is resized back to 64×64 (bilinear) for the classifier. Same gate as v1.0: the detector reports signs of ≥ 32 px (d ≤ 2·d_ref = 54 m). Same per-run lighting and per-frame jitter, same 150 paired approaches. d_ref = 27 m as in v1.0. Sensitivity: d_ref ∈ {20, 35} m at sizes {0, 10%}, k = 1.
- **Occlusion controls in the loop.** Grey and random-noise patches at 2/5/10/15% through the same 150 approaches, same sticker locations as the adversarial patches, both distance models, k ∈ {1, 3, 5}.
- **Stop memory, simulated.** A latching controller (once the k-frame decision is Stop, it brakes to the line until the end of the run) is simulated directly, not computed as a counterfactual.
- **Adaptive attacker vs memory.** A new 10% patch per seed, trained like Phase 2 (2,000 iterations, same EOT) plus one more EOT transform: a down-up resample to p px, p uniform in [32, 64], the range the crop model produces. Evaluated per image (`stop_test`, standard and with the resample) and in the loop (crop model; no-memory and latch controllers).
- **Adversarially trained model in the loop.** Robust ResNet-18 (seed 0): clean signs, the non-adaptive Phase 2 patch, and its adaptive patch (Phase 4's 3×-iteration `whitebox_long`). 150 approaches, compared with the undefended seed-0 model on the same 150. Both distance models, k ∈ {1, 5}, both controllers.
- **Cost of memory.** Approaches to *non-Stop* signs: 500 per seed, drawn uniformly from the 12,360 non-Stop test images, clean. Undefended seeds 0–2 and the robust model. Both controllers, k ∈ {1, 3, 5}, both distance models. False stop = the car comes to rest. Also logged: any Stop decision during the approach.
- **Optional (only if GPU time allows; reported either way if run):** ResNet-18 retrained, seeds 0–2, with occlusion augmentation: random rectangles of 2–15% of the image, filled with uniform noise, p = 0.5. Noise fill rather than grey, so the grey test patch is not part of the training distribution. Measured: clean accuracy; untargeted error of grey/noise 10% patches under EOT; TSR of a fresh 10% EOT patch.

**Hypotheses.**
- **H6 (distance model):** under the crop model, stop failure at 10% (k = 1, no memory) is ≥ 90%, and the 50% threshold stays between 5% and 10% of the image.
- **H7 (occlusion vs adversarial pattern):** grey and noise patches of 10% cause < 10% stop failure (k = 1, both models). The behavioural harm comes from the adversarial pattern, not from covering the sign.
- **H8 (memory vs an adaptive attacker):** (a) under the crop model, the latch lowers 10% stop failure against the Phase 2 patch by less than under the shrink model (< 42 points). (b) Against the resolution-adaptive patch, latch stop failure at 10% is ≥ 80%: memory is not a defense against an attacker who knows about it.
- **H9 (adversarial training in the loop):** the robust model's clean stop failure is above the undefended model's but ≤ 10% (k = 1). Its adaptive 10% patch still causes ≥ 50% stop failure.
- **H10 (cost of memory):** with the undefended model, the latch causes false stops on < 2% of non-Stop approaches (k = 1), and fewer with k = 5.
- **H11 (optional, occlusion augmentation):** cuts the grey 10% patch's untargeted error under EOT from 58% to < 30%, but changes the adversarial 10% patch's TSR by < 10 points.

**Sanity checks fixed in advance.**
- The shrink model with the no-memory controller reproduces every v1.0 Phase 5 row exactly.
- The simulated latch under the shrink model at k = 1 reproduces the v1.0 counterfactual (10%: 50.7%).
- EOT with the resample switched off is bit-identical to Phase 2 (unit test).
- The clean undefended car stops in ≥ 98% of approaches under the crop model.
- The new patch's per-image TSR is computed on `stop_test` only.
