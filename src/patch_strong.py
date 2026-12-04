"""Phase 2b (follow-up): a stronger 10% patch attack. Pre-registered design: configs/strong.yaml.

    python -m src.patch_strong --config configs/patch.yaml configs/strong.yaml [--smoke]

2 x 2 variants (loss {logprob, margin} x placement {random, attacker-chosen}), all with cosine lr
decay and 3,000 iterations, per ResNet-18 seed 0-2 (white-box, as Phase 2). Steps, all resumable:

  1. split stop_train (540) into train (80%) / validation (20%) with a fixed seed
  2. optimise each variant on the train part         -> results/patches/10pct_s<seed>_strong_<variant>.pt
  3. validation: EOT TSR on the validation part      (picks the headline variant per placement)
  4. test: every variant on stop_test, the SAME 10 viewing draws per image as Phase 2 (paired),
     plus the original Phase 2 patch under both placements and noise / no-patch controls
All rows -> results/patch_strong.jsonl; table: python -m src.figures --phase 9
"""
from __future__ import annotations

import time

import torch

from src.attacks import fixed_locations, patch_side
from src.data import class_subset, load_split
from src.eot import EOT
from src.models import load_model
from src.patch import control_patch, eval_basic, patch_file, save_patch, stop_test_set, train_patch
from src.train import checkpoint_name
from src.utils import ResultsLogger, base_argparser, config_from_args, get_device, out_path, set_seed

VARIANT_ID = {"logprob_random": 1, "margin_random": 2, "logprob_fixed": 3, "margin_fixed": 4}


def split_train_val(x, frac, seed):
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    n_val = round(len(x) * frac)
    return x[perm[n_val:]], x[perm[:n_val]]


def main() -> None:
    ap = base_argparser("Phase 2b: stronger 10% patch (loss x placement)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    smoke, device = args.smoke, get_device()
    sc, pc, d = cfg["strong"], cfg["patch"], cfg["data"]
    seeds = [0] if smoke else sc["seeds"]
    size, H = sc["size"], d["image_size"]
    side = patch_side(size, H)
    jit = sc["fixed_jitter"]
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "patch_strong.jsonl"), cfg)
    eot = EOT.from_cfg(cfg["eot"], H)
    xtr, ytr = load_split(cfg, "train")
    x_stop, _ = class_subset(xtr, ytr, d["stop_class"])
    x_fit, x_val = split_train_val(x_stop, sc["val_frac"], sc["val_seed"])
    xs = stop_test_set(cfg, smoke)
    if smoke:
        x_val = x_val[:16]
    print(f"stop_train split: {len(x_fit)} optimise / {len(x_val)} validation; stop_test {len(xs)}")

    for seed in seeds:
        model = load_model(pc["model"], cfg, out_path(cfg, "checkpoints", checkpoint_name(pc["model"], seed, False, smoke)),
                           device)
        for prm in model.parameters():
            prm.requires_grad_(False)
        for v in sc["variants"]:
            name, fixed = v["name"], v["placement"] == "fixed"
            fj = jit if fixed else None
            suffix = f"_strong_{name}"
            path = patch_file(cfg, size, seed, True, smoke, suffix=suffix)
            if path.exists():
                print(f"[skip] {path.name} exists")
            else:
                print(f"[train] seed {seed} {name}")
                set_seed(70_000 + seed * 100 + VARIANT_ID[name])
                loc_fn = (lambda n: fixed_locations(n, side, H, jit)) if fixed else None
                tic = time.time()
                patch, hist = train_patch(model, x_fit, side, d["target_class"], eot, 3 if smoke else sc["iters"],
                                          pc["batch_size"], sc["lr"], pc["central_frac"], device, pc["log_every"],
                                          loss_type=v["loss"], kappa=sc["margin_kappa"], schedule=sc["schedule"],
                                          loc_fn=loc_fn)
                save_patch(cfg, patch, size, seed, True, smoke,
                           {"size": size, "side": side, "seed": seed, "eot": True, "model": pc["model"],
                            "variant": v, "iters": len(hist), "history": hist, "n_fit": len(x_fit)}, suffix=suffix)
                logger.log(exp="strong_train", seed=seed, variant=name, **{k: v[k] for k in ("loss", "placement")},
                           size=size, iters=3 if smoke else sc["iters"], final_loss=hist[-1]["loss"],
                           final_batch_tsr=hist[-1]["batch_tsr"], sec=round(time.time() - tic, 1), history=hist)
            patch = torch.load(path)["patch"].to(device)
            for split, x_eval in (("val", x_val), ("test", xs)):
                res = eval_basic(model, patch, side, x_eval, cfg, eot, device, smoke, fixed_jitter=fj)
                for cond, r in res.items():
                    logger.log(exp="strong_eval", split=split, seed=seed, variant=name, loss=v["loss"],
                               placement=v["placement"], condition=cond, size=size, **r)
                print(f"[{split:4s}] seed {seed} {name:15s} TSR none {res['none']['tsr']:5.1f}%  "
                      f"EOT {res['eot']['tsr']:5.1f}%  (UMR EOT {res['eot']['umr']:5.1f}%)")
        # references on stop_test: the original Phase 2 patch under both placements, and controls
        refs = {}
        p2 = patch_file(cfg, size, seed, True, smoke)
        if p2.exists():
            refs["phase2"] = torch.load(p2)["patch"].to(device)
        refs["noise_control"] = control_patch("noise", side, seed, device)
        refs["no_patch"] = None
        for name, patch in refs.items():
            for placement, fj in (("random", None), ("fixed", jit)):
                res = eval_basic(model, patch, side, xs, cfg, eot, device, smoke, fixed_jitter=fj)
                for cond, r in res.items():
                    logger.log(exp="strong_ref", split="test", seed=seed, variant=name, placement=placement,
                               condition=cond, size=size, **r)
                print(f"[ref ] seed {seed} {name:13s} at {placement:6s}: TSR none {res['none']['tsr']:5.1f}%  "
                      f"EOT {res['eot']['tsr']:5.1f}%")


if __name__ == "__main__":
    main()
