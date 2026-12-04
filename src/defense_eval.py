"""Phase 4 / RQ4: defenses, evaluated against NON-adaptive and ADAPTIVE attackers.

    # Defense A first (the long job, ~1-2 h on a T4; resumable):
    python -m src.train --config configs/train.yaml --seed 0 --set train.adv=true train.epochs=15
    # Then everything else:
    python -m src.defense_eval --config configs/patch.yaml configs/defense.yaml [--stage ...]

The rows of Table 3 ("systems" = what is deployed):
  none          ResNet-18 s (s = 0, 1, 2)                       - the Phase 1/2 victims
  adv_training  ResNet-18 s0 trained with PGD (Madry et al.)     - Defense A, single seed
  jpeg          JPEG(q=50) -> ResNet-18 s                         - Defense B1
  median        3x3 median filter -> ResNet-18 s                  - Defense B2

For every system, two attackers:
  NON-adaptive: the attacker ignores the defense. It attacks the undefended ResNet-18 of the
                same seed (PGD-50 at 8/255; the Phase 2 10% EOT patch) and the result is fed to
                the defended system.
  ADAPTIVE:     the attacker knows the defense and optimises THROUGH it
                (adv_training: plain white-box attack on the robust model;
                 jpeg/median: BPDA, and for median also its exact gradient).
                Table 3 reports the strongest adaptive variant.

Evaluation always uses the REAL defense in the forward pass; BPDA only changes the gradients
the attacker uses. Patch evaluation reuses Phase 2's fixed locations and viewing conditions
(paired), so the 'none' row must reproduce Phase 2 exactly.

Stages (all by default): clean, pgd, patch_train, patch_eval. Results -> results/defense.jsonl.
"""
from __future__ import annotations

import time

import torch

from src.attacks import patch_side, pgd
from src.data import class_subset, fixed_subset, load_split, to_float
from src.defenses import Defended, build_preprocess
from src.eot import EOT
from src.models import load_model
from src.patch import control_patch, eval_basic, patch_file, save_patch, stop_test_set, train_patch
from src.train import checkpoint_name, predict
from src.utils import (ResultsLogger, accuracy, base_argparser, config_from_args, get_device, out_path,
                       set_seed)

# Stable index per adaptive attack -> distinct, reproducible random seeds.
VARIANT_ID = {("adv_training", "whitebox"): 1, ("jpeg", "bpda"): 2, ("median", "bpda"): 3, ("median", "exact"): 4,
              ("adv_training", "whitebox_long"): 5}


def is_long(variant: str) -> bool:
    """*_long variants re-run the PATCH attack with more iterations; PGD is unchanged, so they are skipped there."""
    return variant.endswith("_long")


def load_frozen(cfg, seed, adv, device, smoke):
    path = out_path(cfg, "checkpoints", checkpoint_name("resnet18", seed, adv, smoke))
    if not path.exists():
        return None
    m = load_model("resnet18", cfg, path, device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def build_systems(cfg, device, smoke):
    """Returns (base models {seed: model}, list of systems).
    system = dict(defense, seed, source_seed, eval=deployed model, attack={variant: model the
    adaptive attacker differentiates through})."""
    dc = cfg["defense"]
    seeds = [0] if smoke else dc["seeds"]          # smoke: only seed-0 smoke checkpoints exist
    base = {s: m for s in seeds if (m := load_frozen(cfg, s, False, device, smoke)) is not None}
    systems = [dict(defense="none", seed=s, source_seed=s, eval=m, attack={}) for s, m in base.items()]
    robust = load_frozen(cfg, dc["adv_seed"], True, device, smoke)
    if robust is None:
        print("!! adversarially trained checkpoint missing - Defense A rows skipped (run the training cell first)")
    elif dc["adv_seed"] in base:
        systems.append(dict(defense="adv_training", seed=dc["adv_seed"], source_seed=dc["adv_seed"],
                            eval=robust, attack={v: robust for v in dc["adaptive"].get("adv_training", ["whitebox"])}))
    for name in ("jpeg", "median"):
        for s, m in base.items():
            systems.append(dict(defense=name, seed=s, source_seed=s,
                                eval=Defended(build_preprocess(name, cfg, "none"), m).eval(),
                                attack={v: Defended(build_preprocess(name, cfg, v), m).eval()
                                        for v in dc["adaptive"][name]}))
    return base, systems


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def craft_pgd(model, xs_u8, ys, eps, alpha, steps, device, bs):
    """Adversarial images (float, CPU) from PGD on `model` (whatever it differentiates through)."""
    out = []
    for i in range(0, len(ys), bs):
        x = to_float(xs_u8[i:i + bs].to(device))
        out.append(pgd(model, x, ys[i:i + bs].to(device), eps, alpha, steps, random_start=True).cpu())
    return torch.cat(out)


@torch.no_grad()
def acc_float(model, x_float, ys, device, bs):
    preds = torch.cat([model(x_float[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, len(ys), bs)])
    return accuracy(preds, ys)


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def stage_clean(cfg, systems, device, smoke, logger):
    xte, yte = load_split(cfg, "test")
    if smoke:
        xte, yte = fixed_subset(xte, yte, 256)
    xs, ys = class_subset(xte, yte, cfg["data"]["stop_class"])
    for sy in systems:
        acc = accuracy(predict(sy["eval"], xte, device), yte)
        stop = accuracy(predict(sy["eval"], xs, device), ys)
        logger.log(exp="defense_clean", defense=sy["defense"], seed=sy["seed"], clean_acc=acc, stop_acc=stop,
                   n=len(yte))
        print(f"[clean] {sy['defense']:12s} s{sy['seed']}: clean acc {acc:6.2f}%  Stop acc {stop:6.2f}%")


def stage_pgd(cfg, base, systems, device, smoke, logger):
    p, u = cfg["defense"]["pgd"], cfg["defense"]["unbounded"]
    xte, yte = load_split(cfg, "test")
    xs, ys = fixed_subset(xte, yte, 32 if smoke else p["n_images"], seed=p["subset_seed"])
    eps, steps = p["eps_255"] / 255, (2 if smoke else p["steps"])
    alpha, bs = eps * p["alpha_frac"], p["batch_size"]
    common = dict(eps_255=p["eps_255"], steps=steps, n=len(ys))

    # Non-adaptive attacker: PGD on the undefended model of the same seed. Seeded exactly like
    # Phase 1's PGD-50 at this eps, so the 'none' row should reproduce Phase 1.
    x_adv = {}
    for s, m in base.items():
        set_seed(s * 100 + p["eps_255"])
        tic = time.time()
        x_adv[s] = craft_pgd(m, xs, ys, eps, alpha, steps, device, bs)
        print(f"[pgd] crafted PGD-{steps} on undefended ResNet-18 s{s} ({time.time() - tic:.0f}s)")

    for sy in systems:
        d, s = sy["defense"], sy["seed"]
        acc = acc_float(sy["eval"], x_adv[sy["source_seed"]], ys, device, bs)
        mode, variant = ("whitebox", "pgd") if d == "none" else ("nonadaptive", "transfer")
        logger.log(exp="defense_pgd", defense=d, seed=s, mode=mode, variant=variant, robust_acc=acc, **common)
        print(f"[pgd] {d:12s} s{s} {mode:11s} {variant:8s}: robust acc {acc:6.2f}%")
        for v, am in sy["attack"].items():
            if is_long(v):
                continue
            set_seed(60_000 + s * 100 + VARIANT_ID[(d, v)])
            tic = time.time()
            xa = craft_pgd(am, xs, ys, eps, alpha, steps, device, bs)
            acc = acc_float(sy["eval"], xa, ys, device, bs)
            logger.log(exp="defense_pgd", defense=d, seed=s, mode="adaptive", variant=v, robust_acc=acc,
                       sec=round(time.time() - tic, 1), **common)
            print(f"[pgd] {d:12s} s{s} adaptive    {v:8s}: robust acc {acc:6.2f}%  ({time.time() - tic:.0f}s)")

    # Sanity (Carlini et al. 2019): with an unbounded budget every working attack must reach ~0%.
    # If an adaptive attack cannot, its gradients are broken, and its bounded numbers mean nothing.
    n = 32 if smoke else u["n_images"]
    usteps = 2 if smoke else u["steps"]
    for sy in systems:
        if sy["seed"] != cfg["defense"]["adv_seed"]:
            continue
        models = {v: m for v, m in sy["attack"].items() if not is_long(v)} or {"pgd": sy["eval"]}
        for v, am in models.items():
            set_seed(70_000 + sy["seed"])
            xa = craft_pgd(am, xs[:n], ys[:n], u["eps"], u["alpha"], usteps, device, bs)
            acc = acc_float(sy["eval"], xa, ys[:n], device, bs)
            logger.log(exp="defense_unbounded", defense=sy["defense"], seed=sy["seed"], variant=v, eps=u["eps"],
                       steps=usteps, robust_acc=acc, n=n)
            print(f"[unbounded] {sy['defense']:12s} {v:8s}: robust acc {acc:6.2f}%  (should be ~0)")


def stage_patch_train(cfg, systems, device, smoke, logger):
    pc, d, size = cfg["patch"], cfg["data"], cfg["defense"]["size"]
    side = patch_side(size, d["image_size"])
    eot = EOT.from_cfg(cfg["eot"], d["image_size"])
    xtr, ytr = load_split(cfg, "train")
    x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
    for sy in systems:
        for v, am in sy["attack"].items():
            prefix = f"{sy['defense']}_{v}_"
            path = patch_file(cfg, size, sy["seed"], True, smoke, prefix=prefix)
            if path.exists():
                print(f"[skip] {path.name} exists")
                continue
            print(f"[train] adaptive patch: {sy['defense']} / {v}, seed {sy['seed']}")
            set_seed(50_000 + sy["seed"] * 100 + VARIANT_ID[(sy["defense"], v)])
            tic = time.time()
            iters = pc["iters"] * (cfg["defense"].get("long_iters_factor", 3) if is_long(v) else 1)
            patch, hist = train_patch(am, x_stop_train, side, d["target_class"], eot,
                                      3 if smoke else iters, pc["batch_size"], pc["lr"],
                                      pc["central_frac"], device, pc["log_every"])
            save_patch(cfg, patch, size, sy["seed"], True, smoke,
                       {"size": size, "side": side, "seed": sy["seed"], "eot": True, "defense": sy["defense"],
                        "variant": v, "iters": len(hist), "history": hist}, prefix=prefix)
            logger.log(exp="defense_patch_train", defense=sy["defense"], seed=sy["seed"], variant=v, size=size,
                       final_loss=hist[-1]["loss"], final_batch_tsr=hist[-1]["batch_tsr"],
                       sec=round(time.time() - tic, 1), history=hist)


def stage_patch_eval(cfg, systems, device, smoke, logger):
    d, size = cfg["data"], cfg["defense"]["size"]
    side = patch_side(size, d["image_size"])
    eot = EOT.from_cfg(cfg["eot"], d["image_size"])
    xs = stop_test_set(cfg, smoke)
    for sy in systems:
        src = sy["source_seed"]
        patches = {}
        p2 = patch_file(cfg, size, src, True, smoke)                  # the Phase 2 patch (undefended model)
        if p2.exists():
            patches["nonadaptive"] = torch.load(p2)["patch"].to(device)
        else:
            print(f"!! missing Phase 2 patch {p2.name}")
        for v in sy["attack"]:
            f = patch_file(cfg, size, sy["seed"], True, smoke, prefix=f"{sy['defense']}_{v}_")
            if f.exists():
                patches[f"adaptive_{v}"] = torch.load(f)["patch"].to(device)
            else:
                print(f"!! missing adaptive patch {f.name} (run --stage patch_train)")
        patches["noise_control"] = control_patch("noise", side, src, device)
        patches["no_patch"] = None
        for name, patch in patches.items():
            res = eval_basic(sy["eval"], patch, side, xs, cfg, eot, device, smoke)
            for cond, r in res.items():
                logger.log(exp="defense_patch_eval", defense=sy["defense"], seed=sy["seed"], patch=name,
                           condition=cond, size=size, **r)
            print(f"[patch] {sy['defense']:12s} s{sy['seed']} {name:16s} TSR none {res['none']['tsr']:5.1f}%  "
                  f"EOT {res['eot']['tsr']:5.1f}%  (UMR EOT {res['eot']['umr']:5.1f}%)")


def main() -> None:
    ap = base_argparser("Phase 4: defenses vs non-adaptive and adaptive attacks")
    ap.add_argument("--stage", choices=["all", "clean", "pgd", "patch_train", "patch_eval"], default="all")
    ap.add_argument("--defense", nargs="+", default=None,
                    help="only these defenses (e.g. adv_training); results files are append-only, figures keep the latest row")
    args = ap.parse_args()
    cfg = config_from_args(args)
    device, smoke = get_device(), args.smoke
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "defense.jsonl"), cfg)
    base, systems = build_systems(cfg, device, smoke)
    if args.defense:
        systems = [s for s in systems if s["defense"] in args.defense]
    print("systems:", ", ".join(f"{s['defense']}/s{s['seed']}" for s in systems))
    # Patches first: they are the slowest part, and the patch columns are the core of Table 3.
    if args.stage in ("all", "patch_train"):
        stage_patch_train(cfg, systems, device, smoke, logger)
    if args.stage in ("all", "patch_eval"):
        stage_patch_eval(cfg, systems, device, smoke, logger)
    if args.stage in ("all", "clean"):
        stage_clean(cfg, systems, device, smoke, logger)
    if args.stage in ("all", "pgd"):
        stage_pgd(cfg, base, systems, device, smoke, logger)


if __name__ == "__main__":
    main()
