"""Phase 3 / RQ3: transferability of the 10% EOT patch to unseen models (black-box).

    # 1. victim/source models (same recipe as Phase 1, 15 epochs, seed 0):
    python -m src.train --config configs/train.yaml --seed 0 --set train.model=mobilenetv2 train.epochs=15
    python -m src.train --config configs/train.yaml --seed 0 --set train.model=vgg11 train.epochs=15
    # 2. source patches + transfer matrix:
    python -m src.transfer --config configs/patch.yaml configs/transfer.yaml

Threat model: black-box TRANSFER attacker. They own a surrogate model (the
"source"), optimise the patch on it with full gradients, and deploy it against
a "target" model whose weights they never see. Diagonal entries = white-box.

Sources (all 10%, EOT, seed 0 unless stated):
  resnet18 s0/s1/s2 - from Phase 2 (results/patches/10pct_s{0,1,2}.pt)
  mobilenetv2, vgg11 - optimised here       (results/patches/<model>_10pct_s0.pt)
  ensemble           - optimised on resnet18 s0 + mobilenetv2 s0 jointly (bonus)
Targets: resnet18 s0, s1, s2, mobilenetv2 s0, vgg11 s0.
Every (source, target) pair is evaluated on stop_test with the SAME fixed
locations and viewing conditions as Phase 2 (patch.eval_draws), so the
resnet18-s0 -> resnet18-s0 cell must reproduce the Phase 2 number exactly.
"""
from __future__ import annotations

import time

import torch

from src.attacks import patch_side
from src.data import class_subset, load_split
from src.eot import EOT
from src.models import load_model
from src.patch import control_patch, eval_basic, patch_file, save_patch, stop_test_set, train_patch
from src.train import checkpoint_name
from src.utils import ResultsLogger, base_argparser, config_from_args, get_device, out_path, set_seed


def load_frozen(cfg, name, seed, device, smoke):
    m = load_model(name, cfg, out_path(cfg, "checkpoints", checkpoint_name(name, seed, False, smoke)), device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main() -> None:
    ap = base_argparser("Phase 3: transfer matrix")
    ap.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    args = ap.parse_args()
    cfg = config_from_args(args)
    t, pc, d = cfg["transfer"], cfg["patch"], cfg["data"]
    device, smoke = get_device(), args.smoke
    size, seed = t["size"], t["seed"]
    side = patch_side(size, d["image_size"])
    eot = EOT.from_cfg(cfg["eot"], d["image_size"])
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "transfer.jsonl"), cfg)

    # Sources: name -> (patch file, list of (model, seed) it was optimised on)
    ens_tag = "ens_" + "_".join(t["ensemble"]) + "_"
    sources = {f"resnet18_s{s}": (patch_file(cfg, size, s, True, smoke), [("resnet18", s)]) for s in cfg["seeds"]}
    for m in t["source_models"]:
        sources[f"{m}_s{seed}"] = (patch_file(cfg, size, seed, True, smoke, prefix=f"{m}_"), [(m, seed)])
    sources["ensemble"] = (patch_file(cfg, size, seed, True, smoke, prefix=ens_tag), [(m, seed) for m in t["ensemble"]])

    # ---------------- train the missing source patches ----------------
    if args.stage in ("all", "train"):
        xtr, ytr = load_split(cfg, "train")
        x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
        for name, (path, opt_on) in sources.items():
            if path.exists():
                print(f"[skip] {path.name} exists")
                continue
            if name.startswith("resnet18_"):
                print(f"!! {path.name} missing - it should come from Phase 2")
                continue
            models = [load_frozen(cfg, m, s, device, smoke) for m, s in opt_on]
            print(f"[train] source {name}: 10% EOT patch on {opt_on}")
            set_seed(40_000 + list(sources).index(name))  # distinct, stable seed per source
            tic = time.time()
            patch, hist = train_patch(models, x_stop_train, side, d["target_class"], eot,
                                      3 if smoke else pc["iters"], pc["batch_size"], pc["lr"],
                                      pc["central_frac"], device, pc["log_every"])
            prefix = ens_tag if name == "ensemble" else f"{opt_on[0][0]}_"
            save_patch(cfg, patch, size, seed, True, smoke, {"size": size, "side": side, "seed": seed, "eot": True,
                       "optimised_on": opt_on, "iters": len(hist), "history": hist}, prefix=prefix)
            logger.log(exp="transfer_train", source=name, optimised_on=opt_on, size=size,
                       final_loss=hist[-1]["loss"], final_batch_tsr=hist[-1]["batch_tsr"],
                       sec=round(time.time() - tic, 1), history=hist)

    # ---------------- evaluate every source on every target ----------------
    if args.stage in ("all", "eval"):
        xs = stop_test_set(cfg, smoke)
        patches = {}
        for name, (path, opt_on) in sources.items():
            if path.exists():
                patches[name] = (torch.load(path)["patch"].to(device), opt_on)
            else:
                print(f"!! missing {path.name}, skipping source {name}")
        patches["noise_control"] = (control_patch("noise", side, seed, device), [])
        patches["no_patch"] = (None, [])
        for tm, ts in t["targets"]:
            ckpt = out_path(cfg, "checkpoints", checkpoint_name(tm, ts, False, smoke))
            if not ckpt.exists():
                print(f"!! missing target checkpoint {ckpt.name}, skipping")
                continue
            target = load_frozen(cfg, tm, ts, device, smoke)
            for name, (patch, opt_on) in patches.items():
                res = eval_basic(target, patch, side, xs, cfg, eot, device, smoke)
                white_box = (tm, ts) in [tuple(o) for o in opt_on]
                for cond, r in res.items():
                    logger.log(exp="transfer_eval", source=name, target=f"{tm}_s{ts}", target_model=tm,
                               target_seed=ts, white_box=white_box, condition=cond, size=size, **r)
                print(f"[eval] {name:15s} -> {tm}_s{ts:<2d} {'(white-box)' if white_box else '           '} "
                      f"TSR none {res['none']['tsr']:5.1f}%  EOT {res['eot']['tsr']:5.1f}%")


if __name__ == "__main__":
    main()
