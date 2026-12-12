"""v1.1 follow-up: patch-side experiments (design pre-registered in NOTES.md, 12 Dec 2026; configs/v11.yaml).

    python -m src.followup --config configs/patch.yaml configs/planner.yaml configs/v11.yaml --stage far
    python -m src.followup --config configs/train.yaml configs/patch.yaml configs/v11.yaml --stage erase

far    (H8b) the adaptive attacker against Stop memory. The latch helps in v1.0 because the Phase 2 patch is
       weak while the sign is still small. This patch is optimised exactly like Phase 2 (same EOT, 2,000
       iterations, stop_train only) plus one more EOT transform: a down-up resample to p px, p uniform in
       [32, 64], the range the detector-crop camera produces.     -> results/patches/10pct_s<seed>_far.pt
       Evaluated per image on stop_test with the Phase 2 fixed draws, with the standard EOT and with the
       resample added (drawn last, so every other parameter is the same draw: paired); the Phase 2 patch
       is evaluated the same way for comparison. In the loop: python -m src.planner ... --v11.
erase  (H11, optional) ResNet-18 s0-2 retrained with occlusion augmentation (noise-filled rectangles):
       clean accuracy; grey / noise 10% patches under EOT; a fresh 10% EOT patch against each model.
All rows -> results/v11.jsonl; table: python -m src.figures --phase 10
"""
from __future__ import annotations

import copy
import time

import torch

from src.attacks import patch_side
from src.data import class_subset, load_split
from src.eot import EOT
from src.models import load_model
from src.patch import control_patch, eval_basic, patch_file, save_patch, stop_test_set, train_patch
from src.train import checkpoint_name
from src.utils import ResultsLogger, base_argparser, config_from_args, get_device, out_path, set_seed


def frozen(cfg, seed, smoke, device, tag=""):
    path = out_path(cfg, "checkpoints", checkpoint_name("resnet18", seed, False, smoke, tag))
    if not path.exists():
        print(f"!! missing {path.name}")
        return None
    m = load_model("resnet18", cfg, path, device)
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m


def log_eval(logger, res, **tags):
    for cond, r in res.items():
        logger.log(**tags, condition=cond, **r)


def stage_far(cfg, device, smoke, logger):
    pc, d, fv = cfg["patch"], cfg["data"], cfg["v11"]["far"]
    H, size = d["image_size"], fv["size"]
    side = patch_side(size, H)
    eot = EOT.from_cfg(cfg["eot"], H)
    eot_res = EOT.from_cfg({**cfg["eot"], "resolution_px": fv["resolution_px"]}, H)
    xtr, ytr = load_split(cfg, "train")
    x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
    xs = stop_test_set(cfg, smoke)
    for seed in ([0] if smoke else cfg["v11"]["seeds"]):
        model = frozen(cfg, seed, smoke, device)
        if model is None:
            continue
        path = patch_file(cfg, size, seed, True, smoke, suffix="_far")
        if path.exists():
            print(f"[skip] {path.name} exists")
        else:
            print(f"[train] resolution-adaptive 10% patch, seed {seed}")
            set_seed(fv["seed_base"] + seed)
            tic = time.time()
            patch, hist = train_patch(model, x_stop_train, side, d["target_class"], eot_res,
                                      3 if smoke else pc["iters"], pc["batch_size"], pc["lr"], pc["central_frac"],
                                      device, pc["log_every"])
            save_patch(cfg, patch, size, seed, True, smoke,
                       {"size": size, "side": side, "seed": seed, "eot": True, "model": "resnet18",
                        "resolution_px": fv["resolution_px"], "iters": len(hist), "history": hist}, suffix="_far")
            logger.log(exp="v11_far_train", seed=seed, size=size, final_loss=hist[-1]["loss"],
                       final_batch_tsr=hist[-1]["batch_tsr"], sec=round(time.time() - tic, 1), history=hist)
        patches = {"far": torch.load(path, map_location="cpu")["patch"].to(device)}
        p2 = patch_file(cfg, size, seed, True, smoke)
        if p2.exists():
            patches["phase2"] = torch.load(p2, map_location="cpu")["patch"].to(device)
        for name, patch in patches.items():
            for eot_name, e in (("standard", eot), ("with_resample", eot_res)):
                res = eval_basic(model, patch, side, xs, cfg, e, device, smoke)
                log_eval(logger, res, exp="v11_far_eval", seed=seed, patch=name, eot=eot_name, size=size)
                print(f"[eval] seed {seed} {name:6s} EOT {eot_name:13s}: TSR none {res['none']['tsr']:5.1f}%  "
                      f"EOT {res['eot']['tsr']:5.1f}%")


def stage_erase(cfg, device, smoke, logger):
    from src.train import train
    ev, d, pc = cfg["v11"]["erase"], cfg["data"], cfg["patch"]
    H, size = d["image_size"], 0.10
    side = patch_side(size, H)
    eot = EOT.from_cfg(cfg["eot"], H)
    xtr, ytr = load_split(cfg, "train")
    x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
    xs = stop_test_set(cfg, smoke)
    cfg_e = copy.deepcopy(cfg)
    cfg_e["train"]["erase"] = {k: ev[k] for k in ("p", "area", "ratio")}
    for seed in ([0] if smoke else cfg["v11"]["seeds"]):
        ck = out_path(cfg, "checkpoints", checkpoint_name("resnet18", seed, False, smoke, "_erase"))
        if not ck.exists() or torch.load(ck, map_location="cpu")["epoch"] + 1 < (1 if smoke else cfg["train"]["epochs"]):
            print(f"[train] ResNet-18 seed {seed} with occlusion augmentation")
            train(cfg_e, seed, smoke)                  # resumable; logs exp=train with erase=... to train.jsonl
        for model_name, tag in (("undefended", ""), ("erase", "_erase")):
            model = frozen(cfg, seed, smoke, device, tag)
            if model is None:
                continue
            for kind in ("grey", "noise"):
                res = eval_basic(model, control_patch(kind, side, seed, device), side, xs, cfg, eot, device, smoke)
                log_eval(logger, res, exp="v11_erase_eval", seed=seed, model=model_name, patch=kind, size=size)
            res = eval_basic(model, None, side, xs, cfg, eot, device, smoke)
            log_eval(logger, res, exp="v11_erase_eval", seed=seed, model=model_name, patch="none", size=size)
            if model_name == "undefended":
                patch = torch.load(patch_file(cfg, size, seed, True, smoke), map_location="cpu")["patch"].to(device)
            else:
                path = patch_file(cfg, size, seed, True, smoke, prefix="erase_")
                if not path.exists():
                    print(f"[train] 10% EOT patch against the occlusion-augmented model, seed {seed}")
                    set_seed(ev["patch_seed_base"] + seed)
                    patch, hist = train_patch(model, x_stop_train, side, d["target_class"], eot,
                                              3 if smoke else pc["iters"], pc["batch_size"], pc["lr"],
                                              pc["central_frac"], device, pc["log_every"])
                    save_patch(cfg, patch, size, seed, True, smoke,
                               {"size": size, "side": side, "seed": seed, "eot": True, "model": "resnet18_erase",
                                "iters": len(hist), "history": hist}, prefix="erase_")
                patch = torch.load(path, map_location="cpu")["patch"].to(device)
            res = eval_basic(model, patch, side, xs, cfg, eot, device, smoke)
            log_eval(logger, res, exp="v11_erase_eval", seed=seed, model=model_name, patch="adv", size=size)
            print(f"[erase] seed {seed} {model_name:10s}: adv TSR EOT {res['eot']['tsr']:5.1f}%")


def main() -> None:
    ap = base_argparser("v1.1 follow-up: resolution-adaptive patch / occlusion-augmented training")
    ap.add_argument("--stage", choices=["far", "erase"], required=True)
    args = ap.parse_args()
    cfg = config_from_args(args)
    device = get_device()
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if args.smoke else "") + "v11.jsonl"), cfg)
    {"far": stage_far, "erase": stage_erase}[args.stage](cfg, device, args.smoke, logger)


if __name__ == "__main__":
    main()
