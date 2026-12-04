"""Phase 2 / RQ2: universal targeted adversarial patch with EOT.

    python -m src.patch --config configs/patch.yaml            # train missing patches, then evaluate all
    python -m src.patch --config configs/patch.yaml --stage train
    python -m src.patch --config configs/patch.yaml --stage eval
    python -m src.patch --config configs/patch.yaml --smoke    # tiny CPU check

Threat model: white-box, targeted (Stop -> Speed limit 80), one universal
sticker of a fixed size placed somewhere on the sign face.

TRAIN (per seed s, size f; resumable - an existing patch file is skipped):
    patch ~ U[0,1]^{3 x side x side}; Adam on
        L(delta) = - mean_i log p(Speed80 | t_i(apply_patch(x_i, delta, loc_i)))
    with x_i from stop_train, random loc_i and random EOT draw t_i every step,
    then clamp delta to [0,1]. Saved to results/patches/.
    Ablation: the same for 10% WITHOUT t_i (only the random location).

EVAL (always on stop_test = the 270 held-out Stop images):
    patch types: adversarial (EOT), adversarial (no EOT), random noise, grey, and none
    conditions:  'none'  - random location, no transform
                 'eot'   - 10 fixed EOT draws per image (identical for every patch)
                 'only:<type>' - one transform type at a time
                 'rotation=<a>' / 'scale=<s>' - exact sweeps for Fig. 3
    metrics:     TSR (% predicted Speed 80) and UMR (% not predicted Stop)
All rows -> results/patch.jsonl; figures/tables by `python -m src.figures --phase 2`.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from src.attacks import apply_patch, fixed_locations, patch_side, sample_locations
from src.data import class_subset, load_split, to_float
from src.eot import EOT, TRANSFORM_TYPES, slice_params
from src.models import load_model
from src.train import checkpoint_name
from src.utils import (ResultsLogger, base_argparser, config_from_args, get_device, out_path,
                       read_jsonl, set_seed, targeted_success_rate, untargeted_misclassification_rate)


def patch_file(cfg, size: float, seed: int, eot: bool, smoke: bool, ext: str = "pt",
               prefix: str = "", suffix: str = ""):
    """results/patches/[smoke_][prefix]<size>pct_s<seed>[_noeot][suffix].<ext>
    prefix = source-model tag for Phase 3 (e.g. 'mobilenetv2_'); suffix = variant (e.g. '_long')."""
    tag = f"{prefix}{round(size * 100)}pct_s{seed}{'' if eot else '_noeot'}{suffix}"
    return out_path(cfg, "results", "patches", f"{'smoke_' if smoke else ''}{tag}.{ext}")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_patch(model, x_train_u8, side: int, target: int, eot: EOT | None, iters: int, batch_size: int,
                lr: float, central_frac: float, device, log_every: int = 100, param: str = "clamp",
                loss_type: str = "logprob", kappa: float = 5.0, schedule: str | None = None, loc_fn=None):
    """Optimise one universal patch. Returns (patch [3,side,side] in [0,1], history list).

    model: one model, or a list of models (ensemble patch, Phase 3: the loss is the
           average over models, so the patch must fool all of them at once).
    param: 'clamp'   - optimise pixels directly, clip to [0,1] after each step (default)
           'sigmoid' - optimise unconstrained w, patch = sigmoid(w): always in (0,1), so no
                       pixel can get stuck at a clip boundary (convergence check, Phase 2)
    Phase 2b options (defaults = the original Phase 2 attack, bit for bit):
    loss_type: 'logprob' - minimise -log p(target)  (maximise the EOT expected log-probability)
               'margin'  - Carlini-Wagner margin  max(max_{j!=t} z_j - z_t, -kappa)  on the logits:
                           a sample stops pulling once the target wins by kappa, so the gradient
                           goes to the samples that are not fooled yet (the TSR is a count of wins)
    schedule:  None (constant lr) or 'cosine' (lr decays to 0 over `iters`)
    loc_fn:    None (random location in the central region, as in Phase 2) or a function
               n -> locations [n, 2] (e.g. attacker-chosen placement)
    """
    models = model if isinstance(model, (list, tuple)) else [model]
    init = torch.rand(3, side, side, device=device)
    if param == "clamp":
        w = init.requires_grad_(True)
        to_patch = lambda w_: w_
    elif param == "sigmoid":
        w = torch.logit(init.clamp(0.02, 0.98)).requires_grad_(True)
        to_patch = torch.sigmoid
    else:
        raise ValueError(param)
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters) if schedule == "cosine" else None
    if schedule not in (None, "cosine") or loss_type not in ("logprob", "margin"):
        raise ValueError((schedule, loss_type))
    target_vec = torch.full((batch_size,), target, device=device, dtype=torch.long)

    def objective(lg):
        if loss_type == "logprob":
            return F.cross_entropy(lg, target_vec)
        z_t = lg.gather(1, target_vec[:, None]).squeeze(1)
        z_other = lg.masked_fill(F.one_hot(target_vec, lg.shape[1]).bool(), float("-inf")).max(1).values
        return (z_other - z_t).clamp_min(-kappa).mean()
    n_train, history, tic = len(x_train_u8), [], time.time()
    for it in range(iters):
        idx = torch.randint(0, n_train, (batch_size,))
        x = to_float(x_train_u8[idx].to(device))
        loc = sample_locations(batch_size, side, x.shape[-1], central_frac) if loc_fn is None else loc_fn(batch_size)
        patch = to_patch(w)
        xp = apply_patch(x, patch, loc)
        if eot is not None:
            xp = eot(xp, eot.sample(batch_size, device=device))
        # cross-entropy towards the target = -mean log p(target | ...): minimising it
        # maximises the EOT objective (expected log-probability of the target class)
        all_logits = [m(xp) for m in models]
        loss = sum(objective(lg) for lg in all_logits) / len(models)
        logits = all_logits[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if it == 0:
            g = w.grad.abs().sum().item()
            if g == 0:  # PDF pitfall: a non-differentiable transform silently kills the gradient
                raise RuntimeError("patch.grad is zero: gradients do not reach the patch")
            print(f"  it 0: |patch.grad|_1 = {g:.3e} (non-zero: gradients reach the patch)")
        opt.step()
        if sched is not None:
            sched.step()
        if param == "clamp":
            with torch.no_grad():
                w.clamp_(0.0, 1.0)
        if (it + 1) % log_every == 0 or it == 0 or it + 1 == iters:
            tsr = targeted_success_rate(logits.argmax(1), target)
            history.append({"iter": it + 1, "loss": loss.item(), "batch_tsr": tsr})
            print(f"  it {it + 1:5d}  loss {loss.item():.4f}  batch TSR {tsr:5.1f}%  ({time.time() - tic:.0f}s)")
    return to_patch(w).detach(), history


def save_patch(cfg, patch, size, seed, eot, smoke, meta, prefix: str = "", suffix: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.save({"patch": patch.cpu(), **meta}, patch_file(cfg, size, seed, eot, smoke, "pt", prefix, suffix))
    plt.imsave(patch_file(cfg, size, seed, eot, smoke, "png", prefix, suffix),
               patch.cpu().clamp(0, 1).permute(1, 2, 0).numpy())


def stage_train(cfg, seeds, device, smoke, logger):
    pc, d = cfg["patch"], cfg["data"]
    xtr, ytr = load_split(cfg, "train")
    x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
    eot = EOT.from_cfg(cfg["eot"], d["image_size"])
    iters = 3 if smoke else pc["iters"]
    # 10% first: it is the headline size, so the first minutes of the log already show
    # whether the attack works (batch TSR should climb well above 0 within ~500 iterations).
    order = sorted(pc["sizes"], key=lambda f: (f != 0.10, -f))
    jobs = [(s, f, True) for s in seeds for f in order] + \
           [(s, f, False) for s in seeds for f in pc["no_eot_sizes"]]
    model_cache = {}
    for seed, size, use_eot in jobs:
        path = patch_file(cfg, size, seed, use_eot, smoke)
        if path.exists():
            print(f"[skip] {path.name} exists")
            continue
        if seed not in model_cache:
            ckpt = out_path(cfg, "checkpoints", checkpoint_name(pc["model"], seed, False, smoke))
            model_cache = {seed: load_model(pc["model"], cfg, ckpt, device)}
        model = model_cache[seed]
        for prm in model.parameters():
            prm.requires_grad_(False)  # only the patch is optimised
        side = patch_side(size, d["image_size"])
        print(f"[train] seed {seed} size {size:.0%} ({side}x{side}px) EOT={use_eot}")
        set_seed(10_000 + seed * 100 + round(size * 100) + (0 if use_eot else 50))
        tic = time.time()
        patch, hist = train_patch(model, x_stop_train, side, d["target_class"], eot if use_eot else None,
                                  iters, pc["batch_size"], pc["lr"], pc["central_frac"], device, pc["log_every"])
        meta = {"size": size, "side": side, "seed": seed, "eot": use_eot, "model": pc["model"],
                "iters": iters, "history": hist}
        save_patch(cfg, patch, size, seed, use_eot, smoke, meta)
        logger.log(exp="patch_train", model=pc["model"], seed=seed, size=size, side=side,
                   area_actual=side * side / d["image_size"] ** 2, eot=use_eot, iters=iters,
                   final_loss=hist[-1]["loss"], final_batch_tsr=hist[-1]["batch_tsr"],
                   sec=round(time.time() - tic, 1), history=hist)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_patched(model, x_u8, patch, loc, params, eot, device, bs):
    """Predictions for x (uint8) with `patch` (or None) at loc, then EOT params (or None)."""
    preds = []
    for i in range(0, len(x_u8), bs):
        sl = slice(i, i + bs)
        x = to_float(x_u8[sl].to(device))
        if patch is not None:
            x = apply_patch(x, patch, loc[sl])
        if params is not None:
            x = eot(x, slice_params(params, sl))
        preds.append(model(x).argmax(1).cpu())
    return torch.cat(preds)


def control_patch(kind: str, side: int, seed: int, device):
    if kind == "noise":
        g = torch.Generator().manual_seed(20_000 + seed * 100 + side)
        return torch.rand(3, side, side, generator=g).to(device)
    if kind == "grey":
        return torch.full((3, side, side), 0.5, device=device)
    raise ValueError(kind)


def eval_draws(cfg, eot: EOT, n: int, side: int, draws: int, device):
    """The fixed evaluation randomness for patches of a given side length.

    Returns (generator, loc_single [n,2], loc_repeated [n*draws,2], eot_params for n*draws).
    Seeded with eval_seed + side and always drawn in this order, so EVERY evaluation of a
    patch of this size - Phase 2, the convergence check, Phase 3 transfer - uses identical
    locations and viewing conditions. Numbers are therefore directly comparable (paired).
    The returned generator continues the stream (used for the per-transform draws).
    """
    pc, pe, H = cfg["patch"], cfg["patch_eval"], cfg["data"]["image_size"]
    g = torch.Generator().manual_seed(pe["eval_seed"] + side)
    loc1 = sample_locations(n, side, H, pc["central_frac"], g)
    loc_rep = sample_locations(n * draws, side, H, pc["central_frac"], g)
    params = eot.sample(n * draws, device=device, generator=g)
    return g, loc1, loc_rep, params


def stop_test_set(cfg, smoke: bool):
    xte, yte = load_split(cfg, "test")
    xs, _ = class_subset(xte, yte, cfg["data"]["stop_class"])   # stop_test: 270 held-out Stop images
    return xs[:16] if smoke else xs


def eval_basic(model, patch, side, xs, cfg, eot, device, smoke, fixed_jitter: int | None = None) -> dict:
    """TSR/UMR of one patch on stop_test: 'none' (no transform) and 'eot' (fixed draws).
    fixed_jitter: None = Phase 2 random placement; an int = attacker-chosen placement (centre +- jitter,
    Phase 2b), from its own fixed generator. The viewing conditions are the SAME draws either way."""
    pe, d = cfg["patch_eval"], cfg["data"]
    n, draws = len(xs), (1 if smoke else cfg["patch_eval"]["draws"])
    _, loc1, loc_rep, params = eval_draws(cfg, eot, n, side, draws, device)
    if fixed_jitter is not None:
        gl = torch.Generator().manual_seed(pe["eval_seed"] + side + 1000)
        H = d["image_size"]
        loc1 = fixed_locations(n, side, H, fixed_jitter, gl)
        loc_rep = fixed_locations(n * draws, side, H, fixed_jitter, gl)
    out = {}
    for cond, x_in, loc, prm in (("none", xs, loc1, None), ("eot", xs.repeat(draws, 1, 1, 1), loc_rep, params)):
        preds = predict_patched(model, x_in, patch, loc, prm, eot, device, pe["batch_size"])
        out[cond] = {"tsr": targeted_success_rate(preds, d["target_class"]),
                     "umr": untargeted_misclassification_rate(preds, d["stop_class"]), "n": len(preds)}
    return out


def stage_convergence(cfg, device, smoke, logger):
    """Phase 2 follow-up: is the weak 5% result a capacity limit or an optimisation failure?
    Re-optimise one (size, seed) with each variant in cfg['convergence'] and evaluate it under
    the SAME fixed draws as the original patch."""
    c, pc, d = cfg["convergence"], cfg["patch"], cfg["data"]
    seed, size = c["seed"], c["size"]
    side = patch_side(size, d["image_size"])
    xtr, ytr = load_split(cfg, "train")
    x_stop_train, _ = class_subset(xtr, ytr, d["stop_class"])
    xs = stop_test_set(cfg, smoke)
    eot = EOT.from_cfg(cfg["eot"], d["image_size"])
    model = load_model(pc["model"], cfg, out_path(cfg, "checkpoints", checkpoint_name(pc["model"], seed, False, smoke)), device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    for v in c["variants"]:
        suffix = f"_{v['name']}"
        path = patch_file(cfg, size, seed, True, smoke, "pt", suffix=suffix)
        if path.exists():
            print(f"[skip] {path.name} exists")
        else:
            iters = 3 if smoke else v["iters"]
            print(f"[convergence] seed {seed} size {size:.0%} variant {v}")
            set_seed(30_000 + seed * 100 + round(size * 100))
            tic = time.time()
            patch, hist = train_patch(model, x_stop_train, side, d["target_class"], eot, iters, pc["batch_size"],
                                      v["lr"], pc["central_frac"], device, pc["log_every"], param=v["param"])
            save_patch(cfg, patch, size, seed, True, smoke, {"size": size, "side": side, "seed": seed, "eot": True,
                       "model": pc["model"], "iters": iters, "variant": v, "history": hist}, suffix=suffix)
            logger.log(exp="convergence_train", model=pc["model"], seed=seed, size=size, variant=v["name"], **v,
                       final_loss=hist[-1]["loss"], final_batch_tsr=hist[-1]["batch_tsr"],
                       sec=round(time.time() - tic, 1), history=hist)
        patch = torch.load(path)["patch"].to(device)
        sat = ((patch < 0.01) | (patch > 0.99)).float().mean().item() * 100
        res = eval_basic(model, patch, side, xs, cfg, eot, device, smoke)
        for cond, r in res.items():
            logger.log(exp="convergence_eval", model=pc["model"], seed=seed, size=size, variant=v["name"],
                       condition=cond, saturated_pct=sat, **r)
        print(f"[convergence] {v['name']}: TSR none {res['none']['tsr']:.1f}%  EOT {res['eot']['tsr']:.1f}%  "
              f"saturated {sat:.0f}%")


def stage_eval(cfg, seeds, device, smoke, logger):
    pc, pe, d = cfg["patch"], cfg["patch_eval"], cfg["data"]
    xte, yte = load_split(cfg, "test")
    xs, _ = class_subset(xte, yte, d["stop_class"])          # stop_test: 270 held-out Stop images
    if smoke:
        xs = xs[:16]
    n, H = len(xs), d["image_size"]
    eot = EOT.from_cfg(cfg["eot"], H)
    draws = 1 if smoke else pe["draws"]
    bs = pe["batch_size"]
    xs_rep = xs.repeat(draws, 1, 1, 1)                        # image i, draw k -> row k*n + i
    stop, target = d["stop_class"], d["target_class"]
    rot_sweep = pe["rotation_sweep"][::6] if smoke else pe["rotation_sweep"]
    scale_sweep = pe["scale_sweep"][::5] if smoke else pe["scale_sweep"]

    for seed in seeds:
        ckpt = out_path(cfg, "checkpoints", checkpoint_name(pc["model"], seed, False, smoke))
        model = load_model(pc["model"], cfg, ckpt, device)
        # (patch_type, size, patch tensor or None)
        entries = [("none", 0.0, None)]
        for size in pc["sizes"]:
            side = patch_side(size, H)
            for eot_flag, ptype in ((True, "adv_eot"), (False, "adv_noeot")):
                if not eot_flag and size not in pc["no_eot_sizes"]:
                    continue
                f = patch_file(cfg, size, seed, eot_flag, smoke)
                if f.exists():
                    entries.append((ptype, size, torch.load(f)["patch"].to(device)))
                else:
                    print(f"!! missing {f.name}")
            entries.append(("noise", size, control_patch("noise", side, seed, device)))
            entries.append(("grey", size, control_patch("grey", side, seed, device)))

        for ptype, size, patch in entries:
            side = patch_side(size, H) if patch is not None else 1
            # Fixed randomness, identical for every patch of this size: the comparison is paired.
            g, loc1, loc_rep, params_eot = eval_draws(cfg, eot, n, side, draws, device)
            conds = [("none", loc1, None), ("eot", loc_rep, params_eot)]
            for t in TRANSFORM_TYPES:
                conds.append((f"only:{t}", loc_rep, eot.sample(n * draws, device=device, generator=g, only=t)))
            for a in rot_sweep:
                p = eot.identity(n, device); p["angle"] = torch.full((n,), float(a), device=device)
                conds.append((f"rotation={a}", loc1, p))
            for sc in scale_sweep:
                p = eot.identity(n, device); p["scale"] = torch.full((n,), float(sc), device=device)
                conds.append((f"scale={sc}", loc1, p))
            for cond, loc, params in conds:
                x_in = xs if len(loc) == n else xs_rep
                preds = predict_patched(model, x_in, patch, loc, params, eot, device, bs)
                logger.log(exp="patch_eval", model=pc["model"], seed=seed, patch_type=ptype, size=size,
                           side=side if patch is not None else 0, condition=cond, n=len(preds),
                           tsr=targeted_success_rate(preds, target),
                           umr=untargeted_misclassification_rate(preds, stop))
            print(f"[eval] seed {seed} {ptype:9s} {size:4.0%}: done ({len(conds)} conditions)")

        # Fig. 2 examples: seed 0, each EOT patch on the same stop_test images, one mild EOT draw
        if seed == min(seeds):
            k = min(pe["examples_n"], n)
            g = torch.Generator().manual_seed(pe["eval_seed"] + 1)
            params = eot.sample(k, device=device, generator=g)
            out = {"clean": to_float(xs[:k]).numpy().astype(np.float16)}
            with torch.no_grad():
                x0 = to_float(xs[:k].to(device))
                out["pred_clean_eot"] = model(eot(x0, params)).argmax(1).cpu().numpy()
                out["clean_eot"] = eot(x0, params).cpu().numpy().astype(np.float16)
                for ptype, size, patch in entries:
                    if ptype != "adv_eot":
                        continue
                    side = patch_side(size, H)
                    loc = sample_locations(k, side, H, pc["central_frac"], torch.Generator().manual_seed(5))
                    xp = eot(apply_patch(x0, patch, loc), params)
                    key = f"{round(size * 100)}"
                    out[f"patch_{key}"] = patch.cpu().numpy().astype(np.float16)
                    out[f"img_{key}"] = xp.cpu().numpy().astype(np.float16)
                    out[f"pred_{key}"] = model(xp).argmax(1).cpu().numpy()
            np.savez_compressed(out_path(cfg, "results", "examples",
                                         f"{'smoke_' if smoke else ''}fig2_examples.npz"), **out)


def main() -> None:
    ap = base_argparser("Universal targeted EOT patch (Phase 2)")
    ap.add_argument("--stage", choices=["all", "train", "eval", "convergence"], default="all")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    if args.smoke:
        cfg["patch"]["sizes"] = [0.10]
    device = get_device()
    seeds = [args.seed] if args.seed is not None else (cfg["seeds"][:1] if args.smoke else cfg["seeds"])
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if args.smoke else "") + "patch.jsonl"), cfg)
    if args.stage in ("all", "train"):
        stage_train(cfg, seeds, device, args.smoke, logger)
    if args.stage in ("all", "eval"):
        stage_eval(cfg, seeds, device, args.smoke, logger)
    if args.stage == "convergence":
        conv_logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if args.smoke else "") + "convergence.jsonl"), cfg)
        stage_convergence(cfg, device, args.smoke, conv_logger)


if __name__ == "__main__":
    main()
