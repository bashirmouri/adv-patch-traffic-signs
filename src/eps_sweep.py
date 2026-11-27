"""Phase 1 / RQ1: how fast does the clean classifier fail under L-inf attacks?

    python -m src.eps_sweep --config configs/eps_sweep.yaml            # all seeds in config
    python -m src.eps_sweep --config configs/eps_sweep.yaml --smoke    # tiny CPU check

For every seed's checkpoint, on the SAME fixed 2,000-image test subset:
  1. clean accuracy, then robust accuracy for FGSM, PGD-10, PGD-50 at each eps
  2. cross-check: our PGD vs torchattacks.PGD (same eps, alpha, steps)
  3. sanity: an unbounded attack (eps = 1) must drive accuracy to ~0%
  4. (seed 0 only) 8 qualitative examples for Fig. 1b, saved as .npz
All numbers go to results/eps_sweep.jsonl; figures are made by src/figures.py.
"""
from __future__ import annotations

import numpy as np
import torch

from src.attacks import fgsm, pgd
from src.data import fixed_subset, load_split, to_float
from src.models import load_model
from src.train import checkpoint_name
from src.utils import (ResultsLogger, base_argparser, config_from_args, get_device, out_path,
                       read_jsonl, set_seed)


def attack_batches(model, images_u8, labels, attack_fn, device, batch_size):
    """Run attack_fn(x, y) -> x_adv over the dataset; return (adversarial predictions, labels)."""
    preds = []
    for i in range(0, len(labels), batch_size):
        x = to_float(images_u8[i:i + batch_size].to(device))
        y = labels[i:i + batch_size].to(device)
        x_adv = attack_fn(x, y)
        with torch.no_grad():
            preds.append(model(x_adv).argmax(1).cpu())
    return torch.cat(preds)


def robust_acc(model, images_u8, labels, attack_fn, device, batch_size) -> float:
    preds = attack_batches(model, images_u8, labels, attack_fn, device, batch_size)
    return 100.0 * (preds == labels).float().mean().item()


def make_attack(name: str, model, eps: float, alpha_frac: float, max_steps: int | None = None):
    """Name -> function (x, y) -> x_adv. alpha = eps * alpha_frac for PGD.
    max_steps caps PGD iterations (smoke tests only)."""
    if name == "clean":
        return lambda x, y: x
    if name == "FGSM":
        return lambda x, y: fgsm(model, x, y, eps)
    if name.startswith("PGD-"):
        steps = _cap(int(name.split("-")[1]), max_steps)
        return lambda x, y: pgd(model, x, y, eps, eps * alpha_frac, steps, random_start=True)
    raise ValueError(name)


def _cap(steps: int, max_steps: int | None) -> int:
    return steps if max_steps is None else min(steps, max_steps)


def run_seed(cfg: dict, seed: int, xs, ys, device, logger, smoke: bool) -> None:
    c = cfg["eps_sweep"]
    ckpt = out_path(cfg, "checkpoints", checkpoint_name(c["model"], seed, adv=False, smoke=smoke))
    if not ckpt.exists():
        print(f"!! missing checkpoint {ckpt}, skipping seed {seed}")
        return
    model = load_model(c["model"], cfg, ckpt, device)
    bs = c["batch_size"]
    eps_list = [8] if smoke else c["eps_255"]
    ms = 2 if smoke else None  # smoke: 2 attack steps max - checks the code path, not the numbers
    common = {"model": c["model"], "seed": seed, "n": len(ys), "subset_seed": c["subset_seed"]}

    # 1. clean + eps sweep
    set_seed(seed)
    clean = robust_acc(model, xs, ys, make_attack("clean", model, 0, 0), device, bs)
    logger.log(exp="eps_sweep", attack="clean", eps_255=0, eps=0.0, robust_acc=clean, **common)
    print(f"seed {seed}: clean acc on subset = {clean:.2f}%")
    for e255 in eps_list:
        eps = e255 / 255
        for name in c["attacks"]:
            set_seed(seed * 100 + e255)  # same random start regardless of run order
            acc = robust_acc(model, xs, ys, make_attack(name, model, eps, c["alpha_frac"], ms), device, bs)
            logger.log(exp="eps_sweep", attack=name, eps_255=e255, eps=eps, robust_acc=acc,
                       alpha=eps * c["alpha_frac"] if name != "FGSM" else None, **common)
            print(f"seed {seed}: eps={e255}/255 {name:7s} robust acc = {acc:6.2f}%")

    # 2. cross-check against torchattacks
    import torchattacks
    cc = c["crosscheck"]
    xc, yc = (xs[:32], ys[:32]) if smoke else (xs[:cc["n_images"]], ys[:cc["n_images"]])
    for e255 in cc["eps_255"]:
        eps = e255 / 255
        alpha = eps * c["alpha_frac"]
        set_seed(seed)
        ours = robust_acc(model, xc, yc, lambda x, y: pgd(model, x, y, eps, alpha, _cap(cc["steps"], ms)), device, bs)
        ta = torchattacks.PGD(model, eps=eps, alpha=alpha, steps=_cap(cc["steps"], ms), random_start=True)
        set_seed(seed)
        theirs = robust_acc(model, xc, yc, lambda x, y: ta(x, y), device, bs)
        logger.log(exp="crosscheck", attack=f"PGD-{cc['steps']}", eps_255=e255, eps=eps,
                   ours_acc=ours, torchattacks_acc=theirs, abs_diff=abs(ours - theirs),
                   **{**common, "n": len(yc)})
        flag = "OK" if abs(ours - theirs) <= 1.0 else "MISMATCH"
        print(f"seed {seed}: crosscheck eps={e255}/255 ours={ours:.2f}% torchattacks={theirs:.2f}% [{flag}]")

    # 3. unbounded sanity check
    su = c["sanity_unbounded"]
    n = 32 if smoke else su["n_images"]
    set_seed(seed)
    acc = robust_acc(model, xs[:n], ys[:n],
                     lambda x, y: pgd(model, x, y, su["eps"], su["alpha"], _cap(su["steps"], ms)), device, bs)
    logger.log(exp="sanity_unbounded", attack=f"PGD-{su['steps']}", eps=su["eps"], robust_acc=acc,
               **{**common, "n": n})
    print(f"seed {seed}: unbounded PGD (eps=1) robust acc = {acc:.2f}%  (should be ~0)")

    # 4. qualitative examples for Fig. 1b
    ex = c["examples"]
    if seed == ex["seed"]:
        xe, ye = xs[:ex["n"]], ys[:ex["n"]]
        x = to_float(xe.to(device))
        eps = ex["eps_255"] / 255
        set_seed(seed)
        x_adv = pgd(model, x, ye.to(device), eps, eps * c["alpha_frac"], _cap(ex["steps"], ms))
        with torch.no_grad():
            p_clean = model(x).argmax(1).cpu().numpy()
            p_adv = model(x_adv).argmax(1).cpu().numpy()
        path = out_path(cfg, "results", "examples", ("smoke_" if smoke else "") + "fig1b_examples.npz")
        np.savez_compressed(path, clean=x.cpu().numpy().astype(np.float16),
                            adv=x_adv.cpu().numpy().astype(np.float16), labels=ye.numpy(),
                            pred_clean=p_clean, pred_adv=p_adv, eps_255=ex["eps_255"], steps=ex["steps"])
        print(f"saved examples to {path}")


def main() -> None:
    ap = base_argparser("Epsilon sweep: FGSM / PGD robust accuracy")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-run seeds that are already complete")
    args = ap.parse_args()
    cfg = config_from_args(args)
    c = cfg["eps_sweep"]
    device = get_device()

    xte, yte = load_split(cfg, "test")
    xs, ys = fixed_subset(xte, yte, 32 if args.smoke else c["n_images"], seed=c["subset_seed"])
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if args.smoke else "") + "eps_sweep.jsonl"), cfg)
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    # Resume support: a seed is finished once its last step (the unbounded sanity
    # check) has been logged. Skip finished seeds unless --force.
    done = set()
    if logger.path.exists() and not args.force:
        done = {r["seed"] for r in read_jsonl(logger.path)
                if r["exp"] == "sanity_unbounded" and r["model"] == c["model"]}
    for s in seeds:
        if s in done:
            print(f"seed {s} already complete in {logger.path.name}, skipping (use --force to redo)")
            continue
        run_seed(cfg, s, xs, ys, device, logger, args.smoke)


if __name__ == "__main__":
    main()
