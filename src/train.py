"""Train a GTSRB classifier (clean, or PGD adversarial training).

    python -m src.train --config configs/train.yaml --set train.model=resnet18 seed=0
    python -m src.train --config configs/train.yaml --smoke          # 2 batches, CPU-friendly

Checkpoints go to  checkpoints/<model>_s<seed>[_adv].pt  after EVERY epoch
(model + optimiser + scheduler + epoch), and training resumes from that file
automatically, so a Colab disconnect costs at most one epoch.
The final clean test accuracy is appended to results/train.jsonl.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attacks import pgd
from src.data import class_subset, fixed_subset, load_split, make_loader, to_float, train_augmentation
from src.models import build_model
from src.utils import (ResultsLogger, accuracy, base_argparser, config_from_args, get_device,
                       out_path, set_seed)


def checkpoint_name(model_name: str, seed: int, adv: bool, smoke: bool = False, tag: str = "") -> str:
    """tag: v1.1 variants, e.g. '_erase' (occlusion-augmented). Empty = the v1.0 names, unchanged."""
    return f"{model_name}_s{seed}{'_adv' if adv else ''}{tag}{'_smoke' if smoke else ''}.pt"


@torch.no_grad()
def predict(model: nn.Module, images_u8: torch.Tensor, device, batch_size: int = 512) -> torch.Tensor:
    """Predicted labels for a uint8 image tensor (model must already be in eval mode)."""
    preds = []
    for i in range(0, len(images_u8), batch_size):
        x = to_float(images_u8[i:i + batch_size].to(device))
        preds.append(model(x).argmax(1).cpu())
    return torch.cat(preds)


def build_optimizer(model: nn.Module, t: dict) -> torch.optim.Optimizer:
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"],
                               weight_decay=t["weight_decay"], nesterov=True)
    if t["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    raise ValueError(t["optimizer"])


def train(cfg: dict, seed: int, smoke: bool = False) -> dict:
    t, d = cfg["train"], cfg["data"]
    device = get_device()
    set_seed(seed)

    xtr, ytr = load_split(cfg, "train")
    xte, yte = load_split(cfg, "test")
    if smoke:  # tiny run: checks the whole code path, not the numbers
        # random (not first-N) subset: the train split is sorted by class
        xtr, ytr = fixed_subset(xtr, ytr, 256)
        xte, yte = fixed_subset(xte, yte, 256)
        t = {**t, "epochs": 1}

    model = build_model(t["model"], cfg).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    opt = build_optimizer(model, t)
    # Cosine decay from lr to 0 over all epochs, stepped once per epoch.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    use_amp = t["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    augment = train_augmentation().to(device)
    erase = t.get("erase")                       # v1.1 optional: occlusion augmentation (None = v1.0)
    if erase:
        from src.data import NoiseErasing
        eraser = NoiseErasing(erase["p"], erase["area"], erase["ratio"])
    tag = "_erase" if erase else ""

    ckpt_path = out_path(cfg, "checkpoints", checkpoint_name(t["model"], seed, t["adv"], smoke, tag))
    start_epoch, history = 0, []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"]); scaler.load_state_dict(ckpt["scaler"])
        start_epoch, history = ckpt["epoch"] + 1, ckpt["history"]
        print(f"Resumed from {ckpt_path} at epoch {start_epoch}")

    loader = make_loader(xtr, ytr, t["batch_size"], shuffle=True, seed=seed)
    for epoch in range(start_epoch, t["epochs"]):
        # Re-seed per epoch so a resumed run sees the same shuffles/augmentations
        # as an uninterrupted one would have.
        set_seed(seed * 1000 + epoch)
        loader.generator.manual_seed(seed * 1000 + epoch)
        model.train()
        tic, n_seen, loss_sum, correct = time.time(), 0, 0.0, 0
        for b, (xb, yb) in enumerate(loader):
            if smoke and b >= 2:
                break
            xb, yb = to_float(xb.to(device, non_blocking=True)), yb.to(device, non_blocking=True)
            with torch.no_grad():
                xb = augment(xb).clamp(0.0, 1.0)
                if erase:
                    xb = eraser(xb)
            if t["adv"]:
                # Madry et al.: train on the worst case inside the eps-ball.
                # Attack generated in eval mode so BatchNorm statistics are not
                # updated with adversarial batches during the 7 attack steps.
                model.eval()
                xb = pgd(model, xb, yb, t["adv_eps"], t["adv_alpha"], t["adv_steps"], random_start=True,
                         amp=use_amp)  # fp16 attack steps: ~3x faster on a T4 (see attacks._input_grad)
                model.train()
            if device.type == "cuda":
                xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            n_seen += len(yb)
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        sched.step()

        rec = {"epoch": epoch, "train_loss": loss_sum / n_seen, "train_acc": 100.0 * correct / n_seen,
               "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - tic, 1)}
        if (epoch + 1) % t["eval_every"] == 0 or epoch + 1 == t["epochs"]:
            model.eval()
            rec["test_acc"] = accuracy(predict(model, xte, device), yte)
        history.append(rec)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
                    "model_name": t["model"], "seed": seed, "adv": t["adv"]}, ckpt_path)

    # Final evaluation: overall clean accuracy + accuracy on the two classes we attack.
    model.eval()
    preds = predict(model, xte, device)
    xs, ys = class_subset(xte, yte, d["stop_class"])
    result = {
        "exp": "train", "model": t["model"], "seed": seed, "adv": t["adv"], "smoke": smoke,
        "epochs": t["epochs"], "clean_acc": accuracy(preds, yte),
        "stop_acc": accuracy(predict(model, xs, device), ys),
        "n_test": len(yte), "checkpoint": str(ckpt_path), "history": history,
    }
    if erase:
        result["erase"] = erase
    # Smoke runs log to a separate, git-ignored file so they never pollute real results.
    ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "train.jsonl"), cfg).log(**result)
    print(f"[{t['model']} seed {seed}{' adv' if t['adv'] else ''}] clean test acc = {result['clean_acc']:.2f}%, "
          f"Stop acc = {result['stop_acc']:.2f}%")
    return result


def main() -> None:
    ap = base_argparser("Train a GTSRB classifier")
    ap.add_argument("--seed", type=int, default=None, help="single seed (default: all seeds in config)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    for s in seeds:
        train(cfg, s, smoke=args.smoke)


if __name__ == "__main__":
    main()
