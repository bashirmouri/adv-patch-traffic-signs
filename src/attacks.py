"""Adversarial attacks, implemented from scratch.

All functions take and return images in [0, 1] pixel space (the model
normalises internally) and never modify their inputs in place.

Conventions
-----------
* `model` must be in eval() mode - the caller's responsibility; we assert it,
  because attacking a model in train() mode silently uses batch statistics
  and dropout, which is a classic source of wrong numbers.
* Untargeted: maximise the loss of the TRUE label y  (push away from y).
  Targeted:   minimise the loss of the TARGET label y (pull towards y).
* Loss uses reduction="sum": the gradient sign is identical to "mean", but
  per-example gradients are not divided by the batch size, so they cannot
  underflow to exactly 0 for very confident predictions (sign(0) = 0 would
  mean "no step" for that image).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _check_eval(model: nn.Module) -> None:
    if model.training:
        raise RuntimeError("Attack called with model in train() mode; call model.eval() first.")


def _input_grad(model: nn.Module, x: torch.Tensor, y: torch.Tensor, amp: bool = False) -> torch.Tensor:
    """Gradient of the summed cross-entropy loss w.r.t. the input pixels.

    amp=True (adversarial training on a GPU only): forward/backward in float16 for speed.
    The loss is multiplied by 1024 first - this does not change the SIGN of any gradient
    entry (all attacks only use the sign), but stops tiny gradients underflowing to 0 in
    float16. If the result is not finite (overflow), the step is recomputed in float32.
    """
    x = x.detach().requires_grad_(True)
    if amp and x.is_cuda:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y, reduction="sum") * 1024.0
        (grad,) = torch.autograd.grad(loss, x)
        if torch.isfinite(grad).all():
            return grad
    loss = F.cross_entropy(model(x), y, reduction="sum")
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def fgsm(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float,
         targeted: bool = False) -> torch.Tensor:
    """Fast Gradient Sign Method (Goodfellow et al., 2015).

        x_adv = clip_[0,1]( x + eps * sign(grad_x L(f(x), y)) )      (untargeted)
        x_adv = clip_[0,1]( x - eps * sign(grad_x L(f(x), t)) )      (targeted, y = t)

    One step of size eps lands on a corner of the L-inf ball: every pixel
    moves by exactly +-eps (before the [0,1] clip).
    """
    _check_eval(model)
    direction = -1.0 if targeted else 1.0
    grad = _input_grad(model, x, y)
    return (x.detach() + direction * eps * grad.sign()).clamp(0.0, 1.0)


def project_linf(x_adv: torch.Tensor, x_clean: torch.Tensor, eps: float) -> torch.Tensor:
    """Project onto {x' : ||x' - x||_inf <= eps} intersected with [0,1]^d.

    Both sets are boxes, so their intersection is a box and the Euclidean
    projection is just an element-wise clip: first to [x-eps, x+eps], then to [0,1].
    """
    x_adv = torch.max(torch.min(x_adv, x_clean + eps), x_clean - eps)
    return x_adv.clamp(0.0, 1.0)


def pgd(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, alpha: float,
        steps: int, random_start: bool = True, targeted: bool = False, amp: bool = False) -> torch.Tensor:
    """Projected Gradient Descent, L-inf (Madry et al., 2018).

        x_0     = x + U(-eps, eps)            (random start, then projected)
        x_{k+1} = Proj_{B(x,eps) n [0,1]}( x_k + alpha * sign(grad L(f(x_k), y)) )

    Random start avoids the gradient being uninformative exactly at x (e.g.
    a locally flat loss) and makes repeated runs explore different starts.
    """
    _check_eval(model)
    direction = -1.0 if targeted else 1.0
    x_clean = x.detach()
    if random_start:
        x_adv = project_linf(x_clean + torch.empty_like(x_clean).uniform_(-eps, eps), x_clean, eps)
    else:
        x_adv = x_clean.clone()
    for _ in range(steps):
        grad = _input_grad(model, x_adv, y, amp)
        x_adv = project_linf(x_adv + direction * alpha * grad.sign(), x_clean, eps)
    return x_adv.detach()


# ----------------------------------------------------------------------------
# Patches (Phase 2)
# ----------------------------------------------------------------------------
def patch_side(area_frac: float, image_size: int = 64) -> int:
    """Side (px) of a square patch covering area_frac of the image:
    2% -> 9 px, 5% -> 14 px, 10% -> 20 px, 15% -> 25 px at 64x64."""
    return max(1, round((area_frac * image_size * image_size) ** 0.5))


def sample_locations(n: int, side: int, image_size: int = 64, central_frac: float = 0.6,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """Top-left (row, col) of n patches, uniform such that the WHOLE patch lies in the
    central `central_frac` of the image (where the sign is in GTSRB crops). Returns [n, 2] long."""
    margin = round(image_size * (1 - central_frac) / 2)          # 13 px at 64x64, 60%
    lo, hi = margin, image_size - margin - side                    # inclusive range for top-left
    if hi < lo:
        raise ValueError(f"patch side {side} does not fit in the central region")
    return torch.randint(lo, hi + 1, (n, 2), generator=generator)


def fixed_locations(n: int, side: int, image_size: int = 64, jitter: int = 3,
                    generator: torch.Generator | None = None) -> torch.Tensor:
    """Attacker-chosen placement (Phase 2b): the patch is centred on the sign, with a uniform
    placement error of +-jitter px per axis (a sticker is never stuck exactly in the same spot).
    Returns top-left (row, col) [n, 2] long."""
    c = (image_size - side) // 2
    return c + torch.randint(-jitter, jitter + 1, (n, 2), generator=generator)


def apply_patch(x: torch.Tensor, patch: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
    """Paste `patch` [3,s,s] onto every image of x [N,3,H,W] at top-left loc [N,2].

        x_patched = (1 - M) * x + M * P

    where M is a binary mask (1 inside the patch square) and P is the patch placed on a
    blank canvas. Differentiable w.r.t. `patch` (the slice assignment is recorded by
    autograd), not w.r.t. the location.
    """
    n, _, h, w = x.shape
    s = patch.shape[-1]
    dev = x.device
    loc = loc.to(dev)
    ar = torch.arange(s, device=dev)
    # index grids [n, s, s]: which image, which row, which column each patch pixel goes to
    rows = (loc[:, 0, None] + ar)[:, :, None].expand(n, s, s)
    cols = (loc[:, 1, None] + ar)[:, None, :].expand(n, s, s)
    imgs = torch.arange(n, device=dev)[:, None, None].expand(n, s, s)
    # out-of-place index_put is differentiable w.r.t. the values (the patch pixels);
    # vectorised: one kernel for the whole batch instead of a Python loop over images
    canvas = x.new_zeros(n, h, w, 3).index_put((imgs, rows, cols), patch.permute(1, 2, 0).expand(n, s, s, 3))
    mask = x.new_zeros(n, h, w).index_put((imgs, rows, cols), x.new_ones(n, s, s))
    canvas, mask = canvas.permute(0, 3, 1, 2), mask[:, None]
    return x * (1 - mask) + canvas * mask
