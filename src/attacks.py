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


def _input_grad(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gradient of the summed cross-entropy loss w.r.t. the input pixels."""
    x = x.detach().requires_grad_(True)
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
        steps: int, random_start: bool = True, targeted: bool = False) -> torch.Tensor:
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
        grad = _input_grad(model, x_adv, y)
        x_adv = project_linf(x_adv + direction * alpha * grad.sign(), x_clean, eps)
    return x_adv.detach()
