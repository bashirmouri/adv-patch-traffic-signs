"""Input-preprocessing defenses (Phase 4, Defense B) and BPDA.

A preprocessing defense transforms the image before the classifier, hoping to destroy
the adversarial pattern:   prediction = f(g(x)),  g = JPEG compression or a median filter.

Everything works in [0, 1] pixel space on batches [B, 3, H, W], like the rest of the code.

Gradients - the whole point of Phase 4
--------------------------------------
* JPEG is NOT differentiable: quantising DCT coefficients and the uint8 round trip are
  step functions, and our implementation leaves autograd entirely (libjpeg on the CPU).
  An attacker who naively backpropagates through it gets no gradient at all -> gradient
  attacks "fail" -> the defense LOOKS robust. That is an obfuscated gradient
  (Athalye, Carlini & Wagner, 2018: "shattered gradients").
* The median filter IS differentiable almost everywhere (the output pixel equals one
  input pixel, so its gradient is 1 for that pixel and 0 for the other 8), but the
  gradient is very sparse.
* BPDA (Backward Pass Differentiable Approximation, Athalye et al. 2018): use the REAL
  g(x) in the forward pass, and pretend g(x) = x in the backward pass. Valid because
  g(x) ~ x (both defenses must keep clean images recognisable, so they stay close to the
  identity). Implemented with the straight-through trick:  x + (g(x) - x).detach()
  -> its value is g(x), its gradient is the identity.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class JPEG(nn.Module):
    """Real JPEG compression + decompression (libjpeg via Pillow), quality q, standard 4:2:0
    chroma subsampling.

    Not differentiable: the output never requires grad. Runs on the CPU (64x64 images,
    ~0.2 ms each), then moves back to the input's device. Deterministic.
    (Pillow rather than torchvision.io, whose JPEG codec is deprecated since torchvision 0.29.)
    """

    def __init__(self, quality: int = 50):
        super().__init__()
        self.quality = quality

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import io

        import numpy as np
        from PIL import Image
        x_u8 = (x.detach() * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out = np.empty_like(x_u8)
        for i, img in enumerate(x_u8):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=self.quality, subsampling=2)
            buf.seek(0)
            out[i] = np.asarray(Image.open(buf).convert("RGB"))
        return torch.from_numpy(out).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0

    def extra_repr(self) -> str:
        return f"quality={self.quality}"


class Median(nn.Module):
    """k x k median filter, reflect padding (so borders are not darkened by zeros).

    Pure torch: differentiable almost everywhere (gradient flows to the median pixel)."""

    def __init__(self, kernel: int = 3):
        super().__init__()
        assert kernel % 2 == 1
        self.kernel = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k, p = self.kernel, self.kernel // 2
        b, c, h, w = x.shape
        xp = F.pad(x, (p, p, p, p), mode="reflect")
        patches = xp.unfold(2, k, 1).unfold(3, k, 1)            # [B, C, H, W, k, k]
        return patches.reshape(b, c, h, w, k * k).median(dim=-1).values

    def extra_repr(self) -> str:
        return f"kernel={self.kernel}"


class BPDA(nn.Module):
    """Forward: g(x). Backward: identity (d g(x) / dx := I)."""

    def __init__(self, g: nn.Module):
        super().__init__()
        self.g = g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.g(x) - x).detach()


class Defended(nn.Module):
    """classifier(preprocess(x)). Behaves like any model (eval(), parameters(), ...), so the
    existing attack, patch-training and evaluation code works on it unchanged."""

    def __init__(self, preprocess: nn.Module, model: nn.Module):
        super().__init__()
        self.preprocess, self.model = preprocess, model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(self.preprocess(x))


def build_preprocess(name: str, cfg: dict, grad: str = "none") -> nn.Module:
    """name: 'jpeg' | 'median'.  grad: how an attacker differentiates through it:
         'none'  - the real op (JPEG: no gradient at all; median: its true sparse gradient)
         'bpda'  - real op forward, identity backward
         'exact' - same as 'none'; the name used when the true gradient IS the attack (median)
    """
    d = cfg["defense"]
    g = JPEG(d["jpeg_quality"]) if name == "jpeg" else Median(d["median_kernel"]) if name == "median" else None
    if g is None:
        raise ValueError(name)
    return BPDA(g) if grad == "bpda" else g
