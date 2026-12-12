"""Expectation over Transformation (EOT): differentiable random viewing conditions.

A physical sticker is seen from many angles, distances and lighting conditions.
EOT (Athalye et al., 2018) optimises the patch for the AVERAGE over a
distribution T of such transformations:

    max_delta  E_{t ~ T} [ log p(target | t(apply_patch(x, delta))) ]

The transformation is applied to the WHOLE patched image (sign + sticker
together), exactly as a camera would see the stuck-on patch.

Design: transformations are split into (1) sampling parameters and
(2) applying them deterministically. That gives us
  * random EOT draws for training               EOT.sample(n)
  * the SAME fixed draws for every patch at eval EOT.sample(n, generator=g)
  * one transform type at a time (breakdown)    EOT.sample(n, only="blur")
  * exact sweeps for Fig. 3                     EOT.identity(n) + set angle

Every operation is differentiable w.r.t. the input (grid_sample warps, a
Gaussian convolution, affine colour maps, additive noise), so gradients reach
the patch pixels. tests/test_patch_eot.py asserts patch.grad != 0.

Order of operations (camera model):
  geometry  -> one combined warp: rotation + scale about the centre, then a
               perspective (corner jitter) - a single resampling, so the image
               is interpolated once, not twice
  lighting  -> contrast around the image mean, then additive brightness
  optics    -> Gaussian blur (defocus / motion approximated as isotropic)
  sensor    -> additive Gaussian noise, then clamp to [0, 1]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from kornia.geometry.transform import get_perspective_transform, get_rotation_matrix2d, warp_perspective

TRANSFORM_TYPES = ("rotation", "scale", "perspective", "brightness", "contrast", "blur", "noise")


class EOT(nn.Module):
    def __init__(self, rotation_deg: float = 20.0, scale: tuple = (0.7, 1.2), perspective: float = 0.2,
                 brightness: float = 0.3, contrast: tuple = (0.7, 1.3), blur_sigma: tuple = (0.0, 1.5),
                 blur_kernel: int = 7, noise_std: float = 0.03, image_size: int = 64,
                 resolution_px: tuple | None = None):
        super().__init__()
        # v1.1: optional down-up resample (a far-away sign seen by a detector crop: few pixels, then
        # resized to the classifier input). None = off, and then NOTHING changes (no extra RNG draws).
        self.resolution_px = tuple(resolution_px) if resolution_px is not None else None
        self.rotation_deg, self.scale, self.perspective = rotation_deg, tuple(scale), perspective
        self.brightness, self.contrast = brightness, tuple(contrast)
        self.blur_sigma, self.blur_kernel, self.noise_std = tuple(blur_sigma), blur_kernel, noise_std
        self.size = image_size

    @classmethod
    def from_cfg(cls, e: dict, image_size: int = 64) -> "EOT":
        return cls(e["rotation_deg"], e["scale"], e["perspective"], e["brightness"], e["contrast"],
                   e["blur_sigma"], e["blur_kernel"], e["noise_std"], image_size, e.get("resolution_px"))

    # ------------------------------------------------------------------ params
    def identity(self, n: int, device="cpu") -> dict:
        """Parameters of the do-nothing transform."""
        z = torch.zeros(n, device=device)
        return {"angle": z.clone(), "scale": torch.ones(n, device=device),
                "corners": torch.zeros(n, 4, 2, device=device), "brightness": z.clone(),
                "contrast": torch.ones(n, device=device), "sigma": z.clone(), "noise": z.clone(),
                "noise_seed": None, "res": None}

    def sample(self, n: int, device="cpu", generator: torch.Generator | None = None,
               only: str | None = None) -> dict:
        """Random parameters for n images. only=<type> randomises just that type."""
        def U(lo, hi, *shape):
            return lo + (hi - lo) * torch.rand(n, *shape, generator=generator)

        p = self.identity(n)
        active = TRANSFORM_TYPES if only is None else (only,)
        assert all(a in TRANSFORM_TYPES for a in active), active
        if "rotation" in active:
            p["angle"] = U(-self.rotation_deg, self.rotation_deg)
        if "scale" in active:
            p["scale"] = U(*self.scale)
        if "perspective" in active:
            # each corner moves inwards by up to perspective * half the image size (kornia convention)
            p["corners"] = U(0.0, self.perspective * self.size / 2, 4, 2)
        if "brightness" in active:
            p["brightness"] = U(-self.brightness, self.brightness)
        if "contrast" in active:
            p["contrast"] = U(*self.contrast)
        if "blur" in active:
            p["sigma"] = U(*self.blur_sigma)
        if "noise" in active:
            p["noise"] = U(0.0, self.noise_std)
        # With a generator (fixed evaluation draws) the noise PATTERN is also seeded per image,
        # so every patch is evaluated under identical noise. Training (no generator) uses
        # fast on-device noise instead.
        if generator is not None:
            p["noise_seed"] = torch.randint(0, 2**31 - 1, (n,), generator=generator)
        # drawn LAST, so with the resample switched on every other parameter is unchanged (paired)
        if self.resolution_px is not None and only is None:
            lo, hi = self.resolution_px
            p["res"] = torch.randint(int(lo), int(hi) + 1, (n,), generator=generator)
        return {k: (v.to(device) if v is not None else None) for k, v in p.items()}

    # ------------------------------------------------------------------ apply
    def _geometry_matrix(self, p: dict, n: int, device) -> torch.Tensor:
        s = self.size
        c = (s - 1) / 2.0  # pixel-centre convention (align_corners=True)
        A = get_rotation_matrix2d(torch.full((n, 2), c, device=device), p["angle"],
                                  p["scale"].unsqueeze(1).repeat(1, 2))          # [n,2,3]
        A = torch.cat([A, torch.tensor([0.0, 0.0, 1.0], device=device).expand(n, 1, 3)], dim=1)
        src = torch.tensor([[0, 0], [s - 1, 0], [s - 1, s - 1], [0, s - 1]], dtype=torch.float32,
                           device=device).expand(n, 4, 2)
        inward = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=torch.float32, device=device)
        P = get_perspective_transform(src, src + p["corners"] * inward)            # [n,3,3]
        return P @ A  # first rotate/scale, then perspective

    def forward(self, x: torch.Tensor, p: dict) -> torch.Tensor:
        n, device = x.shape[0], x.device
        geom_is_identity = (p["angle"].abs().max() == 0 and (p["scale"] - 1).abs().max() == 0
                            and p["corners"].abs().max() == 0)
        if not geom_is_identity:
            M = self._geometry_matrix(p, n, device)
            # 'border' padding: areas that come into view repeat the edge pixels
            # instead of turning black (black frames would be an artefact no camera produces)
            x = warp_perspective(x, M, (self.size, self.size), padding_mode="border", align_corners=True)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * p["contrast"].view(n, 1, 1, 1) + mean + p["brightness"].view(n, 1, 1, 1)
        if p["sigma"].max() > 0:
            sig = p["sigma"].clamp_min(1e-3).view(n, 1).repeat(1, 2)  # sigma ~0 -> kernel ~ identity
            x = gaussian_blur2d(x, (self.blur_kernel, self.blur_kernel), sig, border_type="reflect")
        if p.get("res") is not None:
            x = resample(x, p["res"])
        if p["noise"].max() > 0:
            if p["noise_seed"] is None:
                noise = torch.randn_like(x)
            else:
                noise = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(int(sd)))
                                     for sd in p["noise_seed"].cpu()]).to(device)
            x = x + noise * p["noise"].view(n, 1, 1, 1)
        return x.clamp(0.0, 1.0)


def resample(x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """Down-up resample image i to res[i] px (area averaging) and back to the input size (bilinear).
    res[i] >= input size leaves image i unchanged. Differentiable (gradients reach the patch)."""
    size = x.shape[-1]
    res = res.to(x.device)
    out = x.clone()
    for r in torch.unique(res).tolist():
        if r >= size:
            continue
        m = res == r
        low = F.interpolate(x[m], size=(r, r), mode="area")
        out[m] = F.interpolate(low, size=(size, size), mode="bilinear", align_corners=False)
    return out


def slice_params(p: dict, sl) -> dict:
    """Parameters for a sub-batch (e.g. p for 2,700 fixed draws, evaluated 500 at a time)."""
    return {k: (v[sl] if v is not None else None) for k, v in p.items()}
