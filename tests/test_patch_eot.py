import pytest
import torch
import torch.nn as nn

from src.attacks import apply_patch, patch_side, sample_locations
from src.eot import EOT, TRANSFORM_TYPES, slice_params


def test_patch_sides():
    assert [patch_side(f) for f in (0.02, 0.05, 0.10, 0.15)] == [9, 14, 20, 25]


@pytest.mark.parametrize("side", [9, 14, 20, 25])
def test_locations_inside_central_region(side):
    loc = sample_locations(2000, side, 64, 0.6, torch.Generator().manual_seed(0))
    assert loc.min() >= 13 and (loc + side).max() <= 64 - 13
    assert loc[:, 0].unique().numel() > 1  # actually random


def test_apply_patch_exact_and_differentiable():
    x = torch.rand(4, 3, 64, 64)
    patch = torch.rand(3, 9, 9, requires_grad=True)
    loc = torch.tensor([[13, 13], [20, 30], [42, 42], [13, 42]])
    xp = apply_patch(x, patch, loc)
    for i, (r, c) in enumerate(loc.tolist()):
        assert torch.equal(xp[i, :, r:r + 9, c:c + 9], patch.detach())       # inside = patch
        diff = (xp[i] != x[i]).any(0)
        assert diff.sum() <= 81 and not diff[:r].any() and not diff[r + 9:].any()  # outside untouched
    xp.sum().backward()
    assert torch.allclose(patch.grad, torch.full_like(patch, 4.0))           # each pixel used once per image


def test_eot_identity_is_noop():
    eot = EOT()
    x = torch.rand(5, 3, 64, 64)
    assert torch.allclose(eot(x, eot.identity(5)), x, atol=1e-5)


def test_eot_random_range_and_variety():
    eot = EOT()
    x = torch.rand(8, 3, 64, 64)
    y = eot(x, eot.sample(8, generator=torch.Generator().manual_seed(0)))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert not torch.allclose(y, x)


def test_eot_fixed_draws_reproducible():
    eot = EOT()
    x = torch.rand(6, 3, 64, 64)
    a = eot(x, eot.sample(6, generator=torch.Generator().manual_seed(3)))
    b = eot(x, eot.sample(6, generator=torch.Generator().manual_seed(3)))
    assert torch.equal(a, b)  # same generator seed -> identical transforms AND noise


@pytest.mark.parametrize("only", TRANSFORM_TYPES)
def test_eot_only_one_type_changes(only):
    eot = EOT()
    p, ident = eot.sample(4, generator=torch.Generator().manual_seed(1), only=only), eot.identity(4)
    changed = {k for k in ident if k not in ("noise_seed", "res") and not torch.equal(p[k], ident[k])}
    expected = {"rotation": "angle", "scale": "scale", "perspective": "corners", "brightness": "brightness",
                "contrast": "contrast", "blur": "sigma", "noise": "noise"}[only]
    assert changed == {expected}


def test_gradient_reaches_patch_through_every_transform():
    """PDF pitfall: a non-differentiable transform silently stops gradients."""
    eot = EOT()
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4 * 62 * 62, 43)).eval()
    x = torch.rand(4, 3, 64, 64)
    loc = sample_locations(4, 20, generator=torch.Generator().manual_seed(0))
    for only in TRANSFORM_TYPES:
        patch = torch.rand(3, 20, 20, requires_grad=True)
        p = eot.sample(4, generator=torch.Generator().manual_seed(2), only=only)
        model(eot(apply_patch(x, patch, loc), p))[:, 5].sum().backward()
        assert patch.grad is not None and patch.grad.abs().sum() > 0, only


def test_slice_params():
    eot = EOT()
    p = eot.sample(10, generator=torch.Generator().manual_seed(0))
    s = slice_params(p, slice(2, 5))
    assert s["angle"].shape == (3,) and torch.equal(s["angle"], p["angle"][2:5])


def test_fixed_locations_centred_with_jitter():
    from src.attacks import fixed_locations
    loc = fixed_locations(5000, 20, 64, 3, torch.Generator().manual_seed(0))
    assert loc.min() == 22 - 3 and loc.max() == 22 + 3          # centre (64-20)//2 = 22, +-3 px
    assert loc.min() >= 13 and (loc + 20).max() <= 64 - 13       # still inside the central 60%


@pytest.mark.parametrize("loss_type", ["logprob", "margin"])
def test_train_patch_phase2b_options(loss_type):
    from src.attacks import fixed_locations
    from src.patch import train_patch
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 43)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = (torch.rand(32, 3, 64, 64) * 255).to(torch.uint8)
    patch, hist = train_patch(model, x, 20, 5, None, 5, 8, 0.01, 0.6, "cpu", log_every=1,
                              loss_type=loss_type, kappa=2.0, schedule="cosine",
                              loc_fn=lambda n: fixed_locations(n, 20, 64, 3))
    assert patch.shape == (3, 20, 20) and patch.min() >= 0 and patch.max() <= 1
    if loss_type == "margin":
        assert all(h["loss"] >= -2.0 - 1e-6 for h in hist)       # the margin is clipped at -kappa
