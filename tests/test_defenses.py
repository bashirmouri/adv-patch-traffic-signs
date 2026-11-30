import pytest
import torch
import torch.nn as nn

from src.attacks import pgd
from src.defenses import BPDA, JPEG, Defended, Median, build_preprocess

EPS = 8 / 255
CFG = {"defense": {"jpeg_quality": 50, "median_kernel": 3}}


def _tiny_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 10)).eval()


def _batch():
    torch.manual_seed(1)
    return torch.rand(8, 3, 16, 16), torch.randint(0, 10, (8,))


def test_jpeg_keeps_flat_images_and_range():
    flat = torch.full((2, 3, 16, 16), 0.4)
    assert torch.allclose(JPEG(50)(flat), flat, atol=1.5 / 255)        # nothing to compress away
    x = torch.rand(2, 3, 16, 16)
    y = JPEG(50)(x)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert (y - x).abs().mean() > 0.05                                   # noise is destroyed


def test_jpeg_has_no_gradient():
    # The obfuscated-gradient situation in one line: a naive attacker gets NO gradient.
    x = torch.rand(2, 3, 16, 16, requires_grad=True)
    assert not JPEG(50)(x).requires_grad
    m, (xb, yb) = _tiny_model(), _batch()
    with pytest.raises(RuntimeError):
        pgd(Defended(JPEG(50), m).eval(), xb, yb, EPS, EPS / 4, 2)


def test_median_matches_brute_force_and_removes_impulses():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 6, 6)
    y = Median(3)(x)
    xp = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="reflect")[0, 0]
    for i in range(6):
        for j in range(6):
            assert y[0, 0, i, j] == xp[i:i + 3, j:j + 3].flatten().median()
    impulse = torch.zeros(1, 3, 8, 8)
    impulse[..., 4, 4] = 1.0
    assert Median(3)(impulse).abs().max() == 0                           # salt noise removed


def test_median_exact_gradient_is_sparse_but_nonzero():
    x = torch.rand(1, 3, 8, 8, requires_grad=True)
    Median(3)(x).sum().backward()
    # each output pixel passes gradient 1 to exactly one input pixel
    assert x.grad.sum().item() == pytest.approx(3 * 8 * 8)
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("g", [JPEG(50), Median(3)])
def test_bpda_forward_is_real_backward_is_identity(g):
    x = torch.rand(2, 3, 16, 16, requires_grad=True)
    out = BPDA(g)(x)
    assert torch.allclose(out, g(x.detach()), atol=1e-6)                 # forward: the real defense
    w = torch.randn_like(out)
    (out * w).sum().backward()
    assert torch.allclose(x.grad, w)                                     # backward: identity


def test_pgd_through_bpda_jpeg_stays_in_ball():
    m, (x, y) = _tiny_model(), _batch()
    x_adv = pgd(Defended(BPDA(JPEG(50)), m).eval(), x, y, EPS, EPS / 4, 5)
    assert (x_adv - x).abs().max() <= EPS + 1e-6 and x_adv.min() >= 0 and x_adv.max() <= 1
    assert (x_adv != x).any()


def test_defended_eval_propagates_and_build_preprocess():
    m = _tiny_model().train()
    d = Defended(build_preprocess("median", CFG), m).eval()
    assert not m.training
    assert isinstance(build_preprocess("jpeg", CFG, "bpda"), BPDA)
    assert isinstance(build_preprocess("median", CFG, "exact"), Median)
    with pytest.raises(ValueError):
        build_preprocess("blur", CFG)


def test_pgd_amp_flag_is_noop_on_cpu():
    m, (x, y) = _tiny_model(), _batch()
    torch.manual_seed(3)
    a = pgd(m, x, y, EPS, EPS / 4, 3)
    torch.manual_seed(3)
    b = pgd(m, x, y, EPS, EPS / 4, 3, amp=True)
    assert torch.equal(a, b)
