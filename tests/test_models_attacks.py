import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attacks import fgsm, pgd, project_linf
from src.models import MODEL_NAMES, Normalize, build_model

CFG = {"data": {"num_classes": 43, "mean": [0.3, 0.3, 0.3], "std": [0.2, 0.2, 0.2]}}
EPS = 8 / 255


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_forward_shape(name):
    m = build_model(name, CFG).eval()
    assert m(torch.rand(2, 3, 64, 64)).shape == (2, 43)


def test_normalize_is_first_and_not_trainable():
    m = build_model("resnet18", CFG)
    assert isinstance(m.normalize, Normalize)
    names = [n for n, _ in m.named_parameters()]
    assert not any(n.startswith("normalize") for n in names)          # buffers, not parameters
    assert "normalize.mean" in m.state_dict()                           # but saved with the model
    x = torch.full((1, 3, 2, 2), 0.5)
    assert torch.allclose(m.normalize(x), torch.full_like(x, 1.0))      # (0.5-0.3)/0.2


def _tiny_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 10)).eval()


def _batch():
    torch.manual_seed(1)
    return torch.rand(16, 3, 8, 8), torch.randint(0, 10, (16,))


def test_attacks_refuse_train_mode():
    m, (x, y) = _tiny_model().train(), _batch()
    with pytest.raises(RuntimeError):
        fgsm(m, x, y, EPS)


def test_fgsm_budget_and_range():
    m, (x, y) = _tiny_model(), _batch()
    xa = fgsm(m, x, y, EPS)
    assert (xa - x).abs().max() <= EPS + 1e-6
    assert xa.min() >= 0 and xa.max() <= 1


def test_project_linf():
    x = torch.tensor([0.0, 0.5, 1.0])
    out = project_linf(torch.tensor([-1.0, 0.9, 1.0]), x, 0.1)
    assert torch.allclose(out, torch.tensor([0.0, 0.6, 1.0]))


@pytest.mark.parametrize("targeted", [False, True])
def test_pgd_budget_range_and_effect(targeted):
    m, (x, y) = _tiny_model(), _batch()
    xa = pgd(m, x, y, EPS, EPS / 4, steps=20, targeted=targeted)
    assert (xa - x).abs().max() <= EPS + 1e-6
    assert xa.min() >= 0 and xa.max() <= 1
    clean, adv = F.cross_entropy(m(x), y), F.cross_entropy(m(xa), y)
    if targeted:
        assert adv < clean   # pulled towards y
    else:
        assert adv > clean   # pushed away from y


def test_more_pgd_steps_never_helps_defender():
    """Sanity check from the plan: more steps -> loss at least as high (on a linear model,
    where PGD from the same start is monotone in steps)."""
    m, (x, y) = _tiny_model(), _batch()
    losses = []
    for steps in (1, 5, 20):
        torch.manual_seed(42)
        losses.append(F.cross_entropy(m(pgd(m, x, y, EPS, EPS / 4, steps)), y).item())
    assert losses[0] <= losses[1] + 1e-6 <= losses[2] + 2e-6


def test_inputs_not_modified():
    m, (x, y) = _tiny_model(), _batch()
    x0 = x.clone()
    pgd(m, x, y, EPS, EPS / 4, 3)
    fgsm(m, x, y, EPS)
    assert torch.equal(x, x0)
