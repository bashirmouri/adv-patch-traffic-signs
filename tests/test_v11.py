"""v1.1: resolution transform in EOT, detector-crop camera, latching controller, occlusion augmentation."""
import torch

from src.data import NoiseErasing
from src.eot import EOT, resample
from src.planner import STOP, crop_frames, simulate
from src.train import checkpoint_name
from src.utils import load_config
from tests.test_planner import Const, Sequence

CFG = load_config(["configs/base.yaml", "configs/patch.yaml", "configs/planner.yaml"])


def test_resolution_off_changes_nothing_and_on_keeps_other_draws_paired():
    a = EOT().sample(8, generator=torch.Generator().manual_seed(3))
    b = EOT(resolution_px=(32, 64)).sample(8, generator=torch.Generator().manual_seed(3))
    assert a["res"] is None
    for key in ("angle", "scale", "corners", "brightness", "contrast", "sigma", "noise", "noise_seed"):
        assert torch.equal(a[key], b[key]), key
    assert ((b["res"] >= 32) & (b["res"] <= 64)).all()
    assert EOT.from_cfg({**CFG["eot"]}).resolution_px is None


def test_resample_identity_at_full_size_and_lossy_below():
    x = torch.rand(3, 3, 64, 64)
    assert torch.equal(resample(x, torch.tensor([64, 64, 64])), x)
    y = resample(x, torch.tensor([64, 32, 16]))
    assert torch.equal(y[0], x[0]) and not torch.allclose(y[1], x[1])
    c = torch.full((1, 3, 64, 64), 0.3)
    assert torch.allclose(resample(c, torch.tensor([20])), c, atol=1e-6)   # a constant image survives


def test_gradient_reaches_patch_through_resample():
    from src.attacks import apply_patch
    patch = torch.rand(3, 20, 20, requires_grad=True)
    x = apply_patch(torch.rand(4, 3, 64, 64), patch, torch.tensor([[10, 10]] * 4))
    eot = EOT(resolution_px=(32, 40))
    out = eot(x, eot.sample(4))
    out.sum().backward()
    assert patch.grad.abs().sum() > 0


def test_crop_frames():
    f = torch.rand(2, 3, 64, 64)
    nz = torch.zeros_like(f)
    out = crop_frames(f, torch.tensor([64, 32]), nz)
    assert torch.allclose(out[0], f[0]) and out.shape == f.shape
    c = torch.full((2, 3, 64, 64), 0.4)
    assert torch.allclose(crop_frames(c, torch.tensor([40, 33]), nz), c, atol=1e-6)


def _run(model, latch, dist="shrink", R=3):
    cfg = {**CFG, "planner": {**CFG["planner"], "camera": {**CFG["planner"]["camera"], "model": dist}}}
    return simulate(model, torch.rand(R, 3, 64, 64), torch.full((R,), 60.0), torch.zeros(R), torch.ones(R), cfg, 1, 0,
                    "cpu", latch=latch)


def test_latch_remembers_a_single_early_stop_reading():
    seq = [STOP] + [5] * 500                                   # one early Stop, then Speed 80 forever
    no_mem, mem = _run(Sequence(seq), False, R=1), _run(Sequence(seq), True, R=1)
    assert no_mem["crossed"].all()                             # forgets, accelerates to 80, runs the line
    assert mem["stopped_before_line"].all() and not mem["crossed"].any()
    assert mem["first_stop_v_kmh"][0].item() > 49              # read at full speed (first frame)


def test_latch_is_identical_without_any_stop_reading_and_crop_model_runs():
    for dist in ("shrink", "crop"):
        a, b = _run(Const(5), False, dist), _run(Const(5), True, dist)
        assert torch.equal(a["crossed"], b["crossed"]) and torch.allclose(a["v_line_kmh"], b["v_line_kmh"])
        assert _run(Const(STOP), False, dist)["stopped_before_line"].all()


def test_noise_erasing_and_checkpoint_names():
    torch.manual_seed(0)
    x = torch.full((64, 3, 64, 64), 0.5)
    y = NoiseErasing(p=1.0, area=(0.02, 0.15))(x)
    frac = (y != 0.5).float().mean((1, 2, 3))
    assert (frac > 0.01).all() and (frac < 0.2).all()
    assert torch.equal(NoiseErasing(p=0.0)(x), x)
    assert checkpoint_name("resnet18", 0, False) == "resnet18_s0.pt"
    assert checkpoint_name("resnet18", 1, False, True, "_erase") == "resnet18_s1_erase_smoke.pt"
