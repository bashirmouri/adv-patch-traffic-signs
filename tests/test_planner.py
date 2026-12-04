"""The simulator's physics and controller, tested with fake classifiers whose output we control."""
import pytest
import torch
import torch.nn as nn

from src.planner import BRAKE, KEEP, STOP, TRACK, command_from_label, majority, simulate
from src.utils import load_config

CFG = load_config(["configs/base.yaml", "configs/patch.yaml", "configs/planner.yaml"])


class Const(nn.Module):
    """Always predicts `label`."""

    def __init__(self, label):
        super().__init__()
        self.label = label

    def forward(self, x):
        out = torch.zeros(len(x), 43)
        out[:, self.label] = 1.0
        return out


class Sequence(nn.Module):
    """Predicts labels[i] on its i-th call (one call per simulated frame, single run)."""

    def __init__(self, labels):
        super().__init__()
        self.labels, self.i = labels, 0

    def forward(self, x):
        out = torch.zeros(len(x), 43)
        out[:, self.labels[min(self.i, len(self.labels) - 1)]] = 1.0
        self.i += 1
        return out


def _run(model, k=1, R=4):
    signs = torch.rand(R, 3, 64, 64)
    d0 = torch.full((R,), 60.0)
    z = torch.zeros(R)
    return simulate(model, signs, d0, z, torch.ones(R), CFG, k, 0, "cpu", record=True)


def test_majority_and_tie_break():
    h = torch.tensor([[-1, -1, 14], [5, 14, 14], [14, 5, 5], [14, 5, -1], [-1, -1, -1]])
    # row 3: one 14 (older) and one 5 (newer) tie -> newest wins; row 4: empty -> -1
    assert majority(h).tolist() == [14, 14, 5, 5, -1]


def test_command_mapping():
    kind, target = command_from_label(torch.tensor([STOP, 5, 1, 13, 6]))
    assert kind.tolist() == [BRAKE, TRACK, TRACK, KEEP, KEEP]       # 6 = "end of speed limit 80"
    assert target[1].item() == pytest.approx(80 / 3.6) and target[2].item() == pytest.approx(30 / 3.6)


def test_always_stop_stops_just_before_the_line():
    r = _run(Const(STOP))
    assert r["stopped_before_line"].all() and not r["crossed"].any()
    pos = r["stop_position_m"]
    assert (pos >= 0).all() and (pos <= 1.5).all()                   # aims for 0.5 m before the line
    assert (r["v_line_kmh"] == 0).all() and (r["overrun_m"] == 0).all()


def test_always_other_label_keeps_50_kmh_through_the_line():
    r = _run(Const(13))                                              # Yield -> keep current speed
    assert r["crossed"].all()
    assert torch.allclose(r["v_line_kmh"], torch.full((4,), 50.0), atol=1e-3)
    assert torch.allclose(r["overrun_m"], torch.full((4,), (50 / 3.6) ** 2 / 16), atol=1e-3)


def test_always_speed80_accelerates_through_the_line():
    r = _run(Const(5))
    assert r["crossed"].all() and (r["v_line_kmh"] > 55).all() and (r["v_line_kmh"] <= 80.0 + 1e-3).all()


def test_no_frames_before_detection_range():
    r = _run(Const(STOP))
    dec, d = r["trace"]["decision"][:, 0], r["trace"]["d"][:, 0]
    first = (dec >= 0).nonzero()[0].item()
    assert (dec[:first] == -1).all()
    # the first frame is classified once the sign is big enough: scale = 27/d >= 0.5  <=>  d <= 54 m.
    # d[first - 1] is the distance at the start of that frame's step (before moving).
    assert d[first - 1] <= 54.0 < d[first - 2]


def test_smoothing_ignores_a_single_bad_frame():
    # Stop, Stop, Stop, then ONE Speed-80 frame, then Stop again: k=3 keeps braking, k=1 reacts.
    labels = [STOP] * 3 + [5] + [STOP] * 200
    r1 = simulate(Sequence(labels), torch.rand(1, 3, 64, 64), torch.tensor([50.0]), torch.zeros(1),
                  torch.ones(1), CFG, 1, 0, "cpu", record=True)
    r3 = simulate(Sequence(labels), torch.rand(1, 3, 64, 64), torch.tensor([50.0]), torch.zeros(1),
                  torch.ones(1), CFG, 3, 0, "cpu", record=True)
    dec1, dec3 = r1["trace"]["decision"][:, 0], r3["trace"]["decision"][:, 0]
    assert (dec1 == 5).any() and not (dec3 == 5).any()
    assert r1["stopped_before_line"].all() and r3["stopped_before_line"].all()


def test_simulation_is_deterministic():
    # same inputs and frame seed -> identical outcome (needed for paired comparisons between configs)
    signs = torch.rand(3, 3, 64, 64)
    d0, z, o = torch.tensor([58.0, 60.0, 62.0]), torch.zeros(3), torch.ones(3)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 43)).eval()
    a = simulate(model, signs, d0, z, o, CFG, 3, 5, "cpu")
    b = simulate(model, signs, d0, z, o, CFG, 3, 5, "cpu")
    assert torch.equal(a["v_line_kmh"], b["v_line_kmh"]) and torch.equal(a["crossed"], b["crossed"])
