import json

import pytest
import torch

from src import utils
from src.data import class_subset, fixed_subset, to_float


def test_set_seed_reproducible():
    utils.set_seed(123)
    a = torch.rand(5)
    utils.set_seed(123)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_load_config_merge_and_override():
    cfg = utils.load_config(["configs/base.yaml"], ["data.image_size=32", "seeds=[7]", "new.key=0.5"])
    assert cfg["data"]["image_size"] == 32          # overridden
    assert cfg["data"]["stop_class"] == 14          # untouched key survives the merge
    assert cfg["seeds"] == [7]                      # YAML-parsed list
    assert cfg["new"]["key"] == pytest.approx(0.5)  # YAML-parsed float, new section created


def test_override_requires_equals():
    with pytest.raises(ValueError):
        utils.load_config(["configs/base.yaml"], ["no_equals_sign"])


def test_resolve_path_uses_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ADVPATCH_OUT", str(tmp_path))
    assert utils.resolve_path("results") == tmp_path / "results"
    monkeypatch.delenv("ADVPATCH_OUT")
    assert utils.resolve_path("results") == utils.REPO_ROOT / "results"


def test_results_logger_appends_jsonl(tmp_path):
    path = tmp_path / "r.jsonl"
    log = utils.ResultsLogger(path, cfg={"a": 1})
    log.log(exp="x", value=torch.tensor(0.5), n=10)
    log.log(exp="y", value=1.0, n=10)
    rows = utils.read_jsonl(path)
    assert [r["exp"] for r in rows] == ["x", "y"]
    assert rows[0]["value"] == 0.5 and rows[0]["config"] == {"a": 1}
    assert "git_sha" in rows[0] and "timestamp" in rows[0]
    json.loads(path.read_text().splitlines()[0])  # each line is valid JSON


def test_metrics():
    preds = torch.tensor([5, 5, 14, 3])
    assert utils.accuracy(preds, torch.tensor([5, 0, 14, 3])) == 75.0
    assert utils.targeted_success_rate(preds, 5) == 50.0
    assert utils.untargeted_misclassification_rate(preds, 14) == 75.0
    m, s = utils.mean_std([1.0, 2.0, 3.0])
    assert m == 2.0 and s == pytest.approx(1.0)
    assert utils.mean_std([4.0]) == (4.0, 0.0)


def test_data_helpers():
    images = torch.randint(0, 256, (20, 3, 8, 8), dtype=torch.uint8)
    labels = torch.tensor([14, 5] * 10)
    xs, ys = class_subset(images, labels, 14)
    assert len(ys) == 10 and bool((ys == 14).all())
    a, _ = fixed_subset(images, labels, 5, seed=1)
    b, _ = fixed_subset(images, labels, 5, seed=1)
    assert torch.equal(a, b)                         # same seed -> same subset
    f = to_float(images)
    assert f.dtype == torch.float32 and 0.0 <= f.min() and f.max() <= 1.0
