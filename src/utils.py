"""Shared helpers: seeding, devices, configs, result logging and metrics.

Every experiment script uses the same three steps:

    cfg = load_config(["configs/base.yaml", "configs/patch.yaml"], overrides)
    set_seed(seed)
    logger = ResultsLogger(results_path(cfg, "patch.jsonl"), cfg)

so that every number in results/*.jsonl can be traced back to the exact
config, seed and git commit that produced it.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every random number generator we use (Python, NumPy, PyTorch CPU+GPU).

    deterministic=True also forces deterministic cuDNN kernels. That makes runs
    bit-for-bit repeatable on the same GPU but slower, so we only use it for
    evaluation, not for training.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_sha() -> str:
    """Short hash of the current commit (+ '-dirty' if there are uncommitted changes)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


# ----------------------------------------------------------------------------
# Configs
# ----------------------------------------------------------------------------
def _deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(files: Iterable[str | Path], overrides: Iterable[str] = ()) -> dict:
    """Load YAML files in order (later files win), then apply 'a.b=value' overrides.

    Override values are parsed as YAML, so '--set attack.eps=0.03' gives a float
    and '--set seeds=[0]' gives a list.
    """
    cfg: dict = {}
    for f in files:
        path = Path(f)
        if not path.is_absolute():
            path = REPO_ROOT / path
        with open(path, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Absolute paths are returned unchanged. Relative paths go under
    $ADVPATCH_OUT if it is set (Colab -> Google Drive), else under the repo root."""
    p = Path(p)
    if p.is_absolute():
        return p
    base = os.environ.get("ADVPATCH_OUT")
    return (Path(base) if base else REPO_ROOT) / p


def out_path(cfg: dict, kind: str, *parts: str) -> Path:
    """Path inside one of cfg['paths'] ('checkpoints' | 'results' | 'figures'); parent dirs are created."""
    path = resolve_path(cfg["paths"][kind]).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def base_argparser(description: str) -> argparse.ArgumentParser:
    """CLI shared by every script:
    --config a.yaml b.yaml   extra config files merged on top of configs/base.yaml
    --set key=value ...      single-value overrides
    --smoke                  tiny run (1-2 batches) to check the code path end to end
    """
    # Print UTF-8 (eps, +-) even on a Windows console; Linux/Colab are UTF-8 already.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", nargs="*", default=[], help="extra YAML configs on top of base.yaml")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--smoke", action="store_true", help="run on 1-2 batches only")
    return ap


def config_from_args(args: argparse.Namespace) -> dict:
    return load_config(["configs/base.yaml", *args.config], args.overrides)


# ----------------------------------------------------------------------------
# Result logging
# ----------------------------------------------------------------------------
class ResultsLogger:
    """Appends one JSON object per line to a .jsonl file.

    Each record gets the git commit, a timestamp and (optionally) the full
    config, so a figure made weeks later can be traced to the run behind it.
    Append-only on purpose: re-running an experiment adds rows rather than
    overwriting old ones; the plotting code picks the latest run per setting.
    """

    def __init__(self, path: str | Path, cfg: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.sha = git_sha()

    def log(self, **record: Any) -> dict:
        rec = {
            **record,
            "git_sha": self.sha,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        if self.cfg is not None:
            rec["config"] = self.cfg
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=_json_default) + "\n")
        return rec


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ----------------------------------------------------------------------------
# Metrics (all return percentages in [0, 100])
# ----------------------------------------------------------------------------
def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """% of predictions equal to the true label."""
    return 100.0 * (preds == labels).float().mean().item()


def targeted_success_rate(preds: torch.Tensor, target_class: int) -> float:
    """TSR: % of (Stop) images classified as the attacker's target class (Speed 80)."""
    return 100.0 * (preds == target_class).float().mean().item()


def untargeted_misclassification_rate(preds: torch.Tensor, true_class: int) -> float:
    """UMR: % of (Stop) images classified as anything other than Stop."""
    return 100.0 * (preds != true_class).float().mean().item()


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    """Mean and sample std (ddof=1, the honest choice for 3 seeds); std=0 for one value."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("mean_std of an empty list")
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
