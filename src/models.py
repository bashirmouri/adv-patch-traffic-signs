"""Model zoo. Every model takes images in [0, 1] pixel space.

    model = build_model("resnet18", cfg)      # Normalize -> backbone
    logits = model(x)                         # x: float [N,3,64,64] in [0,1]

The per-channel mean/std normalisation is the model's FIRST LAYER (not a data
transform). Attacks, patches, EOT and defenses can then all work on real
pixels, clamp to [0,1], and use epsilons that mean "intensity levels".

Architectures (all trained from scratch on 64x64 GTSRB):
  resnet18     ResNet-18 with a small-image stem: 3x3 stride-1 first conv and
               no initial max-pool (the ImageNet stem would shrink 64x64 to
               16x16 before the first residual block, throwing away detail).
  mobilenetv2  MobileNetV2 with a stride-1 first conv (final map 4x4 not 2x2).
  vgg11        VGG-11 with batch norm; global-average-pooled 512-d head
               instead of the 7x7x512 -> 4096 -> 4096 ImageNet head
               (~120M parameters, pointless for 64x64 inputs).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tvm

MODEL_NAMES = ("resnet18", "mobilenetv2", "vgg11")


class Normalize(nn.Module):
    """x -> (x - mean) / std per channel. Buffers, not parameters: never trained,
    but saved in the state dict and moved to the GPU with the model."""

    def __init__(self, mean: list[float], std: list[float]):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class Classifier(nn.Module):
    """Normalize followed by a backbone. `name` is stored for logging."""

    def __init__(self, name: str, backbone: nn.Module, mean: list[float], std: list[float]):
        super().__init__()
        self.name = name
        self.normalize = Normalize(mean, std)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.normalize(x))


def _resnet18_64(num_classes: int) -> nn.Module:
    m = tvm.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def _mobilenetv2_64(num_classes: int) -> nn.Module:
    m = tvm.mobilenet_v2(weights=None, num_classes=num_classes)
    m.features[0][0].stride = (1, 1)
    return m


def _vgg11_64(num_classes: int) -> nn.Module:
    m = tvm.vgg11_bn(weights=None)
    m.avgpool = nn.AdaptiveAvgPool2d(1)
    m.classifier = nn.Sequential(
        nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, num_classes)
    )
    return m


_BUILDERS = {"resnet18": _resnet18_64, "mobilenetv2": _mobilenetv2_64, "vgg11": _vgg11_64}


def build_model(name: str, cfg: dict) -> Classifier:
    if name not in _BUILDERS:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    d = cfg["data"]
    return Classifier(name, _BUILDERS[name](d["num_classes"]), d["mean"], d["std"])


def load_model(name: str, cfg: dict, ckpt_path: str | Path, device: torch.device | str = "cpu") -> Classifier:
    """Build the architecture, load weights from a training checkpoint, set eval mode.

    eval() matters: attacks must see the model exactly as it is deployed
    (BatchNorm running statistics, no dropout)."""
    model = build_model(name, cfg)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    return model.to(device).eval()
