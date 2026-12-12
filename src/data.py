"""GTSRB data pipeline.

Design rules (they matter for adversarial ML):

1. Images leave this module as float tensors in [0, 1] pixel space. There is
   NO mean/std normalisation here - that is the first layer of every model
   (src/models.py). Attacks, patches and defenses therefore all operate on
   real pixel values, and the clamp to [0, 1] means "a valid image".
2. We use torchvision's official GTSRB train/test split. GTSRB train images
   come in "tracks" of ~30 frames of the same physical sign; the official
   test set contains different physical signs, so there is no leakage of the
   same sign between train and test.
3. Each split is resized to 64x64 once and cached as a uint8 tensor
   (train ~330 MB, test ~155 MB). Training then never touches the ~40k
   small .ppm files again, which keeps Colab fast.

Run `python -m src.data` to download, cache, print dataset statistics,
verify the Stop / Speed-80 class indices and save sanity figures.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.utils import base_argparser, config_from_args, out_path, resolve_path, set_seed

# Official GTSRB sign names, indexed by ClassId (signnames.csv of the benchmark).
CLASS_NAMES: list[str] = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
    "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons",
]
SHORT_NAMES = {14: "Stop", 5: "Speed 80"}


def short_name(c: int, max_len: int = 16) -> str:
    """Compact label for figures: 'Speed limit (50km/h)' -> 'Speed 50', long names truncated."""
    if c in SHORT_NAMES:
        return SHORT_NAMES[c]
    if not 0 <= c < len(CLASS_NAMES):
        return str(c)
    name = CLASS_NAMES[c]
    m = re.fullmatch(r"Speed limit \((\d+)km/h\)", name)
    if m:
        return f"Speed {m.group(1)}"
    return name if len(name) <= max_len else name[:max_len - 1] + "…"


# ----------------------------------------------------------------------------
# Loading and caching
# ----------------------------------------------------------------------------
def _build_cache(split: str, raw_root: Path, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode every .ppm of a split, resize to size x size, stack as uint8 NCHW."""
    from torchvision.datasets import GTSRB  # imported lazily: only needed once

    ds = GTSRB(root=str(raw_root), split=split, download=True)
    n = len(ds._samples)
    images = torch.empty((n, 3, size, size), dtype=torch.uint8)
    labels = torch.empty(n, dtype=torch.long)
    for i, (path, label) in enumerate(ds._samples):
        with Image.open(path) as im:
            # Bilinear resize of the whole image (sign + ~10% border), as is
            # standard for GTSRB classifiers. Images are near-square, so the
            # small aspect-ratio change is harmless.
            im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        images[i] = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)
        labels[i] = label
        if (i + 1) % 5000 == 0:
            print(f"  [{split}] resized {i + 1}/{n}")
    return images, labels


def load_split(cfg: dict, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images uint8 [N,3,H,W], labels int64 [N]) for 'train' or 'test'."""
    assert split in ("train", "test"), split
    size = cfg["data"]["image_size"]
    cache = resolve_path(cfg["data"]["cache_dir"]) / f"gtsrb_{split}_{size}.pt"
    if cache.exists():
        blob = torch.load(cache)
        return blob["images"], blob["labels"]
    print(f"Building cache {cache} (one-off, a few minutes)...")
    # $ADVPATCH_RAW (set by the Colab notebook) keeps the ~40k raw files on the
    # fast local disk instead of Google Drive.
    raw_root = Path(os.environ["ADVPATCH_RAW"]) if os.environ.get("ADVPATCH_RAW") \
        else resolve_path(cfg["data"]["raw_root"])
    images, labels = _build_cache(split, raw_root, size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "labels": labels}, cache)
    return images, labels


def to_float(images_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float32 [0,1]. Called on the GPU, per batch, to save memory."""
    return images_u8.float().div_(255.0)


def make_loader(images: torch.Tensor, labels: torch.Tensor, batch_size: int,
                shuffle: bool, seed: int = 0) -> DataLoader:
    """In-memory loader over uint8 tensors. Batches stay uint8 until to_float().

    num_workers=0 because the data is already decoded in RAM; worker processes
    would only add start-up cost (and trouble on Windows).
    """
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size,
                      shuffle=shuffle, generator=g, num_workers=0, drop_last=False)


def class_subset(images: torch.Tensor, labels: torch.Tensor, cls: int) -> tuple[torch.Tensor, torch.Tensor]:
    """All images of one class, e.g. stop_train = class_subset(train, Stop)."""
    idx = (labels == cls).nonzero(as_tuple=True)[0]
    return images[idx], labels[idx]


def fixed_subset(images: torch.Tensor, labels: torch.Tensor, n: int, seed: int = 1234):
    """A fixed random subset of n images (same for every run that uses the same seed).
    Used for e.g. the 2,000-image epsilon sweep so every attack sees the same images."""
    n = min(n, len(labels))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(labels), generator=g)[:n].sort().values
    return images[idx], labels[idx]


# ----------------------------------------------------------------------------
# Training-time augmentation (applied on the GPU, per batch)
# ----------------------------------------------------------------------------
def train_augmentation() -> torch.nn.Module:
    """Random crop (4-px padding), rotation +-10 deg, colour jitter 0.2.

    No horizontal flip: mirroring changes the meaning of some signs
    (e.g. 'Turn left ahead' <-> 'Turn right ahead', 'Keep left' <-> 'Keep right').
    """
    import kornia.augmentation as K

    return K.AugmentationSequential(
        K.RandomCrop((64, 64), padding=4, padding_mode="reflect"),
        K.RandomRotation(degrees=10.0, p=1.0),
        K.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=1.0),
    )


class NoiseErasing(torch.nn.Module):
    """v1.1 (optional H11): occlusion augmentation. With probability p, one random rectangle covering
    area[0]-area[1] of the image (aspect ratio in `ratio`) is filled with uniform noise. Noise, not a
    constant, so the grey test patch is NOT in the training distribution. Uses the global RNG (seeded
    per epoch by train())."""

    def __init__(self, p: float = 0.5, area: tuple = (0.02, 0.15), ratio: tuple = (0.5, 2.0)):
        super().__init__()
        self.p, self.area, self.ratio = p, tuple(area), tuple(ratio)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _, H, W = x.shape
        out = x.clone()
        apply = torch.rand(n) < self.p
        a = self.area[0] + (self.area[1] - self.area[0]) * torch.rand(n)
        logr = torch.log(torch.tensor(self.ratio[0])) + (torch.log(torch.tensor(self.ratio[1] / self.ratio[0]))
                                                       * torch.rand(n))
        r = torch.exp(logr)
        h = (torch.sqrt(a * H * W * r)).round().long().clamp(1, H)
        w = (torch.sqrt(a * H * W / r)).round().long().clamp(1, W)
        top = (torch.rand(n) * (H - h + 1).float()).long()
        left = (torch.rand(n) * (W - w + 1).float()).long()
        for i in apply.nonzero().flatten().tolist():
            t, l_, hh, ww = int(top[i]), int(left[i]), int(h[i]), int(w[i])
            out[i, :, t:t + hh, l_:l_ + ww] = torch.rand(x.shape[1], hh, ww, device=x.device)
        return out


# ----------------------------------------------------------------------------
# Sanity script
# ----------------------------------------------------------------------------
def _save_grid(images: torch.Tensor, titles: list[str], path: Path, ncol: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(images)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.4, nrow * 1.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, img, title in zip(np.atleast_1d(axes).ravel(), images, titles):
        ax.imshow(to_float(img).permute(1, 2, 0).numpy())
        ax.set_title(title, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = base_argparser("Download/cache GTSRB and run data sanity checks").parse_args()
    cfg = config_from_args(args)
    set_seed(0)
    d = cfg["data"]

    # 1. Verify the class indices against the official names - don't assume.
    stop_idx = CLASS_NAMES.index("Stop")
    target_idx = CLASS_NAMES.index("Speed limit (80km/h)")
    assert d["stop_class"] == stop_idx, f"config stop_class={d['stop_class']} but Stop is {stop_idx}"
    assert d["target_class"] == target_idx, f"config target_class={d['target_class']} but Speed 80 is {target_idx}"

    xtr, ytr = load_split(cfg, "train")
    xte, yte = load_split(cfg, "test")
    assert xtr.dtype == torch.uint8 and xtr.shape[1:] == (3, d["image_size"], d["image_size"])
    assert int(ytr.max()) + 1 == d["num_classes"] == int(yte.max()) + 1

    print(f"train: {tuple(xtr.shape)}  test: {tuple(xte.shape)}  classes: {d['num_classes']}")
    print(f"Stop class index         = {stop_idx}  (train {int((ytr == stop_idx).sum())}, "
          f"test {int((yte == stop_idx).sum())} images)")
    print(f"Speed limit 80 class idx = {target_idx}  (train {int((ytr == target_idx).sum())}, "
          f"test {int((yte == target_idx).sum())} images)")
    counts = torch.bincount(ytr, minlength=d["num_classes"])
    print(f"train images per class: min {int(counts.min())}, max {int(counts.max())}")

    # 2. A random batch with labels, after the training augmentation.
    xb, yb = next(iter(make_loader(xtr, ytr, batch_size=32, shuffle=True)))
    aug = train_augmentation()
    xb_aug = (aug(to_float(xb)).clamp(0, 1) * 255).to(torch.uint8)
    _save_grid(xb, [short_name(int(c))[:18] for c in yb], out_path(cfg, "figures", "sanity_batch.png"))
    _save_grid(xb_aug, [short_name(int(c))[:18] for c in yb], out_path(cfg, "figures", "sanity_batch_augmented.png"))

    # 3. Eight Stop and eight Speed-80 test images, to confirm the indices by eye.
    xs, _ = fixed_subset(*class_subset(xte, yte, stop_idx), n=8)
    xt, _ = fixed_subset(*class_subset(xte, yte, target_idx), n=8)
    _save_grid(torch.cat([xs, xt]), [f"{stop_idx}: Stop"] * 8 + [f"{target_idx}: Speed 80"] * 8,
               out_path(cfg, "figures", "class_check.png"))
    print(f"Saved sanity figures to {out_path(cfg, 'figures', '')}")


if __name__ == "__main__":
    main()
