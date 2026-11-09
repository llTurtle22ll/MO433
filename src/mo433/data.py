"""Data pipeline.

Two transform pipelines, never mixed (spec Section 3.1):
  * training transform  -- strong VICReg augmentation, used by rows B *and* C
    (B gets two views, C gets one view of the same distribution);
  * evaluation transform -- deterministic resize / center-crop / normalize, used
    for every feature extraction on every encoder.

Images are cached once as uint8 arrays (N, H, W, 3) at the student resolution, so
every run reads exactly the same pixels.  The unlabeled subset is a fixed random
subset chosen with `dataset.subset_seed`; the ablation `train.data_frac` takes a
*prefix* of that subset, so the 50% set is nested in the 100% set.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------- #
# Raw arrays
# --------------------------------------------------------------------------- #

def _resize_all(x: np.ndarray, res: int) -> np.ndarray:
    if x.shape[1] == res and x.shape[2] == res:
        return x
    out = np.empty((len(x), res, res, 3), dtype=np.uint8)
    for i, im in enumerate(x):
        out[i] = np.asarray(Image.fromarray(im).resize((res, res), Image.BICUBIC))
    return out


def _stl10_unlabeled_memmap(root: Path) -> np.ndarray:
    """Memory-maps STL-10's 100k unlabeled images without loading 2.7 GB in RAM."""
    from torchvision.datasets import STL10
    STL10(str(root), split="test", download=True)  # downloads + extracts all splits
    path = root / "stl10_binary" / "unlabeled_X.bin"
    raw = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 3, 96, 96)
    return raw  # (N, C, W, H): column-major, transposed when indexed


def _raw_split(name: str, root: Path, split: str, n_fake: int = 0):
    """Returns (images uint8 NHWC, labels or None) for a split in {unlabeled, train, test}."""
    if name == "stl10":
        from torchvision.datasets import STL10
        if split == "unlabeled":
            raise RuntimeError("use _stl10_unlabeled_memmap")
        ds = STL10(str(root), split=split, download=True)
        return ds.data.transpose(0, 2, 3, 1).copy(), ds.labels.astype(np.int64)

    if name == "cifar10":
        from torchvision.datasets import CIFAR10
        tr = split in ("train", "unlabeled")
        ds = CIFAR10(str(root), train=tr, download=True)
        y = np.asarray(ds.targets, dtype=np.int64)
        return ds.data, (None if split == "unlabeled" else y)

    if name == "eurosat":
        # No official split: a fixed stratified 80/20 split (seed 0) defines train/test.
        from sklearn.model_selection import train_test_split
        from torchvision.datasets import EuroSAT
        ds = EuroSAT(str(root), download=True)
        y = np.asarray(ds.targets, dtype=np.int64)
        idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                          stratify=y, random_state=0)
        idx = idx_te if split == "test" else idx_tr
        x = np.stack([np.asarray(ds[i][0].convert("RGB")) for i in idx])
        return x, (None if split == "unlabeled" else y[idx])

    if name == "fake":
        # Tiny synthetic dataset for smoke tests: class = dominant colour + noise.
        rng = np.random.default_rng({"unlabeled": 0, "train": 1, "test": 2}[split])
        n = n_fake
        y = rng.integers(0, 10, size=n)
        palette = np.random.default_rng(42).random((10, 3)) * 255  # shared by all splits
        x = palette[y][:, None, None, :] + rng.normal(0, 40, size=(n, 32, 32, 3))
        x = np.clip(x, 0, 255).astype(np.uint8)
        return x, (None if split == "unlabeled" else y.astype(np.int64))

    raise ValueError(f"unknown dataset {name!r}")


def _cache_path(cfg: dict, split: str) -> Path:
    d = cfg["dataset"]
    root = Path(d["root"]) / "cache"
    extra = f"_n{d['n_unlabeled']}_seed{d['subset_seed']}" if split == "unlabeled" else ""
    if d["name"] == "fake":
        extra += f"_fake{d.get('n_fake', 0)}"
    return root / f"{d['name']}_{split}_r{d['resolution']}{extra}.npz"


def load_split(cfg: dict, split: str):
    """(images uint8 NHWC at student resolution, labels or None). Cached on disk."""
    path = _cache_path(cfg, split)
    if path.exists():
        z = np.load(path)
        return z["x"], (z["y"] if "y" in z.files else None)

    d = cfg["dataset"]
    root = Path(d["root"])
    res = int(d["resolution"])
    n_fake = int(d.get("n_fake", 0))
    if split == "unlabeled":
        if d["name"] == "stl10":
            pool = _stl10_unlabeled_memmap(root)
            n_pool = len(pool)
        else:  # simulated unlabeled split = training split, labels discarded
            pool, _ = _raw_split(d["name"], root, "unlabeled", n_fake)
            n_pool = len(pool)
        n = min(int(d["n_unlabeled"]), n_pool)
        idx = np.sort(np.random.default_rng(d["subset_seed"]).permutation(n_pool)[:n])
        x = np.asarray(pool[idx])
        if d["name"] == "stl10":
            x = x.transpose(0, 3, 2, 1)  # (N,C,W,H) -> (N,H,W,C)
        # keep a random (not sorted) order so that a prefix is a random subset
        order = np.random.default_rng(d["subset_seed"] + 1).permutation(n)
        x, y = x[order], None
    else:
        x, y = _raw_split(d["name"], root, split, n_fake)
    x = _resize_all(np.ascontiguousarray(x), res)
    path.parent.mkdir(parents=True, exist_ok=True)
    if y is None:
        np.savez(path, x=x)
    else:
        np.savez(path, x=x, y=y)
    return x, y


def load_unlabeled(cfg: dict) -> np.ndarray:
    x, _ = load_split(cfg, "unlabeled")
    frac = float(cfg["train"].get("data_frac", 1.0))
    n = int(round(len(x) * frac))
    return x[:n]


# --------------------------------------------------------------------------- #
# Labeled subsets for the probes (generated ONCE, spec Section 3.1)
# --------------------------------------------------------------------------- #

def make_label_subsets(y_train: np.ndarray, fractions, n_draws: int) -> dict:
    from sklearn.model_selection import train_test_split
    subsets = {}
    for frac in fractions:
        for draw in range(n_draws):
            if frac == 1.0:
                subsets[(frac, draw)] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(np.arange(len(y_train)), train_size=frac,
                                          stratify=y_train, random_state=draw)
                subsets[(frac, draw)] = np.sort(idx)
    return subsets


def subsets_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["results"]) / "label_subsets.pkl"


def load_label_subsets(cfg: dict) -> dict:
    p = subsets_path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m mo433.make_subsets --config ...` first")
    with open(p, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- #
# Evaluation transforms (deterministic)
# --------------------------------------------------------------------------- #

def eval_transform(resolution: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> T.Compose:
    return T.Compose([
        T.Resize(resolution, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(resolution),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray | None, transform):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.transform(Image.fromarray(self.x[i]))
        return img, (int(self.y[i]) if self.y is not None else -1)


def eval_loader(x, y, transform, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(ArrayDataset(x, y, transform), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------- #
# Training augmentation (rows B and C share it)
# --------------------------------------------------------------------------- #

def lightly_view_transform(cfg: dict):
    from lightly.transforms.vicreg_transform import VICRegViewTransform
    a, res = cfg["augment"], int(cfg["dataset"]["resolution"])
    return VICRegViewTransform(
        input_size=res, cj_prob=a["cj_prob"], cj_strength=a["cj_strength"],
        cj_bright=a["cj_bright"], cj_contrast=a["cj_contrast"], cj_sat=a["cj_sat"],
        cj_hue=a["cj_hue"], min_scale=a["min_scale"], random_gray_scale=a["gray_prob"],
        solarize_prob=a["solarize_prob"], gaussian_blur=a["blur_prob"],
        sigmas=tuple(a["blur_sigmas"]), hf_prob=a["hf_prob"],
        normalize={"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)})


def gpu_view_transform(cfg: dict) -> nn.Module:
    """Kornia re-implementation of the same VICReg view transform, applied per
    sample on GPU batches (spec Section 3.9: move augmentation to the GPU when the
    data loader is the bottleneck). Input: float tensor in [0,1], (B,3,H,W)."""
    import kornia.augmentation as K
    a, res = cfg["augment"], int(cfg["dataset"]["resolution"])
    s = a["cj_strength"]
    sig = tuple(float(v) for v in a["blur_sigmas"])
    ksize = 2 * int(np.ceil(3 * sig[1])) + 1
    return nn.Sequential(
        K.RandomResizedCrop((res, res), scale=(a["min_scale"], 1.0)),
        K.RandomHorizontalFlip(p=a["hf_prob"]),
        K.ColorJitter(s * a["cj_bright"], s * a["cj_contrast"], s * a["cj_sat"], s * a["cj_hue"],
                      p=a["cj_prob"]),
        K.RandomGrayscale(p=a["gray_prob"]),
        K.RandomSolarize(thresholds=0.0, additions=0.0, p=a["solarize_prob"]),  # threshold 0.5 as PIL
        K.RandomGaussianBlur((ksize, ksize), sig, p=a["blur_prob"]),
        K.Normalize(mean=torch.tensor(IMAGENET_MEAN), std=torch.tensor(IMAGENET_STD)),
    )


class _MultiViewArray(Dataset):
    def __init__(self, x, view_tf, n_views):
        self.x, self.tf, self.n = x, view_tf, n_views

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        return tuple(self.tf(img) for _ in range(self.n))


class TrainStream:
    """Yields, for each optimizer step, a list of `n_views` augmented, normalized
    views on `device`. Same number of steps per epoch for rows B and C (drop_last)."""

    def __init__(self, cfg: dict, x: np.ndarray, n_views: int, device: torch.device, seed: int):
        self.cfg, self.n_views, self.device = cfg, n_views, device
        self.bs = int(cfg["train"]["batch_size"])
        self.backend = cfg["train"]["aug_backend"]
        self.gen = torch.Generator().manual_seed(seed)
        if len(x) < self.bs:
            raise ValueError(f"unlabeled set ({len(x)}) smaller than batch size ({self.bs})")
        self.steps_per_epoch = len(x) // self.bs
        if self.backend == "gpu":
            self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)  # uint8
            self.aug = gpu_view_transform(cfg).to(device)
        elif self.backend == "lightly":
            nw = int(cfg["train"]["num_workers"])
            self.loader = DataLoader(
                _MultiViewArray(x, lightly_view_transform(cfg), n_views), batch_size=self.bs,
                shuffle=True, drop_last=True, num_workers=nw, generator=self.gen,
                pin_memory=device.type == "cuda", persistent_workers=nw > 0)
        else:
            raise ValueError(f"unknown aug_backend {self.backend!r}")

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        if self.backend == "gpu":
            perm = torch.randperm(len(self.x), generator=self.gen)
            for s in range(self.steps_per_epoch):
                idx = perm[s * self.bs:(s + 1) * self.bs].to(self.device)
                batch = self.x[idx].float().div_(255)
                with torch.no_grad():
                    views = [self.aug(batch) for _ in range(self.n_views)]
                # yield OUTSIDE no_grad: a context manager stays active across `yield`,
                # which would silently disable autograd in the caller's training step
                yield views
        else:
            for views in self.loader:
                yield [v.to(self.device, non_blocking=True) for v in views]
