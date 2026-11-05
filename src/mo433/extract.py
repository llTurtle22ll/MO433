"""Feature extraction: ONE function, called identically for every encoder (A, B, C, D),
always with the deterministic evaluation transform.  Features are cached to disk.

  python -m mo433.extract --config configs/stl10.yaml --all
  python -m mo433.extract --config configs/stl10.yaml --encoders D A-S-s0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import add_config_args, load_config
from .data import eval_loader, eval_transform, load_split
from .models import backbone_path, count_params, load_encoder
from .registry import all_encoders
from .utils import get_device, parse_name


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(model(x.to(device)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def features_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["features"]) / f"{name}.npz"


def extract_encoder(cfg: dict, name: str, device=None, overwrite: bool = False) -> Path | None:
    out = features_path(cfg, name)
    if out.exists() and not overwrite:
        return out
    info = parse_name(name)
    if info["row"] in ("B", "C") and not backbone_path(cfg, name).exists():
        print(f"[skip] {name}: no trained backbone yet")
        return None
    device = device or get_device()
    model, res, (mean, std) = load_encoder(cfg, name, device)
    tf = eval_transform(res, mean, std)
    bs, nw = int(cfg["eval"]["batch_size"]), int(cfg["train"]["num_workers"])
    result = {}
    for split in ("train", "test"):
        x, y = load_split(cfg, split)
        f, yy = extract(model, eval_loader(x, y, tf, bs, nw), device)
        result[f"{split}_x"], result[f"{split}_y"] = f.astype(np.float32), yy
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **result, params=count_params(model), feat_dim=result["train_x"].shape[1],
             resolution=res)
    print(f"[extract] {name}: train {result['train_x'].shape} test {result['test_x'].shape} -> {out}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def load_features(cfg: dict, name: str) -> dict:
    z = np.load(features_path(cfg, name))
    return {k: z[k] for k in z.files}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--encoders", nargs="+")
    g.add_argument("--all", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    device = get_device()
    for name in (all_encoders(cfg) if a.all else a.encoders):
        extract_encoder(cfg, name, device, a.overwrite)


if __name__ == "__main__":
    main()
