"""Small shared helpers: seeding, device, naming, json io, timers."""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_description(device: torch.device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"{p.name} ({p.total_memory / 2**30:.1f} GB), torch {torch.__version__}"
    import platform
    return f"{device.type}: {platform.processor() or platform.machine()} ({os.cpu_count()} threads), torch {torch.__version__}"


def run_name(row: str, size: str, seed: int, tag: str = "") -> str:
    """Encoder identifier used everywhere: e.g. B-S-s0, C-L-s1-data50, D, D-mae."""
    if row == "D":
        return f"D-{tag}" if tag else "D"
    name = f"{row}-{size}-s{seed}"
    return f"{name}-{tag}" if tag else name


def run_tag(cfg: dict) -> str:
    """Tag of a training setting that differs from the main comparison (empty for the
    main runs). Parts, in this order and joined by "-":
      data50  train.data_frac = 0.5     (required ablation: amount of unlabeled data)
      ep25    train.epochs = 25         (extra: training length; main = train.main_epochs)
      patch   distill.target = cls+patch (extra: also distil the teacher's patch tokens)
      mae     distill.teacher = mae      (extra: second teacher, see `extra_teachers`)"""
    parts = []
    frac = float(cfg["train"].get("data_frac", 1.0))
    if frac != 1.0:
        parts.append(f"data{int(round(frac * 100))}")
    ep, main_ep = int(cfg["train"]["epochs"]), int(cfg["train"].get("main_epochs", cfg["train"]["epochs"]))
    if ep != main_ep:
        parts.append(f"ep{ep}")
    d = cfg.get("distill", {})
    if d.get("target", "cls") != "cls":
        parts.append({"cls+patch": "patch"}[d["target"]])
    if d.get("teacher"):
        parts.append(str(d["teacher"]))
    return "-".join(parts)


ablation_tag = run_tag  # backwards-compatible name


def parse_name(name: str) -> dict:
    """Inverse of run_name."""
    parts = name.split("-")
    if parts[0] == "D":
        return {"row": "D", "size": "T", "seed": 0, "tag": "-".join(parts[1:])}
    return {"row": parts[0], "size": parts[1], "seed": int(parts[2][1:]),
            "tag": "-".join(parts[3:])}


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def timer(store: dict, key: str, device: torch.device | None = None):
    """Accumulates wall-clock seconds into store[key] (synchronising CUDA)."""
    if device is not None:
        sync(device)
    t0 = time.perf_counter()
    yield
    if device is not None:
        sync(device)
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0
