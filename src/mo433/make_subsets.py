"""Generates the stratified labeled subsets ONCE (spec Section 3.1) and caches the
dataset arrays.  Every encoder is later probed on exactly these indices.

  python -m mo433.make_subsets --config configs/stl10.yaml
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np

from .config import add_config_args, load_config
from .data import load_split, make_label_subsets, subsets_path, load_unlabeled


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)

    x_tr, y_tr = load_split(cfg, "train")
    x_te, y_te = load_split(cfg, "test")
    x_un = load_unlabeled(cfg)
    print(f"train {x_tr.shape} test {x_te.shape} unlabeled subset {x_un.shape}")
    print("train class counts:", np.bincount(y_tr).tolist())

    path = subsets_path(cfg)
    if path.exists() and not a.overwrite:
        print(f"{path} exists; not regenerating (use --overwrite to force)")
        return
    ev = cfg["eval"]
    subsets = make_label_subsets(y_tr, ev["fractions"], int(ev["n_draws"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(subsets, f)
    for (frac, draw), idx in sorted(subsets.items()):
        print(f"  frac {frac:.2f} draw {draw}: {len(idx)} images, "
              f"min per class {np.bincount(y_tr[idx]).min()}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
