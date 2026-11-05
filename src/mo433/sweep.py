"""Small hyper-parameter sweep with THE SAME grid and effort for rows B and C
(spec Section 3.6).  Short runs on the small student, seed 0; each run is scored by
5-fold cross-validated k-NN on the labeled TRAIN split (the test split is never used).

  python -m mo433.sweep --config configs/stl10.yaml --param train.lr --values 5e-4 1e-3 2e-3 --epochs 20

`train.lr`/`train.epochs` are part of the matched budget ("same optimizer settings"),
so pick ONE value for both rows (column `mean_B_C`); per-row choices are only
legitimate for knobs outside the budget (e.g. `vicreg.proj_hidden`, `distill.proj_hidden`).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from .config import add_config_args, load_config
from .extract import extract_encoder, load_features
from .train import train
from .utils import run_name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--param", required=True, help="dotted config key, e.g. train.lr")
    p.add_argument("--values", nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=None, help="shortened epochs for the sweep")
    p.add_argument("--size", default="S")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    base = load_config(a.config, a.set)
    root = Path(base["paths"]["results"]) / "sweep"
    rows = []
    for raw in a.values:
        value = yaml.safe_load(raw)
        cfg = copy.deepcopy(base)
        node = cfg
        *head, last = a.param.split(".")
        for k in head:
            node = node[k]
        node[last] = value
        if a.epochs:
            cfg["train"]["epochs"] = a.epochs
            cfg["train"]["warmup_epochs"] = min(cfg["train"]["warmup_epochs"], max(1, a.epochs // 10))
        tag = f"{a.param}={raw}" + (f"_ep{a.epochs}" if a.epochs else "")
        cfg["paths"] = {**cfg["paths"], "runs": str(root / tag / "runs"),
                        "features": str(root / tag / "features")}
        for row in ("B", "C"):
            train(cfg, row, a.size, a.seed)
            name = run_name(row, a.size, a.seed)
            extract_encoder(cfg, name)
            f = load_features(cfg, name)
            clf = make_pipeline(Normalizer(), StandardScaler(),
                                KNeighborsClassifier(int(cfg["eval"]["knn_kmax"]), metric="cosine"))
            cv = StratifiedKFold(int(cfg["eval"]["cv_folds"]), shuffle=True, random_state=0)
            score = cross_val_score(clf, f["train_x"], f["train_y"], cv=cv).mean()
            rows.append({"param": a.param, "value": raw, "row": row, "cv_knn_acc": score})
            print(f"[sweep] {a.param}={raw} row {row}: CV k-NN {score:.4f}")
    df = pd.DataFrame(rows)
    wide = df.pivot(index="value", columns="row", values="cv_knn_acc")
    wide["mean_B_C"] = wide.mean(axis=1)
    out = root / f"sweep_{a.param}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out)
    print(wide.to_string())
    print(f"best shared value: {wide.mean_B_C.idxmax()}  (saved {out})")


if __name__ == "__main__":
    main()
