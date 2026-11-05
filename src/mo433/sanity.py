"""Sanity / collapse check for one encoder (spec Sections 3.3 and 3.4).

Runs the k-NN probe (100% and 1% labels), the per-dimension std of the
L2-normalised embeddings and k-means NMI.  Use it on the teacher BEFORE any
distillation, and on every row-B run (a healthy loss curve does not exclude collapse).

  python -m mo433.sanity --config configs/stl10.yaml --encoder D
  python -m mo433.sanity --config configs/stl10.yaml --encoder B-S-s0
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from .config import add_config_args, load_config
from .extract import extract_encoder, load_features
from .probes import diagnose_encoder, knn_k, preprocess
from .utils import save_json
from pathlib import Path


def check(cfg: dict, name: str) -> dict:
    extract_encoder(cfg, name)
    f = load_features(cfg, name)
    xtr, ytr, xte, yte = f["train_x"], f["train_y"], f["test_x"], f["test_y"]
    n_cls = len(np.unique(ytr))
    res = {"encoder": name, "chance": 1 / n_cls}
    rng = np.random.default_rng(0)
    for frac in (1.0, 0.01):
        idx = np.arange(len(ytr)) if frac == 1.0 else np.concatenate(
            [rng.choice(np.where(ytr == c)[0], max(1, int(frac * (ytr == c).sum())), replace=False)
             for c in range(n_cls)])
        a, b = preprocess(xtr[idx], xte)
        k = knn_k(ytr[idx], int(cfg["eval"]["knn_kmax"]))
        res[f"knn_acc_{int(frac*100)}pct"] = KNeighborsClassifier(k, metric="cosine").fit(a, ytr[idx]).score(b, yte)
    res.update(diagnose_encoder(cfg, name))
    checks = {
        "knn_above_2x_chance": res["knn_acc_100pct"] > 2 * res["chance"],
        "emb_std_not_collapsed": res["emb_std_x_sqrt_d"] > 0.1,  # 1.0 = isotropic, 0 = collapsed
        "kmeans_nmi_above_0.1": res["kmeans_nmi"] > 0.1,
    }
    res["checks"] = checks
    res["passed"] = all(checks.values())
    print(f"\n=== sanity: {name} ===")
    print(f"k-NN acc 100% labels: {res['knn_acc_100pct']:.4f}  1% labels: {res['knn_acc_1pct']:.4f}  "
          f"(chance {res['chance']:.3f})")
    print(f"per-dim std of L2-normalised embeddings: {res['emb_std_mean']:.4f} "
          f"(x sqrt(d) = {res['emb_std_x_sqrt_d']:.3f}; 1 = isotropic, ~0 = collapsed)")
    print(f"effective rank: {res['effective_rank']:.1f} / {res['feat_dim']}")
    print(f"k-means NMI: {res['kmeans_nmi']:.4f}  ARI: {res['kmeans_ari']:.4f}")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    save_json(res, Path(cfg["paths"]["results"]) / "sanity" / f"{name}.json")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--encoder", nargs="+", default=["D"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    ok = all(check(cfg, n)["passed"] for n in a.encoder)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
