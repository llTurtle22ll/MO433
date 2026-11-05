"""Probes and unsupervised diagnostics, applied identically to every encoder.

Preprocessing (everywhere): L2-normalise each vector, then StandardScaler fitted on
the probe's training subset only.  SVM hyper-parameters are chosen ONCE by CV on a
single encoder (eval.tune_encoder, 100% labels, train split only) and frozen.

  python -m mo433.probes tune     --config configs/stl10.yaml
  python -m mo433.probes evaluate --config configs/stl10.yaml
  python -m mo433.probes diagnose --config configs/stl10.yaml
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from .config import add_config_args, load_config
from .data import load_label_subsets
from .extract import features_path, load_features
from .registry import all_encoders
from .utils import load_json, parse_name, save_json

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def preprocess(x_fit: np.ndarray, *others: np.ndarray):
    """L2-normalise, then standardise with statistics of x_fit only."""
    l2 = Normalizer()
    sc = StandardScaler().fit(l2.transform(x_fit))
    return [sc.transform(l2.transform(x)) for x in (x_fit, *others)]


def knn_k(y_sub: np.ndarray, kmax: int) -> int:
    return int(min(kmax, np.bincount(y_sub).min()))  # k = min(20, n_per_class)


def linear_svc(C):
    return LinearSVC(C=C, max_iter=20000, dual="auto")


def rbf_svc(C, gamma):
    return SVC(C=C, kernel="rbf", gamma=gamma)


def hparams_path(cfg) -> Path:
    return Path(cfg["paths"]["results"]) / "probe_hparams.json"


# --------------------------------------------------------------------------- #
def tune(cfg: dict) -> dict:
    ev = cfg["eval"]
    name = ev["tune_encoder"]
    f = load_features(cfg, name)
    x, y = f["train_x"], f["train_y"]  # train split, 100% labels; the test split is never used
    cv = StratifiedKFold(int(ev["cv_folds"]), shuffle=True, random_state=0)
    lin = GridSearchCV(make_pipeline(Normalizer(), StandardScaler(), linear_svc(1.0)),
                       {"linearsvc__C": ev["linear_C_grid"]}, cv=cv, n_jobs=-1).fit(x, y)
    gammas = [g if g == "scale" else float(g) for g in ev["rbf_gamma_grid"]]
    rbf = GridSearchCV(make_pipeline(Normalizer(), StandardScaler(), rbf_svc(1.0, "scale")),
                       {"svc__C": ev["rbf_C_grid"], "svc__gamma": gammas}, cv=cv, n_jobs=-1).fit(x, y)
    hp = {"tuned_on": name, "fraction": 1.0, "cv_folds": ev["cv_folds"],
          "linear_C": lin.best_params_["linearsvc__C"], "linear_cv_acc": lin.best_score_,
          "rbf_C": rbf.best_params_["svc__C"], "rbf_gamma": rbf.best_params_["svc__gamma"],
          "rbf_cv_acc": rbf.best_score_}
    save_json(hp, hparams_path(cfg))
    print(f"[tune] frozen probe hyper-parameters (on {name}): {hp}")
    return hp


# --------------------------------------------------------------------------- #
def probe_encoder(cfg: dict, name: str, hp: dict, subsets: dict) -> pd.DataFrame:
    ev = cfg["eval"]
    f = load_features(cfg, name)
    xtr_all, ytr_all, xte, yte = f["train_x"], f["train_y"], f["test_x"], f["test_y"]
    info = parse_name(name)
    rows = []
    for (frac, draw), idx in sorted(subsets.items()):
        xtr, ytr = xtr_all[idx], ytr_all[idx]
        xtr_p, xte_p = preprocess(xtr, xte)
        k = knn_k(ytr, int(ev["knn_kmax"]))
        accs = {"knn": KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(xtr_p, ytr).score(xte_p, yte),
                "linear_svm": linear_svc(hp["linear_C"]).fit(xtr_p, ytr).score(xte_p, yte)}
        # RBF: subsample to a fixed size if needed (stratification not required at that size)
        cap = int(ev["rbf_max_train"])
        if len(ytr) > cap:
            sel = np.random.default_rng(draw).choice(len(ytr), cap, replace=False)
            xr, yr = xtr_p[sel], ytr[sel]
        else:
            xr, yr = xtr_p, ytr
        accs["rbf_svm"] = rbf_svc(hp["rbf_C"], hp["rbf_gamma"]).fit(xr, yr).score(xte_p, yte)
        for probe, acc in accs.items():
            rows.append({"encoder": name, **info, "fraction": frac, "draw": draw, "probe": probe,
                         "accuracy": acc, "k": k if probe == "knn" else None,
                         "n_train": len(ytr), "feat_dim": xtr.shape[1], "params": int(f["params"])})
    return pd.DataFrame(rows)


def evaluate(cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    hp_file = hparams_path(cfg)
    if not hp_file.exists():
        raise FileNotFoundError(f"{hp_file} missing: run `python -m mo433.probes tune` first")
    hp, subsets = load_json(hp_file), load_label_subsets(cfg)
    out_dir = Path(cfg["paths"]["results"]) / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in all_encoders(cfg):
        if not features_path(cfg, name).exists():
            continue
        cache = out_dir / f"{name}.csv"
        if cache.exists() and not overwrite:
            frames.append(pd.read_csv(cache)); continue
        df = probe_encoder(cfg, name, hp, subsets)
        df.to_csv(cache, index=False)
        frames.append(df)
        lin = df[df.probe == "linear_svm"].groupby("fraction").accuracy.mean()
        print(f"[probe] {name}: linear-SVM " + " ".join(f"{k:.0%}:{v:.3f}" for k, v in lin.items()))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(Path(cfg["paths"]["results"]) / "probes_raw.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
def embedding_stats(x: np.ndarray) -> dict:
    """Collapse diagnostics on L2-normalised embeddings."""
    z = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    std = z.std(0)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    p = s**2 / (s**2).sum()
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))  # Roy & Vetterli (2007)
    d = x.shape[1]
    return {"emb_std_mean": float(std.mean()), "emb_std_x_sqrt_d": float(std.mean() * np.sqrt(d)),
            "effective_rank": eff_rank, "feat_dim": d}


def diagnose_encoder(cfg: dict, name: str) -> dict:
    f = load_features(cfg, name)
    _, xte = preprocess(f["train_x"], f["test_x"])  # scaler fit on train split features (no labels)
    yte = f["test_y"]
    n_cls = len(np.unique(yte))
    pred = KMeans(n_clusters=n_cls, n_init=10, random_state=0).fit_predict(xte)
    return {"encoder": name, **parse_name(name), "params": int(f["params"]),
            "kmeans_nmi": normalized_mutual_info_score(yte, pred),
            "kmeans_ari": adjusted_rand_score(yte, pred), **embedding_stats(f["test_x"])}


def diagnose(cfg: dict) -> pd.DataFrame:
    rows = [diagnose_encoder(cfg, n) for n in all_encoders(cfg) if features_path(cfg, n).exists()]
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["paths"]["results"]) / "diagnostics.csv", index=False)
    print(df[["encoder", "kmeans_nmi", "kmeans_ari", "emb_std_x_sqrt_d", "effective_rank"]].to_string())
    return df


def projections(cfg: dict, method: str = "tsne", overwrite: bool = False) -> None:
    """2-D projection of the test features, same points and parameters for every encoder."""
    ev = cfg["eval"]
    out_dir = Path(cfg["paths"]["results"]) / method
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in all_encoders(cfg, include_ablation=False):
        out = out_dir / f"{name}.npz"
        if not features_path(cfg, name).exists() or (out.exists() and not overwrite):
            continue
        f = load_features(cfg, name)
        n = len(f["test_y"])
        sel = np.sort(np.random.default_rng(0).choice(n, min(n, int(ev["tsne_points"])), replace=False))
        _, xte = preprocess(f["train_x"], f["test_x"][sel])
        if method == "tsne":
            from sklearn.manifold import TSNE
            emb = TSNE(2, perplexity=float(ev["tsne_perplexity"]), init="pca",
                       random_state=0).fit_transform(xte)
        else:
            import umap
            emb = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                            random_state=0).fit_transform(xte)
        np.savez(out, emb=emb, y=f["test_y"][sel])
        print(f"[{method}] {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["tune", "evaluate", "diagnose", "project"])
    add_config_args(p)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--method", default="tsne", choices=["tsne", "umap"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    if a.command == "tune":
        tune(cfg)
    elif a.command == "evaluate":
        evaluate(cfg, a.overwrite)
    elif a.command == "diagnose":
        diagnose(cfg)
    else:
        projections(cfg, a.method, a.overwrite)


if __name__ == "__main__":
    main()
