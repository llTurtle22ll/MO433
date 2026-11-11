"""Representation comparisons for the report (all from the cached features):

  * linear CKA (Kornblith et al., 2019) between every encoder and the teacher(s), and
    a CKA matrix between representative encoders (seed 0) -- how much of the
    teacher's representation geometry survives in the student;
  * per-class accuracy and confusion matrices of the linear SVM at 100 % labels
    (frozen C from `probes tune`), for rows A, B, C and D.

Features get the probes' preprocessing first (L2, then StandardScaler fitted on the
train split), so CKA compares exactly what the probes see. CKA is computed on the
test split.

  python -m mo433.compare --config configs/stl10.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .analyze import group_of, to_md
from .config import add_config_args, load_config
from .extract import features_path, load_features
from .latex_tables import _group_order
from .plots import CLASS_NAMES, ROW_COLOR, ROW_LABEL
from .probes import hparams_path, linear_svc, preprocess
from .registry import all_encoders
from .utils import load_json, parse_name


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA = ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)."""
    x = x.astype(np.float64) - x.mean(0)
    y = y.astype(np.float64) - y.mean(0)
    hsic = np.linalg.norm(y.T @ x) ** 2
    return float(hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def _test_feats(cfg, name):
    f = load_features(cfg, name)
    _, xte = preprocess(f["train_x"], f["test_x"])
    return xte


def _encoders(cfg) -> list[str]:
    """Main encoders (no ablation) + any extra encoder whose features exist."""
    names = all_encoders(cfg, include_ablation=False)
    if cfg.get("extras"):
        from .extras import EXTRAS, extra_encoders
        for e in EXTRAS:
            if e in cfg["extras"]:
                names += [n for n in extra_encoders(cfg, e) if n not in names]
    return [n for n in names if features_path(cfg, n).exists()]


def cka_tables(cfg, out: Path, md: list):
    names = _encoders(cfg)
    teachers = [t for t in ("D", "D-mae") if t in names]
    feats = {n: _test_feats(cfg, n) for n in names}
    rows = []
    for n in names:
        info = parse_name(n)
        r = {"encoder": n, **info, "group": group_of(info)}
        for t in teachers:
            r[f"cka_to_{t}"] = linear_cka(feats[n], feats[t])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cka_to_teacher.csv", index=False)
    agg = df.groupby("group")[[f"cka_to_{t}" for t in teachers]].agg(["mean", "std"])
    agg.columns = [" ".join(c) for c in agg.columns]
    order = sorted(agg.index, key=_group_order)
    agg = agg.reindex(order).reset_index()
    agg.to_csv(out / "cka_to_teacher_by_group.csv", index=False)
    md += ["## Linear CKA to the teacher (test split; mean ± std over seeds)\n", to_md(agg), ""]

    # matrix between representative encoders (seed 0, main sizes; + extras if present)
    rep = [n for n in (f"{r}-{s}-s0" for s in cfg["students"] for r in "ABC") if n in feats]
    rep += [n for n in names if n.endswith("-s0-patch") or n.endswith("-s0-mae")]
    rep += teachers
    m = np.array([[linear_cka(feats[a], feats[b]) for b in rep] for a in rep])
    pd.DataFrame(m, index=rep, columns=rep).to_csv(out / "cka_matrix.csv")
    fig, ax = plt.subplots(figsize=(0.55 * len(rep) + 2.2, 0.55 * len(rep) + 1.4))
    im = ax.imshow(m, vmin=0, vmax=1, cmap="Purples")
    ax.set_xticks(range(len(rep)), rep, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(rep)), rep, fontsize=7)
    ax.grid(False)
    for i in range(len(rep)):
        for j in range(len(rep)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if m[i, j] > 0.6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, fraction=0.04, label="linear CKA")
    ax.set_title(f"Linear CKA between encoders (test split, seed 0) — {cfg['dataset']['name']}", fontsize=9)
    fig.savefig(out / "figures" / "cka_matrix.png"); plt.close(fig)


def per_class(cfg, out: Path, md: list):
    hp = load_json(hparams_path(cfg))
    names = [n for n in all_encoders(cfg, include_ablation=False) if features_path(cfg, n).exists()]
    cls_names = CLASS_NAMES.get(cfg["dataset"]["name"])
    rows, conf = [], {}
    for n in names:
        f = load_features(cfg, n)
        xtr, xte = preprocess(f["train_x"], f["test_x"])
        pred = linear_svc(hp["linear_C"]).fit(xtr, f["train_y"]).predict(xte)
        y = f["test_y"]
        k = int(max(y.max(), pred.max())) + 1
        cm = confusion_matrix(y, pred, labels=range(k))
        info = parse_name(n)
        g = group_of(info)
        conf.setdefault(g, []).append(cm / cm.sum(1, keepdims=True).clip(1))
        for c in range(k):
            rows.append({"encoder": n, **info, "group": g, "class": c,
                         "class_name": cls_names[c] if cls_names and c < len(cls_names) else str(c),
                         "n_test": int(cm[c].sum()), "recall": cm[c, c] / max(1, cm[c].sum())})
        print(f"[per-class] {n}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_class_accuracy.csv", index=False)
    agg = df.groupby(["group", "class", "class_name"]).recall.agg(["mean", "std"]).reset_index()
    agg.to_csv(out / "per_class_accuracy_by_group.csv", index=False)
    wide = agg.assign(v=[f"{m:.3f} ± {s:.3f}" if s == s else f"{m:.3f}" for m, s in zip(agg["mean"], agg["std"])]) \
              .pivot(index="class_name", columns="group", values="v")
    cols = [c for c in sorted(wide.columns, key=_group_order) if not c.startswith("A")]
    wide = wide[cols].reindex(agg.drop_duplicates("class").sort_values("class").class_name).reset_index()
    md += ["## Per-class accuracy (recall), linear SVM at 100 % labels (mean ± std over seeds)\n",
           to_md(wide), ""]
    for g, cms in conf.items():
        np.save(out / f"confusion_{g}.npy", np.mean(cms, 0))

    labels = list(wide.class_name)
    sizes = list(cfg["students"])
    fig, axes = plt.subplots(len(sizes), 1, figsize=(9.5, 2.9 * len(sizes)), sharex=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sizes):
        groups = [f"B-{s}", f"C-{s}", "D"]
        w = 0.8 / len(groups)
        for j, g in enumerate(groups):
            a = agg[agg.group == g].sort_values("class")
            x = np.arange(len(a)) + (j - (len(groups) - 1) / 2) * w
            ax.bar(x, a["mean"], w * 0.92, yerr=a["std"].fillna(0), color=ROW_COLOR[g[0]], capsize=1.5,
                   error_kw={"elinewidth": 0.8}, label=ROW_LABEL[g[0]] + ("" if g == "D" else f", {s}"))
        ax.set_ylabel("recall"); ax.set_ylim(0, 1.0)
        ax.set_title(f"student {s}", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [x.rsplit(",", 1)[0] for x in l], fontsize=8, ncol=3, loc="outside lower center")
    axes[-1].set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=7.5)
    fig.suptitle(f"Per-class accuracy, linear SVM at 100 % labels — {cfg['dataset']['name']}", fontsize=10)
    fig.savefig(out / "figures" / "per_class_accuracy.png"); plt.close(fig)

    for s in sizes:
        groups = [g for g in (f"B-{s}", f"C-{s}", "D") if g in conf]
        fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.7))
        for ax, g in zip(np.atleast_1d(axes), groups):
            cm = np.mean(conf[g], 0)
            ax.imshow(cm, vmin=0, vmax=1, cmap="Purples")
            ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=6)
            ax.set_yticks(range(len(labels)), labels, fontsize=6)
            ax.grid(False)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if cm[i, j] >= 0.05:
                        ax.text(j, i, f"{cm[i, j]:.2f}"[1:] if cm[i, j] < 1 else "1", ha="center",
                                va="center", fontsize=5, color="white" if cm[i, j] > 0.5 else "#0b0b0b")
            ax.set_title(f"{ROW_LABEL[g[0]]}\n{g} (mean over seeds)", fontsize=8)
            ax.set_xlabel("predicted", fontsize=7); ax.set_ylabel("true", fontsize=7)
        fig.suptitle(f"Confusion matrices (row-normalised), linear SVM at 100 % labels — "
                     f"{cfg['dataset']['name']}", fontsize=9, y=1.02)
        fig.savefig(out / "figures" / f"confusion_{s}.png"); plt.close(fig)


def cpu_latency_table(cfg, out: Path, md: list):
    files = sorted(out.glob("model_profile_cpu_t*.csv"))
    if not files:
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = [c for c in df.columns if c.startswith("latency") or c in ("model", "params_M", "GFLOPs_per_img",
                                                                     "input_res", "threads")]
    md += ["## CPU latency (fp32, eval mode)\n", to_md(df[cols]),
           f"\nDevice: {df.device.iloc[0]}\n"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--skip", nargs="*", default=[], choices=["cka", "per_class", "cpu"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    out = Path(cfg["paths"]["results"]) / "report"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    md = [f"# Representation comparisons — {cfg['dataset']['name']}\n"]
    if "cka" not in a.skip:
        cka_tables(cfg, out, md)
    if "per_class" not in a.skip:
        per_class(cfg, out, md)
    if "cpu" not in a.skip:
        cpu_latency_table(cfg, out, md)
    (out / "tables_report.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"saved {out / 'tables_report.md'}")


if __name__ == "__main__":
    main()
