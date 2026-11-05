"""Figures: label-efficiency curve (main figure), C−B gap vs student parameters,
2-D projection panel (A, B, C, D), ablation grid and training curves.

Encoding: colour = row (A aqua, B blue, C orange; the teacher D is a neutral dark
reference), student size = line style + marker (S solid/circle, L dashed/square).
Every series is also labelled directly at its right end; the numbers are in
results/<ds>/tables.md (table view).

  python -m mo433.plots --config configs/stl10.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analyze import gaps, load_raw, summarize
from .config import add_config_args, load_config

ROW_COLOR = {"A": "#1baf7a", "B": "#2a78d6", "C": "#eb6834", "D": "#52514e"}
ROW_LABEL = {"A": "A random init", "B": "B direct (VICReg)", "C": "C distilled", "D": "D teacher"}
SIZE_STYLE = {0: ("-", "o"), 1: ("--", "s"), 2: (":", "^"), 3: ("-.", "D")}
FRAC_COLOR = ["#2a78d6", "#eb6834", "#1baf7a", "#52514e"]  # categorical order, fixed

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 5, "legend.frameon": False, "figure.facecolor": "#ffffff",
})


def _size_styles(cfg):
    return {s: SIZE_STYLE[i % 4] for i, s in enumerate(cfg["students"])}


def label_efficiency(cfg, summ, out: Path, probe: str = "linear_svm"):
    st = _size_styles(cfg)
    s = summ[(summ.probe == probe) & (summ.tag == "")]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for group, g in s.groupby("group"):
        g = g.sort_values("fraction")
        row = g.row.iloc[0]
        ls, mk = ("-", "*") if row == "D" else st[g["size"].iloc[0]]
        ax.errorbar(g.fraction, g["mean"], yerr=g["std"], color=ROW_COLOR[row], ls=ls, marker=mk,
                    capsize=2.5, elinewidth=1, markersize=7 if row == "D" else 5,
                    label=ROW_LABEL[row] + ("" if row == "D" else f", {g['size'].iloc[0]}"))
    ax.set_xscale("log")
    fr = sorted(s.fraction.unique())
    ax.set_xticks(fr, [f"{f:.0%}" for f in fr])
    ax.minorticks_off()
    ax.set_xlabel("labeled fraction of the training split (log scale)")
    ax.set_ylabel(f"{probe.replace('_', ' ')} test accuracy")
    ax.set_title(f"Label efficiency — {cfg['dataset']['name']} (mean ± std over seeds × draws)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5, ncol=3)
    fig.savefig(out); plt.close(fig)


def gap_vs_params(cfg, summ, out: Path, probe: str = "linear_svm"):
    g = gaps(summ, "C", "B")
    g = g[(g.probe == probe) & (g.tag == "default")]
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.axhline(0, color="#8a8984", lw=1)
    for i, (frac, gg) in enumerate(g.groupby("fraction")):
        gg = gg.sort_values("params")
        dodge = 1 + 0.04 * (i - 1.5)  # small horizontal offset so error bars do not overlap
        ax.errorbar(gg.params / 1e6 * dodge, gg.gap, yerr=gg.spread, color=FRAC_COLOR[i % 4],
                    marker="o", capsize=2.5, elinewidth=1, label=f"{frac:.0%} labels")
    ax.set_xscale("log")
    ps = sorted(g.params.unique())
    ax.set_xticks([p / 1e6 for p in ps], [f"{p/1e6:.2f}M\n({s})" for p, s in
                                         zip(ps, g.drop_duplicates("params").sort_values("params")["size"])])
    ax.minorticks_off()
    ax.set_xlabel("student parameters")
    ax.set_ylabel("C − B accuracy gap (linear SVM)")
    ax.set_title("Distillation advantage vs student size\n(error bar: sqrt(std_B² + std_C²))")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4)
    fig.savefig(out); plt.close(fig)


def projection_panel(cfg, out: Path, size: str, seed: int, method: str = "tsne"):
    d = Path(cfg["paths"]["results"]) / method
    names = [f"A-{size}-s{seed}", f"B-{size}-s{seed}", f"C-{size}-s{seed}", "D"]
    if not all((d / f"{n}.npz").exists() for n in names):
        return
    # 10 classes need a qualitative palette; tab10 is the conventional choice for class labels
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, n in zip(axes, names):
        z = np.load(d / f"{n}.npz")
        ax.scatter(z["emb"][:, 0], z["emb"][:, 1], c=z["y"] % 10, cmap=cmap, s=3, linewidths=0,
                   vmin=0, vmax=9)
        ax.set_title(f"{ROW_LABEL[n[0]]}\n{n}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#e6e5e0")
    ys = np.load(d / f"{names[0]}.npz")["y"]
    classes = sorted(np.unique(ys))
    handles = [plt.Line2D([], [], ls="", marker="o", color=cmap(c % 10), label=str(c)) for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=len(classes), fontsize=7,
               title="true class (colour only for inspection; labels never used in training)",
               title_fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"{method.upper()} of test features — same points and parameters for all encoders",
                 fontsize=10, y=1.1)
    fig.savefig(out); plt.close(fig)


def ablation_grid(cfg, summ, out: Path, probe: str = "linear_svm"):
    g = gaps(summ, "C", "B")
    g = g[g.probe == probe]
    if g.tag.nunique() < 2:
        return
    fracs = sorted(g.fraction.unique())
    sizes = list(cfg["students"])
    tags = sorted(g.tag.unique(), key=lambda t: (t != "default", t))
    fig, axes = plt.subplots(1, len(fracs), figsize=(2.6 * len(fracs), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.8 / len(tags)
    for ax, frac in zip(axes, fracs):
        for j, tag in enumerate(tags):
            gg = g[(g.fraction == frac) & (g.tag == tag)].set_index("size").reindex(sizes)
            x = np.arange(len(sizes)) + (j - (len(tags) - 1) / 2) * w
            label = "100% unlabeled" if tag == "default" else tag.replace("data", "") + "% unlabeled"
            ax.bar(x, gg.gap, w * 0.92, yerr=gg.spread, color=FRAC_COLOR[j % 4], capsize=2,
                   error_kw={"elinewidth": 1}, label=label)
        ax.axhline(0, color="#8a8984", lw=1)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_title(f"{frac:.0%} labels")
    axes[0].set_ylabel("C − B gap (linear SVM)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Ablation: amount of unlabeled data × student size", fontsize=10, y=1.06)
    fig.savefig(out); plt.close(fig)


def training_curves(cfg, out: Path):
    runs = sorted(Path(cfg["paths"]["runs"]).glob("*/log.csv"))
    if not runs:
        return
    st = _size_styles(cfg)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for p in runs:
        name = p.parent.name
        row, size = name.split("-")[:2]
        if len(name.split("-")) > 3:
            continue  # ablation runs omitted for readability
        log = pd.read_csv(p)
        ls, _ = st.get(size, ("-", "o"))
        ax = axes[0] if row == "B" else axes[1]
        ax.plot(log.epoch, log.loss, color=ROW_COLOR[row], ls=ls, lw=1.2, alpha=0.8)
        axes[2].plot(log.epoch, log.feat_std * np.sqrt(cfg["students"][size]["width"] * 8),
                     color=ROW_COLOR[row], ls=ls, lw=1.2, alpha=0.8)
    axes[0].set_title("Row B: VICReg loss"); axes[1].set_title("Row C: distillation loss")
    axes[2].set_title("Collapse monitor: per-dim std × sqrt(d)\n(of L2-normalised backbone features)")
    for ax in axes:
        ax.set_xlabel("epoch")
    handles = [plt.Line2D([], [], color=ROW_COLOR[r], label=ROW_LABEL[r]) for r in "BC"] + \
              [plt.Line2D([], [], color="#52514e", ls=st[s][0], label=f"size {s}") for s in st]
    axes[2].legend(handles=handles, fontsize=7)
    fig.savefig(out); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--method", default="tsne", choices=["tsne", "umap"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    fig_dir = Path(cfg["paths"]["results"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summ = summarize(load_raw(cfg))
    for probe in ("linear_svm", "knn", "rbf_svm"):
        label_efficiency(cfg, summ, fig_dir / f"label_efficiency_{probe}.png", probe)
    gap_vs_params(cfg, summ, fig_dir / "gap_vs_params.png")
    for size, seeds in cfg["seeds"].items():
        projection_panel(cfg, fig_dir / f"projection_{a.method}_{size}.png", size, int(seeds[0]), a.method)
    ablation_grid(cfg, summ, fig_dir / "ablation_grid.png")
    training_curves(cfg, fig_dir / "training_curves.png")
    print(f"figures in {fig_dir}: {sorted(x.name for x in fig_dir.glob('*.png'))}")


if __name__ == "__main__":
    main()
