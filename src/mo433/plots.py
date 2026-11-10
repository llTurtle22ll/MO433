"""Figures: label-efficiency curve (main figure), C−B gap vs student parameters,
2-D projection panel (A, B, C, D), ablation grid and training curves.

Encoding: colour = row (A aqua, B blue, C orange; the teacher D is a neutral dark
reference), student size = line style + marker (S solid/circle, L dashed/square).
Ordered quantities (label fraction, amount of unlabeled data) use a purple
sequential ramp (darker = more) so that blue/orange always mean rows B/C.
The exact numbers behind every figure are in results/<ds>/tables.md.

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
# Ordered quantities (label fraction, amount of unlabeled data) use a single-hue
# sequential ramp (light = less, dark = more) so they never reuse the row colours.
SEQ_COLOR = ["#c3b5e8", "#9581d4", "#6a4fbb", "#3d2a8a"]
CLASS_NAMES = {  # torchvision class order
    "stl10": ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"],
    "eurosat": ["AnnualCrop", "Forest", "HerbaceousVeg.", "Highway", "Industrial", "Pasture",
                "PermanentCrop", "Residential", "River", "SeaLake"],
}
METHOD_LABEL = {"tsne": "t-SNE", "umap": "UMAP"}


def _seq_colors(n: int) -> list[str]:
    """n colours from the sequential ramp, darkest last."""
    if n == 2:  # two levels: keep them well apart
        return [SEQ_COLOR[1], SEQ_COLOR[3]]
    return SEQ_COLOR[-n:] if n <= len(SEQ_COLOR) else [SEQ_COLOR[i % 4] for i in range(n)]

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
    fr = sorted(s.fraction.unique())
    # left: every encoder; right: zoom on the trained rows and the teacher (A is far below)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, rows in zip(axes, ("ABCD", "BCD")):
        for group, g in s[s.row.isin(list(rows))].groupby("group"):
            g = g.sort_values("fraction")
            row = g.row.iloc[0]
            ls, mk = ("-", "*") if row == "D" else st[g["size"].iloc[0]]
            ax.errorbar(g.fraction, g["mean"], yerr=g["std"], color=ROW_COLOR[row], ls=ls,
                        marker=mk, capsize=2.5, elinewidth=1, markersize=7 if row == "D" else 5,
                        label=ROW_LABEL[row] + ("" if row == "D" else f", {g['size'].iloc[0]}"))
        ax.set_xscale("log")
        ax.set_xticks(fr, [f"{f:.0%}" for f in fr])
        ax.minorticks_off()
        ax.set_xlabel("labeled fraction of the training split (log scale)")
    axes[0].set_ylabel(f"{probe.replace('_', ' ')} test accuracy")
    axes[0].set_title("all encoders")
    axes[1].set_title("zoom: B, C and D")
    fig.suptitle(f"Label efficiency — {cfg['dataset']['name']} "
                 f"(mean ± std over seeds × draws)", fontsize=10, y=1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.04), fontsize=7.5,
               ncol=4)
    fig.savefig(out); plt.close(fig)


def gap_vs_params(cfg, summ, out: Path, probe: str = "linear_svm"):
    g = gaps(summ, "C", "B")
    g = g[(g.probe == probe) & (g.tag == "default")]
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.axhline(0, color="#8a8984", lw=1)
    colors = _seq_colors(g.fraction.nunique())
    for i, (frac, gg) in enumerate(g.groupby("fraction")):
        gg = gg.sort_values("params")
        dodge = 1 + 0.04 * (i - 1.5)  # small horizontal offset so error bars do not overlap
        ax.errorbar(gg.params / 1e6 * dodge, gg.gap, yerr=gg.spread, color=colors[i],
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
    names_ = CLASS_NAMES.get(cfg["dataset"]["name"], [])
    handles = [plt.Line2D([], [], ls="", marker="o", color=cmap(c % 10),
                          label=names_[c] if c < len(names_) else str(c)) for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=len(classes), fontsize=7,
               title="true class (colour only for inspection; labels never used in training)",
               title_fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"{METHOD_LABEL.get(method, method)} of test features — same points and parameters for all encoders",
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
    # tags are ordered 100% first; colour by amount of data (darker = more)
    amount = {t: 100 if t == "default" else int(t.replace("data", "")) for t in tags}
    ramp = _seq_colors(len(tags))
    tag_color = {t: ramp[k] for k, t in enumerate(sorted(tags, key=amount.get))}
    for ax, frac in zip(axes, fracs):
        for j, tag in enumerate(tags):
            gg = g[(g.fraction == frac) & (g.tag == tag)].set_index("size").reindex(sizes)
            x = np.arange(len(sizes)) + (j - (len(tags) - 1) / 2) * w
            label = "100% unlabeled" if tag == "default" else tag.replace("data", "") + "% unlabeled"
            ax.bar(x, gg.gap, w * 0.92, yerr=gg.spread, color=tag_color[tag], capsize=2,
                   error_kw={"elinewidth": 1}, label=label)
        ax.axhline(0, color="#8a8984", lw=1)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_title(f"{frac:.0%} labels")
    axes[0].set_ylabel("C − B gap (linear SVM)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7.5,
               ncol=len(tags))
    fig.suptitle("Ablation: amount of unlabeled data × student size", fontsize=10, y=1.06)
    fig.savefig(out); plt.close(fig)


def training_curves(cfg, out: Path):
    from .registry import all_encoders
    main = set(all_encoders(cfg, include_ablation=False))  # extras share runs/
    runs = [p for p in sorted(Path(cfg["paths"]["runs"]).glob("*/log.csv")) if p.parent.name in main]
    if not runs:
        return
    st = _size_styles(cfg)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for p in runs:
        name = p.parent.name
        row, size = name.split("-")[:2]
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
