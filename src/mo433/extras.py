"""Extra experiments (spec Section 9, stretch goals), defined in the `extras:` section
of the config and run by `run_extras.sh`:

  sizes   more student sizes (XS, M next to S, L)      -> accuracy and C-B gap vs parameters
  epochs  shorter trainings (25 / 50 epochs, size S)   -> does C's advantage depend on length?
  patch   row C that also distils the patch tokens     -> CLS-only vs CLS + patch distillation
  mae     row C with a second teacher (MAE ViT-B/16)   -> joint-embedding vs reconstruction teacher

Each extra changes ONE setting relative to the main comparison and reuses the main runs
as reference (same seeds, labeled subsets, frozen probe hyper-parameters and
preprocessing). Run names carry the change (utils.run_tag): B-XS-s0, C-S-s1-ep25,
C-L-s0-patch, C-S-s2-mae, D-mae. Nothing here changes the main tables.

  python -m mo433.extras plan     --config configs/stl10.yaml --extra sizes  # one line per training
  python -m mo433.extras evaluate --config configs/stl10.yaml --extra sizes  # features, checks, probes
  python -m mo433.extras report   --config configs/stl10.yaml                # tables + figures
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analyze import gaps, group_of, run_costs, summarize, to_md
from .config import add_config_args, apply_overrides, load_config
from .utils import load_json, parse_name, run_name, run_tag

EXTRAS = ("sizes", "epochs", "patch", "mae")


# --------------------------------------------------------------------------- #
# What each extra contains
# --------------------------------------------------------------------------- #

def plan(cfg: dict, extra: str) -> list[dict]:
    """Every training of one extra: row, size, seed, config overrides and run name."""
    spec = cfg["extras"][extra]
    out = []
    for label, overrides in spec["variants"].items():
        vcfg = apply_overrides(copy.deepcopy(cfg), list(overrides))
        tag = run_tag(vcfg)
        for size, seeds in spec["runs"].items():
            for seed in seeds:
                for row in spec["rows"]:
                    out.append({"row": row, "size": size, "seed": int(seed),
                                "overrides": list(overrides), "tag": tag,
                                "name": run_name(row, size, int(seed), tag)})
    return out


def extra_encoders(cfg: dict, extra: str) -> list[str]:
    return [p["name"] for p in plan(cfg, extra)] + list(cfg["extras"][extra].get("also", []))


def results_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["results"]) / "extras"


# --------------------------------------------------------------------------- #
# Evaluation: identical to the main study (same functions, frozen hyper-parameters)
# --------------------------------------------------------------------------- #

def evaluate(cfg: dict, extra: str) -> None:
    from .data import load_label_subsets
    from .extract import extract_encoder, features_path
    from .probes import diagnose_encoder, hparams_path, probe_encoder
    from .sanity import check
    from .utils import get_device

    device = get_device()
    names = extra_encoders(cfg, extra)
    for n in names:
        extract_encoder(cfg, n, device)
    have = [n for n in names if features_path(cfg, n).exists()]
    if len(have) < len(names):
        print(f"[extras] {extra}: {len(names) - len(have)} encoders not trained yet: "
              f"{sorted(set(names) - set(have))}")

    for n in have:  # collapse check of every row-B run, as in the main study
        if n.startswith("B-") and not (Path(cfg["paths"]["results"]) / "sanity" / f"{n}.json").exists():
            check(cfg, n)

    hp, subsets = load_json(hparams_path(cfg)), load_label_subsets(cfg)
    probe_dir = Path(cfg["paths"]["results"]) / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    for n in have:
        cache = probe_dir / f"{n}.csv"
        if cache.exists():
            continue
        df = probe_encoder(cfg, n, hp, subsets)
        df.to_csv(cache, index=False)
        lin = df[df.probe == "linear_svm"].groupby("fraction").accuracy.mean()
        print(f"[probe] {n}: linear-SVM " + " ".join(f"{k:.0%}:{v:.3f}" for k, v in lin.items()))

    out = results_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    diag_file = out / "diagnostics_extras.csv"
    old = pd.read_csv(diag_file) if diag_file.exists() else pd.DataFrame(columns=["encoder"])
    new = [diagnose_encoder(cfg, n) for n in have if n not in set(old.encoder)]
    if new:
        pd.concat([old, pd.DataFrame(new)], ignore_index=True).to_csv(diag_file, index=False)


# --------------------------------------------------------------------------- #
# Report: tables and figures
# --------------------------------------------------------------------------- #

def _load_all_probes(cfg: dict) -> pd.DataFrame:
    """Main probes (probes_raw.csv) + every cached per-encoder probe file of the extras."""
    res = Path(cfg["paths"]["results"])
    frames = [pd.read_csv(res / "probes_raw.csv")]
    main = set(frames[0].encoder)
    for extra in EXTRAS:
        if extra not in (cfg.get("extras") or {}):
            continue
        for n in extra_encoders(cfg, extra):
            f = res / "probes" / f"{n}.csv"
            if f.exists() and n not in main:
                frames.append(pd.read_csv(f)); main.add(n)
    df = pd.concat(frames, ignore_index=True)
    df["tag"] = df["tag"].fillna("").astype(str)
    df["group"] = df.apply(group_of, axis=1)
    return df


def _cell(m, s):
    return f"{m:.4f} ± {s:.4f}"


def _wide(summ: pd.DataFrame, groups: list[str], probe: str) -> pd.DataFrame:
    s = summ[(summ.probe == probe) & summ.group.isin(groups)].copy()
    s["acc"] = [_cell(m, sd) for m, sd in zip(s["mean"], s["std"])]
    w = s.pivot_table(index=["group", "params", "n_seeds", "n"], columns="fraction",
                      values="acc", aggfunc="first").reset_index()
    w["group"] = pd.Categorical(w["group"], [g for g in groups if g in set(w.group)], ordered=True)
    return w.sort_values("group")


def gap_between(summ: pd.DataFrame, ga: str, gb: str) -> pd.DataFrame:
    """mean(ga) - mean(gb) per (fraction, probe); conclusive if |gap| > sqrt(std_a²+std_b²).
    With no spread at all (two single deterministic runs, e.g. the two teachers at 100 %)
    there is nothing to compare against, so `conclusive` is left empty."""
    a = summ[summ.group == ga].set_index(["fraction", "probe"])
    b = summ[summ.group == gb].set_index(["fraction", "probe"])
    idx = a.index.intersection(b.index)
    rows = []
    for k in sorted(idx):
        ra, rb = a.loc[k], b.loc[k]
        spread = float(np.hypot(ra["std"], rb["std"]))
        gap = float(ra["mean"] - rb["mean"])
        rows.append({"a": ga, "b": gb, "fraction": k[0], "probe": k[1],
                     "mean_a": ra["mean"], "std_a": ra["std"], "mean_b": rb["mean"],
                     "std_b": rb["std"], "gap": gap, "spread": spread,
                     "conclusive": (abs(gap) > spread) if spread > 1e-9 else None})
    return pd.DataFrame(rows)


def _diag_table(cfg: dict, groups: list[str]) -> pd.DataFrame | None:
    res = Path(cfg["paths"]["results"])
    frames = [pd.read_csv(p) for p in (res / "diagnostics.csv", results_dir(cfg) / "diagnostics_extras.csv")
              if p.exists()]
    if not frames:
        return None
    dg = pd.concat(frames, ignore_index=True).drop_duplicates("encoder")
    dg["tag"] = dg["tag"].fillna("").astype(str)
    dg["group"] = dg.apply(group_of, axis=1)
    dg = dg[dg.group.isin(groups)]
    agg = dg.groupby("group")[["kmeans_nmi", "kmeans_ari", "emb_std_x_sqrt_d", "effective_rank"]] \
            .agg(["mean", "std"])
    agg.columns = [" ".join(c) for c in agg.columns]
    agg = agg.reindex([g for g in groups if g in agg.index]).reset_index()
    return agg


def _costs(cfg: dict, names: list[str]) -> pd.DataFrame:
    c = run_costs(cfg, names)
    if c.empty:
        return c
    c["group"] = c.apply(group_of, axis=1)
    return c.groupby("group").agg(gpu_hours=("gpu_hours", "mean"),
                                  teacher_fwd_gpu_hours=("teacher_forward_gpu_hours", "mean"),
                                  epochs=("epochs", "first"), steps=("steps", "first"),
                                  runs=("name", "count")).reset_index()


# plotting helpers ----------------------------------------------------------- #
from .plots import ROW_COLOR, ROW_LABEL  # noqa: E402  (also applies the shared rcParams)


def _errline(ax, x, g, **kw):
    ax.errorbar(x, g["mean"], yerr=g["std"], capsize=2.5, elinewidth=1, **kw)


def _frac_axis(ax, fr):
    ax.set_xscale("log")
    ax.set_xticks(fr, [f"{f:.0%}" for f in fr])
    ax.minorticks_off()
    ax.set_xlabel("labeled fraction (log scale)")


def _legend_below(fig, axes, ncol=4):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7.5, ncol=ncol)


def _size_order(cfg, sizes):
    from .models import student_spec
    return sorted(sizes, key=lambda s: int(student_spec(cfg, s)["width"]))


# sections -------------------------------------------------------------------- #

def report_sizes(cfg, summ, md, out, fig_dir):
    from .plots import gap_vs_params
    spec = cfg["extras"]["sizes"]
    sizes = _size_order(cfg, list(cfg["students"]) + list(spec["runs"]))
    groups = [f"{r}-{s}" for s in sizes for r in "ABC"] + ["D"]
    present = set(summ.group)
    if not any(f"B-{s}" in present for s in spec["runs"]):
        return
    md += ["## Extra 1 — student size (XS < S < M < L, width only)\n",
           "Linear SVM, mean ± std over seeds × labeled draws:\n",
           to_md(_wide(summ, groups, "linear_svm")), ""]
    s = summ[(summ.tag == "") & summ.row.isin(["B", "C"]) & summ["size"].isin(sizes)]
    g = gaps(s, "C", "B")
    g["size"] = pd.Categorical(g["size"], sizes, ordered=True)
    g = g.sort_values(["probe", "fraction", "size"])
    g.to_csv(out / "sizes_gap_C_minus_B.csv", index=False)
    md += ["C − B gap per size, linear SVM (all probes in `sizes_gap_C_minus_B.csv`):\n",
           to_md(g[g.probe == "linear_svm"].drop(columns=["tag", "probe"])), ""]
    gap_vs_params(cfg, s, fig_dir / "sizes_gap_vs_params.png")

    fr = sorted(summ.fraction.unique())
    fig, axes = plt.subplots(1, len(fr), figsize=(2.7 * len(fr), 3.0), sharey=True)
    lin = summ[summ.probe == "linear_svm"]
    for ax, f in zip(axes, fr):
        for r in "ABC":
            gg = lin[(lin.row == r) & (lin.tag == "") & lin["size"].isin(sizes) & (lin.fraction == f)]
            gg = gg.sort_values("params")
            _errline(ax, gg.params / 1e6, gg, color=ROW_COLOR[r], marker="o", label=ROW_LABEL[r])
        d = lin[(lin.group == "D") & (lin.fraction == f)]
        if len(d):
            ax.axhline(d["mean"].iloc[0], color=ROW_COLOR["D"], ls="--", lw=1.2, label="D teacher (21.7M)")
        ax.set_xscale("log")
        ps = sorted(lin[(lin.row == "B") & (lin.tag == "") & lin["size"].isin(sizes)].params.unique())
        ax.set_xticks([p / 1e6 for p in ps], [f"{p/1e6:.2f}M" for p in ps], fontsize=6.5)
        ax.minorticks_off()
        ax.set_title(f"{f:.0%} labels")
        ax.set_xlabel("student parameters")
    axes[0].set_ylabel("linear SVM test accuracy")
    fig.suptitle(f"Accuracy vs student size — {cfg['dataset']['name']} (sizes {', '.join(sizes)})",
                 fontsize=10, y=1.04)
    _legend_below(fig, axes)
    fig.savefig(fig_dir / "sizes_accuracy_vs_params.png"); plt.close(fig)
    return groups


def report_epochs(cfg, summ, md, out, fig_dir):
    spec = cfg["extras"]["epochs"]
    main_ep = int(cfg["train"].get("main_epochs", cfg["train"]["epochs"]))
    variants = {}
    for label, ov in spec["variants"].items():
        v = apply_overrides(copy.deepcopy(cfg), list(ov))
        variants[run_tag(v)] = int(v["train"]["epochs"])
    variants[""] = main_ep
    sizes = list(spec["runs"])
    present = set(summ.group)
    tags = sorted([t for t in variants if any(f"B-{s}" + (f"-{t}" if t else "") in present for s in sizes)],
                  key=variants.get)
    if len([t for t in tags if t]) == 0:
        return
    groups, gap_rows = [], []
    for s in sizes:
        for t in tags:
            gb, gc = (f"{r}-{s}" + (f"-{t}" if t else "") for r in "BC")
            groups += [gb, gc]
            g = gap_between(summ, gc, gb)
            g.insert(0, "epochs", variants[t]); g.insert(0, "size", s)
            gap_rows.append(g)
    groups += ["D"]
    gtab = pd.concat(gap_rows, ignore_index=True).sort_values(["probe", "fraction", "size", "epochs"])
    gtab.to_csv(out / "epochs_gap_C_minus_B.csv", index=False)
    names = [p["name"] for p in plan(cfg, "epochs")] + \
            [run_name(r, s, sd) for s, seeds in spec["runs"].items() for sd in seeds for r in "BC"]
    cost = _costs(cfg, names)
    md += [f"## Extra 2 — training length ({', '.join(str(variants[t]) for t in tags)} epochs; "
           f"warmup 10 %, same schedule shape for B and C)\n",
           "Linear SVM:\n", to_md(_wide(summ, groups, "linear_svm")), "",
           "C − B gap per training length, linear SVM (all probes in `epochs_gap_C_minus_B.csv`):\n",
           to_md(gtab[gtab.probe == "linear_svm"].drop(columns=["a", "b", "probe"])), "",
           "Training cost per run (mean over seeds):\n", to_md(cost), ""]

    lin = summ[summ.probe == "linear_svm"]
    fr = sorted(lin.fraction.unique())
    for s in sizes:
        fig, axes = plt.subplots(1, len(fr) + 1, figsize=(3.0 * (len(fr) + 1), 3.2), layout="constrained")
        for ax, f in zip(axes, fr):
            for r in "BC":
                pts = []
                for t in tags:
                    v = lin[(lin.group == f"{r}-{s}" + (f"-{t}" if t else "")) & (lin.fraction == f)]
                    if len(v):
                        pts.append((variants[t], v["mean"].iloc[0], v["std"].iloc[0]))
                if pts:
                    e, m, sd = map(np.array, zip(*pts))
                    ax.errorbar(e, m, yerr=sd, color=ROW_COLOR[r], marker="o", capsize=2.5,
                                elinewidth=1, label=f"{ROW_LABEL[r]}, {s}")
            d = lin[(lin.group == "D") & (lin.fraction == f)]
            if len(d):
                ax.axhline(d["mean"].iloc[0], color=ROW_COLOR["D"], ls="--", lw=1.2, label="D teacher")
            ax.set_xticks([variants[t] for t in tags])
            ax.set_xlabel("training epochs"); ax.set_title(f"{f:.0%} labels")
        axes[0].set_ylabel("linear SVM test accuracy")
        # last panel: accuracy at 100 % labels vs measured GPU-hours per training
        ax = axes[-1]
        for r in "BC":
            pts = []
            for t in tags:
                grp = f"{r}-{s}" + (f"-{t}" if t else "")
                v = lin[(lin.group == grp) & (lin.fraction == max(fr))]
                c = cost[cost.group == grp]
                if len(v) and len(c):
                    pts.append((c.gpu_hours.iloc[0], v["mean"].iloc[0], variants[t]))
            if pts:
                h, m, e = zip(*pts)
                ax.plot(h, m, color=ROW_COLOR[r], marker="o")
                for hh, mm, ee in pts:
                    ax.annotate(f"{ee} ep", (hh, mm), textcoords="offset points", xytext=(4, -9), fontsize=6.5,
                                color=ROW_COLOR[r])
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlabel("GPU-hours per training (measured)")
        ax.set_title(f"{max(fr):.0%} labels vs cost")
        fig.suptitle(f"Training length — {cfg['dataset']['name']}, student {s} (mean ± std)", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", fontsize=7.5, ncol=4)
        fig.savefig(fig_dir / f"epochs_{s}.png"); plt.close(fig)
    return groups


def _variant_panels(cfg, summ, sizes, lines, title, path):
    """One panel per student size: label-efficiency curves of the given lines.
    lines: list of (group pattern with {s}, label, colour, linestyle, marker, filled)."""
    lin = summ[summ.probe == "linear_svm"]
    fr = sorted(lin.fraction.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.6 * len(sizes), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sizes):
        for pat, label, color, ls, mk, filled in lines:
            g = lin[lin.group == pat.format(s=s)].sort_values("fraction")
            if g.empty:
                continue
            _errline(ax, g.fraction, g, color=color, ls=ls, marker=mk,
                     markerfacecolor=color if filled else "white", markersize=6, label=label)
        _frac_axis(ax, fr)
        ax.set_title(f"student {s}")
    axes[0].set_ylabel("linear SVM test accuracy")
    fig.suptitle(title, fontsize=10, y=1.02)
    _legend_below(fig, axes, ncol=5)
    fig.savefig(path); plt.close(fig)


def report_patch(cfg, summ, md, out, fig_dir):
    spec = cfg["extras"]["patch"]
    sizes = _size_order(cfg, list(spec["runs"]))
    present = set(summ.group)
    if not any(f"C-{s}-patch" in present for s in sizes):
        return
    groups = [g for s in sizes for g in (f"B-{s}", f"C-{s}", f"C-{s}-patch")] + ["D"]
    rows = []
    for s in sizes:
        for gb in (f"C-{s}", f"B-{s}"):
            g = gap_between(summ, f"C-{s}-patch", gb)
            g.insert(0, "size", s)
            rows.append(g)
    gtab = pd.concat(rows, ignore_index=True).sort_values(["probe", "b", "fraction"])
    gtab.to_csv(out / "patch_gaps.csv", index=False)
    names = [p["name"] for p in plan(cfg, "patch")] + \
            [run_name("C", s, sd) for s, seeds in spec["runs"].items() for sd in seeds]
    md += ["## Extra 3 — distilling the patch tokens too (C-*-patch: cos(CLS) + "
           f"{cfg['distill'].get('patch_weight', 1.0)} × mean cos(patch), teacher grid 14×14 → 6×6)\n",
           "Linear SVM:\n", to_md(_wide(summ, groups, "linear_svm")), "",
           "Gaps of C-patch against C (CLS only) and against B, linear SVM (all probes in `patch_gaps.csv`):\n",
           to_md(gtab[gtab.probe == "linear_svm"].drop(columns=["probe"])), "",
           "Training cost per run:\n", to_md(_costs(cfg, names)), ""]
    _variant_panels(cfg, summ, sizes, [
        ("B-{s}", ROW_LABEL["B"], ROW_COLOR["B"], "-", "o", True),
        ("C-{s}", "C distilled (CLS)", ROW_COLOR["C"], "-", "o", True),
        ("C-{s}-patch", "C distilled (CLS + patch tokens)", ROW_COLOR["C"], "--", "D", False),
        ("D", ROW_LABEL["D"], ROW_COLOR["D"], "-", "*", True)],
        f"Patch-token distillation — {cfg['dataset']['name']} (mean ± std)", fig_dir / "patch_comparison.png")
    return groups


def report_mae(cfg, summ, md, out, fig_dir):
    spec = cfg["extras"]["mae"]
    sizes = _size_order(cfg, list(spec["runs"]))
    present = set(summ.group)
    if "D-mae" not in present:
        return
    t_main, t_mae = cfg["teacher"], cfg["extra_teachers"]["mae"]
    groups = ["D", "D-mae"] + [g for s in sizes for g in (f"A-{s}", f"B-{s}", f"C-{s}", f"C-{s}-mae")]
    md += [f"## Extra 4 — second teacher: `{t_mae['name']}` (MAE, reconstruction) vs "
           f"`{t_main['name']}` (DINO, joint embedding)\n",
           "Linear SVM:\n", to_md(_wide(summ, groups, "linear_svm")), ""]
    rows = []
    for s in sizes:
        for ga, gb in ((f"C-{s}-mae", f"B-{s}"), (f"C-{s}-mae", f"C-{s}"), (f"C-{s}-mae", "D-mae"),
                       (f"C-{s}", "D")):
            g = gap_between(summ, ga, gb)
            if len(g):
                g.insert(0, "size", s)
                rows.append(g)
    rows.append(gap_between(summ, "D-mae", "D").assign(size="T"))
    gtab = pd.concat(rows, ignore_index=True).sort_values(["probe", "a", "b", "fraction"])
    gtab.to_csv(out / "mae_gaps.csv", index=False)
    md += ["Gaps (C-mae vs B, vs C with DINO, vs its own teacher; and D-mae vs D):\n",
           to_md(gtab[gtab.probe == "linear_svm"]), "",
           "(all probes in `mae_gaps.csv`)\n"]
    # retention and cost
    lin = summ[summ.probe == "linear_svm"].set_index(["group", "fraction"])["mean"]
    names = [p["name"] for p in plan(cfg, "mae")] + \
            [run_name(r, s, sd) for s, seeds in spec["runs"].items() for sd in seeds for r in "BC"]
    cost = _costs(cfg, names).set_index("group")
    rows = []
    for s in sizes:
        for f in sorted(summ.fraction.unique()):
            a = lin.get((f"A-{s}", f), np.nan)
            r = {"size": s, "fraction": f}
            for grp, pre, d in ((f"B-{s}", 0.0, None), (f"C-{s}", t_main.get("pretrain_gpu_hours"), "D"),
                                (f"C-{s}-mae", t_mae.get("pretrain_gpu_hours"), "D-mae")):
                h = cost["gpu_hours"].get(grp, np.nan)
                gain = lin.get((grp, f), np.nan) - a
                key = grp.replace(f"-{s}", "")
                r[f"{key}_gain_over_A"] = gain
                r[f"{key}_gain_per_gpu_h"] = gain / h
                if d:
                    r[f"{key}_retention_vs_{d}"] = lin.get((grp, f), np.nan) / lin.get((d, f), np.nan)
                    r[f"{key}_gain_per_gpu_h_incl_pretrain"] = gain / (h + pre) if pre else np.nan
            rows.append(r)
    md += ["Gain over A per GPU-hour and retention of the teacher (linear SVM). "
           f"Pretraining GPU-hours: DINO {t_main.get('pretrain_gpu_hours')}, "
           f"MAE {t_mae.get('pretrain_gpu_hours')} (estimates, see config):\n",
           to_md(pd.DataFrame(rows)), "", "Training cost per run:\n", to_md(cost.reset_index()), ""]
    _variant_panels(cfg, summ, sizes, [
        ("B-{s}", ROW_LABEL["B"], ROW_COLOR["B"], "-", "o", True),
        ("C-{s}", "C distilled from DINO", ROW_COLOR["C"], "-", "o", True),
        ("C-{s}-mae", "C distilled from MAE", ROW_COLOR["C"], "--", "D", False),
        ("D", "D teacher DINO ViT-S/16", ROW_COLOR["D"], "-", "*", True),
        ("D-mae", "D teacher MAE ViT-B/16", ROW_COLOR["D"], "--", "*", False)],
        f"Second teacher — {cfg['dataset']['name']} (mean ± std)", fig_dir / "mae_comparison.png")
    return groups


def report(cfg: dict) -> None:
    out = results_dir(cfg)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw = _load_all_probes(cfg)
    summ = summarize(raw)
    summ.to_csv(out / "table_summary_extras.csv", index=False)
    md = [f"# Extra experiments — {cfg['dataset']['name']}\n",
          "Same probes, labeled subsets, frozen SVM hyper-parameters and preprocessing as the main "
          "study; every extra changes one setting. Spread = seeds × labeled draws; a gap is "
          "*conclusive* only if |gap| > sqrt(std_a² + std_b²).\n"]
    prof = out / "model_profile_extras.csv"
    if prof.exists():
        md += ["## Encoders (parameters, FLOPs, GPU latency)\n",
               to_md(pd.read_csv(prof).drop(columns=["device", "threads"], errors="ignore")), ""]
    all_groups = []
    for fn in (report_sizes, report_epochs, report_patch, report_mae):
        if fn.__name__.split("_")[1] in (cfg.get("extras") or {}):
            all_groups += fn(cfg, summ, md, out, fig_dir) or []
    diag = _diag_table(cfg, list(dict.fromkeys(all_groups)))
    if diag is not None and len(diag):
        md += ["## Unsupervised diagnostics (test split) of the groups above\n", to_md(diag), ""]
    (out / "tables_extras.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"saved {out / 'tables_extras.md'}; figures: {sorted(p.name for p in fig_dir.glob('*.png'))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "evaluate", "report"])
    add_config_args(p)
    p.add_argument("--extra", choices=EXTRAS)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    if a.command == "plan":
        for r in plan(cfg, a.extra):  # ROW SIZE SEED [OVERRIDES...] for run_extras.sh
            print(r["row"], r["size"], r["seed"], *r["overrides"])
    elif a.command == "evaluate":
        evaluate(cfg, a.extra)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
