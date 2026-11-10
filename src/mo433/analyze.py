"""Aggregates probes, diagnostics, model profile and training costs into the result
tables (CSV + one Markdown file, results/<ds>/tables.md).

Spread: for rows A/B/C every (seed, labeled draw) pair is one sample; for D (fixed
checkpoint) only the draws vary.  A C-vs-B gap is called *conclusive* only if
|gap| > sqrt(std_B^2 + std_C^2) (differences below the spread are inconclusive).

  python -m mo433.analyze --config configs/stl10.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import add_config_args, load_config


def group_of(row) -> str:
    tag = row.get("tag")
    tag = "" if (tag is None or (isinstance(tag, float) and np.isnan(tag))) else str(tag)
    if row["row"] == "D":
        return "D" + (f"-{tag}" if tag else "")  # D-mae: the extra teacher
    return f"{row['row']}-{row['size']}" + (f"-{tag}" if tag else "")


def to_md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_raw(cfg) -> pd.DataFrame:
    df = pd.read_csv(Path(cfg["paths"]["results"]) / "probes_raw.csv")
    df["tag"] = df["tag"].fillna("").astype(str)
    df["group"] = df.apply(group_of, axis=1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["group", "row", "size", "tag", "fraction", "probe"])
    out = g.accuracy.agg(mean="mean", std=lambda s: s.std(ddof=1) if len(s) > 1 else 0.0,
                         n="count").reset_index()
    out["n_seeds"] = g.seed.nunique().values
    out["params"] = g.params.first().values
    out["feat_dim"] = g.feat_dim.first().values
    return out


def gaps(summary: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """mean(a) - mean(b) per (size, tag, fraction, probe)."""
    rows = []
    s = summary[summary.row.isin([a, b])]
    for (size, tag, frac, probe), g in s.groupby(["size", "tag", "fraction", "probe"]):
        if set(g.row) != {a, b}:
            continue
        ra, rb = g[g.row == a].iloc[0], g[g.row == b].iloc[0]
        spread = float(np.hypot(ra["std"], rb["std"]))
        gap = ra["mean"] - rb["mean"]
        rows.append({"size": size, "tag": tag or "default", "fraction": frac, "probe": probe,
                     "params": ra["params"], f"mean_{a}": ra["mean"], f"std_{a}": ra["std"],
                     f"mean_{b}": rb["mean"], f"std_{b}": rb["std"], "gap": gap, "spread": spread,
                     "conclusive": abs(gap) > spread})
    return pd.DataFrame(rows)


def run_costs(cfg, names=None) -> pd.DataFrame:
    """Training costs of the given runs (default: the main study, i.e. without the
    extra experiments, which share the runs/ directory)."""
    from .registry import all_encoders
    keep = set(all_encoders(cfg) if names is None else names)
    rows = []
    for p in sorted(Path(cfg["paths"]["runs"]).glob("*/summary.json")):
        if p.parent.name not in keep:
            continue
        s = json.loads(p.read_text())
        rows.append({k: s.get(k) for k in ("name", "row", "size", "seed", "tag", "objective",
                                           "student_params", "n_unlabeled", "epochs", "steps",
                                           "gpu_hours", "teacher_forward_gpu_hours",
                                           "final_loss", "final_feat_std", "device")})
    df = pd.DataFrame(rows)
    if len(df):
        df["tag"] = df["tag"].fillna("").astype(str)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    res = Path(cfg["paths"]["results"])
    md = [f"# Results — {cfg['dataset']['name']}\n",
          f"Teacher: `{cfg['teacher']['name']}`; row B objective: VICReg; "
          f"unlabeled subset: {cfg['dataset']['n_unlabeled']} images; epochs: {cfg['train']['epochs']}; "
          f"batch: {cfg['train']['batch_size']}.\n"]

    raw = load_raw(cfg)
    summ = summarize(raw)
    summ.to_csv(res / "table_summary.csv", index=False)

    prof_path = res / "model_profile.csv"
    if prof_path.exists():
        prof = pd.read_csv(prof_path)
        md += ["## Encoders (parameters, FLOPs, latency)\n", to_md(prof.drop(columns=["device", "threads"], errors="ignore")),
               f"\nDevice: {prof.device.iloc[0]}; precision fp32.\n"]

    main_tab = summ[summ.tag == ""].copy()
    main_tab["acc"] = main_tab.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    wide = main_tab.pivot_table(index=["probe", "group", "params", "n"], columns="fraction",
                                values="acc", aggfunc="first").reset_index()
    md += ["## Main table: accuracy (mean ± std over seeds × labeled draws)\n", to_md(wide), ""]

    # individual runs (needed for the 2-seed large student)
    per_seed = (raw[(raw.tag == "") & raw.row.isin(["B", "C"]) & (raw.probe == "linear_svm")]
                .groupby(["group", "seed", "fraction"]).accuracy.mean().unstack("fraction").reset_index())
    md += ["## Individual runs (linear SVM, mean over the 3 draws)\n", to_md(per_seed), ""]

    gcb = gaps(summ, "C", "B")
    gcb.to_csv(res / "gap_C_minus_B.csv", index=False)
    md += ["## C − B gap (spread = sqrt(std_B² + std_C²))\n",
           to_md(gcb[gcb.tag == "default"].drop(columns=["tag"])), ""]
    for x, y in (("B", "A"), ("C", "A")):
        gg = gaps(summ, x, y)
        gg.to_csv(res / f"gap_{x}_minus_{y}.csv", index=False)

    # C vs D retention
    d = summ[summ.row == "D"].set_index(["fraction", "probe"])["mean"]
    cd = summ[(summ.row == "C") & (summ.tag == "")].copy()
    if len(d):
        cd["teacher_mean"] = [d.get((f, pr), np.nan) for f, pr in zip(cd.fraction, cd.probe)]
        cd["retention_C_over_D"] = cd["mean"] / cd["teacher_mean"]
        md += ["## How much of the teacher survives (C / D)\n",
               to_md(cd[["group", "fraction", "probe", "mean", "teacher_mean", "retention_C_over_D"]]), ""]

    # ablation grid (data fraction x student size), C-B gap
    abl = gcb.copy()
    if abl.tag.nunique() > 1:
        grid = abl[abl.probe == "linear_svm"].pivot_table(
            index=["fraction", "tag"], columns="size", values="gap").reset_index()
        md += ["## Ablation grid: C − B gap, linear SVM (rows: label fraction × unlabeled-data setting)\n",
               to_md(grid), ""]

    # costs
    costs = run_costs(cfg)
    if len(costs):
        costs.to_csv(res / "training_costs.csv", index=False)
        cagg = costs.groupby(["row", "size", "tag"]).agg(
            gpu_hours=("gpu_hours", "mean"), teacher_fwd_gpu_hours=("teacher_forward_gpu_hours", "mean"),
            runs=("name", "count")).reset_index()
        md += ["## Training cost per run (mean over seeds)\n", to_md(cagg),
               f"\nTotal measured GPU-hours (all trainings): {costs.gpu_hours.sum():.2f}; "
               f"device: {costs.device.iloc[0]}\n"]
        pre = cfg["teacher"].get("pretrain_gpu_hours")
        lin = summ[(summ.probe == "linear_svm") & (summ.tag == "")]
        rows = []
        for size in cfg["students"]:
            for frac in sorted(lin.fraction.unique()):
                def acc(r):
                    v = lin[(lin.row == r) & (lin["size"] == size) & (lin.fraction == frac)]["mean"]
                    return float(v.iloc[0]) if len(v) else np.nan
                def hrs(r):
                    v = cagg[(cagg.row == r) & (cagg["size"] == size) & (cagg.tag == "")]["gpu_hours"]
                    return float(v.iloc[0]) if len(v) else np.nan
                gain_b, gain_c = acc("B") - acc("A"), acc("C") - acc("A")
                rows.append({"size": size, "fraction": frac,
                             "B_gain_over_A": gain_b, "C_gain_over_A": gain_c,
                             "B_gpu_h": hrs("B"), "C_gpu_h": hrs("C"),
                             "B_gain_per_gpu_h": gain_b / hrs("B"),
                             "C_gain_per_gpu_h_excl_pretrain": gain_c / hrs("C"),
                             "C_gain_per_gpu_h_incl_pretrain":
                                 gain_c / (hrs("C") + pre) if pre else np.nan})
        worth = pd.DataFrame(rows)
        worth.to_csv(res / "worth_it.csv", index=False)
        md += ["## Is the detour worth it? accuracy gained over A per GPU-hour (linear SVM)\n",
               to_md(worth),
               "\nTeacher pretraining GPU-hours: " + (f"{pre}" if pre else
               "**not set** (fill `teacher.pretrain_gpu_hours` in the config from the DINO paper)") + "\n"]

    diag_path = res / "diagnostics.csv"
    if diag_path.exists():
        dg = pd.read_csv(diag_path)
        dg["tag"] = dg["tag"].fillna("").astype(str)
        dg["group"] = dg.apply(group_of, axis=1)
        dagg = dg.groupby("group")[["kmeans_nmi", "kmeans_ari", "emb_std_x_sqrt_d", "effective_rank"]] \
                 .agg(["mean", "std"]).reset_index()
        dagg.columns = [" ".join(c).strip() for c in dagg.columns]
        dagg.to_csv(res / "table_diagnostics.csv", index=False)
        md += ["## Unsupervised diagnostics (test split): k-means NMI/ARI, embedding spread\n",
               to_md(dagg), ""]

    (res / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nsaved {res / 'tables.md'}")


if __name__ == "__main__":
    main()
