"""LaTeX (booktabs) versions of the result tables, for the report. Each file is a bare
`tabular` (no caption: the report author writes captions), generated from the CSVs
written by analyze / extras / compare, so the numbers can never drift from the results.

  python -m mo433.latex_tables --config configs/stl10.yaml        # -> report/tables/stl10_*.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import add_config_args, load_config

PROBE = {"knn": "k-NN", "linear_svm": "SVM linear", "rbf_svm": "SVM RBF"}
FRACS = [0.01, 0.1, 0.5, 1.0]
SIZES = ["XS", "S", "M", "L"]


def esc(x) -> str:
    return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def tabular(header: list[str], rows: list[list[str]], align: str, midrules: list[int] = ()) -> str:
    out = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            out.append(r"\midrule")
        out.append(" & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def pm(m, s, d=3) -> str:
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def frac_header():
    return [f"{int(f * 100)}\\%" for f in FRACS]


def _group_order(g: str):
    sizes = ["XS", "S", "M", "L"]
    parts = g.split("-")
    size = parts[1] if len(parts) > 1 and parts[0] != "D" else "T"
    return ("ABCD".index(g[0]), sizes.index(size) if size in sizes else 9, g)


def acc_table(summ: pd.DataFrame, groups: list[str], probes=("linear_svm",)) -> str:
    rows, rules = [], []
    for p in probes:
        if rows:
            rules.append(len(rows))
        for g in groups:
            s = summ[(summ.group == g) & (summ.probe == p)].set_index("fraction")
            if s.empty:
                continue
            params = s["params"].iloc[0]
            cells = [pm(s.loc[f, "mean"], s.loc[f, "std"]) if f in s.index else "--" for f in FRACS]
            rows.append([PROBE[p], esc(g), f"{params / 1e6:.2f}M"] + cells)
    return tabular(["Sonda", "Encoder", "Parâm."] + frac_header(), rows, "llr" + "c" * len(FRACS), rules)


def gap_table(g: pd.DataFrame, key_cols: list[str], key_names: list[str]) -> str:
    """Gap ± spread per fraction; * marks a conclusive gap (|gap| > spread)."""
    rows, rules, last = [], [], None
    for keys, gg in g.groupby(key_cols, sort=False, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        if last is not None and keys[0] != last:
            rules.append(len(rows))
        last = keys[0]
        gg = gg.set_index("fraction")
        cells = []
        for f in FRACS:
            if f not in gg.index:
                cells.append("--"); continue
            r = gg.loc[f]
            star = "$^{*}$" if r["conclusive"] in (True, "True") else ""
            cells.append(f"{r['gap']:+.3f} $\\pm$ {r['spread']:.3f}{star}")
        rows.append([esc(PROBE.get(k, k)) for k in keys] + cells)
    return tabular(key_names + frac_header(), rows, "l" * len(key_names) + "c" * len(FRACS), rules)


def write(out: Path, name: str, text: str):
    (out / f"{name}.tex").write_text(text)
    print(f"[latex] {out / name}.tex")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--out", default="report/tables")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    ds = cfg["dataset"]["name"]
    res = Path(cfg["paths"]["results"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = f"{ds}_"

    # encoder profile (+ CPU latency, if measured)
    prof = pd.read_csv(res / "model_profile.csv")
    extra_prof = res / "extras" / "model_profile_extras.csv"
    if extra_prof.exists():
        prof = pd.read_csv(extra_prof)
    cpu = {}
    for f in sorted((res / "report").glob("model_profile_cpu_t*.csv")):
        c = pd.read_csv(f)
        for _, r in c.iterrows():
            cpu.setdefault(r["model"], {})[int(r["threads"])] = r["latency_ms_batch1"]
    threads = sorted({t for v in cpu.values() for t in v})
    bcol = [c for c in prof.columns if c.startswith("latency_ms_batch") and c != "latency_ms_batch1"][0]
    rows = []
    for _, r in prof.iterrows():
        rows.append([esc(r["model"]), f"{r['params_M']:.2f}", str(int(r["feat_dim"])), str(int(r["input_res"])),
                     f"{r['GFLOPs_per_img']:.2f}", f"{r['latency_ms_batch1']:.2f}",
                     f"{r['latency_ms_per_img_batched']:.3f}"] +
                    [f"{cpu.get(r['model'], {}).get(t, np.nan):.1f}" for t in threads])
    write(out, pre + "profile", tabular(
        ["Modelo", "Parâm. (M)", "Dim.", "Res.", "GFLOPs", "GPU b=1 (ms)",
         f"GPU/img b={bcol.replace('latency_ms_batch', '')} (ms)"] +
        [f"CPU {t}t b=1 (ms)" for t in threads], rows, "lrrrrrr" + "r" * len(threads)))

    # main accuracy table (all probes) and gaps
    summ = pd.read_csv(res / "table_summary.csv")
    summ["tag"] = summ["tag"].fillna("").astype(str)
    main = summ[summ.tag == ""]
    groups = sorted(main.group.unique(), key=_group_order)
    write(out, pre + "main", acc_table(main, groups, ("linear_svm", "knn", "rbf_svm")))

    gap = pd.read_csv(res / "gap_C_minus_B.csv")
    gd = gap[gap.tag == "default"].copy()
    gd["probe"] = pd.Categorical(gd.probe, list(PROBE), ordered=True)
    gd["size"] = pd.Categorical(gd["size"], SIZES, ordered=True)
    write(out, pre + "gap", gap_table(gd.sort_values(["probe", "size"]), ["probe", "size"], ["Sonda", "Aluno"]))
    ga = gap[gap.probe == "linear_svm"].copy()
    ga["size"] = pd.Categorical(ga["size"], SIZES, ordered=True)
    ga["dados"] = ga.tag.map(lambda t: "100%" if t == "default" else t.replace("data", "") + "%")
    write(out, pre + "ablation", gap_table(ga.sort_values(["size", "dados"]), ["size", "dados"],
                                           ["Aluno", "Não rotul."]))

    # individual runs (the spec asks for them for the 2-seed large student; S shown too)
    raw = pd.read_csv(res / "probes_raw.csv")
    raw["tag"] = raw["tag"].fillna("").astype(str)
    ind = (raw[(raw.tag == "") & raw.row.isin(["B", "C"]) & (raw.probe == "linear_svm")]
           .groupby(["row", "size", "seed", "fraction"]).accuracy.mean().unstack("fraction").reset_index())
    ind["size"] = pd.Categorical(ind["size"], SIZES, ordered=True)
    ind = ind.sort_values(["size", "row", "seed"])
    rows, rules, last = [], [], None
    for _, r in ind.iterrows():
        if last is not None and r["size"] != last:
            rules.append(len(rows))
        last = r["size"]
        rows.append([f"{r['row']}-{r['size']}", str(int(r["seed"]))] +
                    [f"{r[f]:.3f}" if f in ind.columns else "--" for f in FRACS])
    write(out, pre + "runs", tabular(["Encoder", "Semente"] + frac_header(), rows, "lc" + "c" * len(FRACS), rules))

    w = pd.read_csv(res / "worth_it.csv")
    rows = [[r["size"], f"{int(r['fraction'] * 100)}\\%", f"{r['B_gain_over_A']:.3f}", f"{r['C_gain_over_A']:.3f}",
             f"{r['B_gpu_h']:.2f}", f"{r['C_gpu_h']:.2f}", f"{r['B_gain_per_gpu_h']:.3f}",
             f"{r['C_gain_per_gpu_h_excl_pretrain']:.3f}", f"{r['C_gain_per_gpu_h_incl_pretrain']:.2e}"]
            for _, r in w.iterrows()]
    write(out, pre + "worth", tabular(
        ["Aluno", "Rótulos", "Ganho B", "Ganho C", "GPU-h B", "GPU-h C", "B/GPU-h", "C/GPU-h",
         "C/GPU-h c/ pré-treino"], rows, "llrrrrrrr"))

    dg = pd.read_csv(res / "table_diagnostics.csv")
    dg = dg.iloc[sorted(range(len(dg)), key=lambda i: _group_order(dg.group.iloc[i]))]
    rows = [[esc(r["group"]), pm(r["kmeans_nmi mean"], np.nan_to_num(r["kmeans_nmi std"])),
             pm(r["kmeans_ari mean"], np.nan_to_num(r["kmeans_ari std"])),
             pm(r["emb_std_x_sqrt_d mean"], np.nan_to_num(r["emb_std_x_sqrt_d std"])),
             f"{r['effective_rank mean']:.1f}"] for _, r in dg.iterrows()]
    write(out, pre + "diagnostics", tabular(["Encoder", "NMI", "ARI", "std$\\times\\sqrt{d}$", "Posto ef."],
                                            rows, "lcccr"))

    # extras
    ex = res / "extras" / "table_summary_extras.csv"
    if ex.exists():
        se = pd.read_csv(ex)
        se["tag"] = se["tag"].fillna("").astype(str)
        sizes = ["XS", "S", "M", "L"]
        g_sizes = [f"{r}-{s}" for s in sizes for r in "ABC" if f"{r}-{s}" in set(se.group)] + ["D"]
        write(out, pre + "extra_sizes", acc_table(se, g_sizes))
        for name, pat in (("extra_epochs", ("ep",)), ("extra_patch", ("patch",)), ("extra_mae", ("mae",))):
            gs = sorted({g for g in se.group if any(p in g for p in pat)}, key=_group_order)
            if not gs:
                continue
            base = sorted({g.rsplit("-", 1)[0] for g in gs if g != "D-mae"} |
                          ({"D"} if name == "extra_mae" else set()), key=_group_order)
            alls = sorted(set(gs) | set(base) | ({f"B-{g.split('-')[1]}" for g in gs if g[0] == "C"}),
                          key=_group_order)
            write(out, pre + name, acc_table(se, alls))
    rep = res / "report"
    if (rep / "cka_to_teacher_by_group.csv").exists():
        c = pd.read_csv(rep / "cka_to_teacher_by_group.csv")
        cols = [k[:-5] for k in c.columns if k.endswith(" mean")]
        rows = [[esc(r["group"])] + [pm(r[f"{k} mean"], np.nan_to_num(r[f"{k} std"])) for k in cols]
                for _, r in c.iterrows()]
        write(out, pre + "cka", tabular(["Encoder"] + [esc(k.replace("cka_to_", "CKA com ")) for k in cols],
                                        rows, "l" + "c" * len(cols)))
    if (rep / "per_class_accuracy_by_group.csv").exists():
        pc = pd.read_csv(rep / "per_class_accuracy_by_group.csv")
        groups = [g for g in sorted(pc.group.unique(), key=_group_order) if not g.startswith("A")]
        wide = pc.pivot_table(index=["class", "class_name"], columns="group", values="mean").reset_index()
        rows = [[esc(r["class_name"])] + [f"{r[g]:.3f}" for g in groups] for _, r in wide.iterrows()]
        write(out, pre + "per_class", tabular(["Classe"] + [esc(g) for g in groups], rows, "l" + "r" * len(groups)))


if __name__ == "__main__":
    main()
