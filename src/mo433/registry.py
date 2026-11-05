"""Which encoders the study contains, derived from the config only."""
from __future__ import annotations

from .utils import run_name


def ablation_tags(cfg: dict) -> list[str]:
    """Tags of the non-default ablation settings (the default setting has tag "")."""
    ab = cfg.get("ablation") or {}
    if ab.get("name") != "data_frac":
        return []
    return [f"data{int(round(float(v) * 100))}" for v in ab["values"] if float(v) != 1.0]


def trained_runs(cfg: dict, include_ablation: bool = True) -> list[tuple[str, str, int, str]]:
    """(row, size, seed, tag) for every training of rows B and C."""
    tags = [""] + (ablation_tags(cfg) if include_ablation else [])
    out = []
    for tag in tags:
        for size, seeds in cfg["seeds"].items():
            for seed in seeds:
                for row in ("B", "C"):
                    out.append((row, size, int(seed), tag))
    return out


def all_encoders(cfg: dict, include_ablation: bool = True) -> list[str]:
    names = [run_name("A", size, int(s)) for size, seeds in cfg["seeds"].items() for s in seeds]
    names += [run_name(r, sz, s, t) for r, sz, s, t in trained_runs(cfg, include_ablation)]
    names.append("D")
    return names


def main():
    """Prints one line per training: ROW SIZE SEED DATA_FRAC (used by run_all.sh)."""
    import argparse
    from .config import add_config_args, load_config
    p = argparse.ArgumentParser()
    add_config_args(p)
    p.add_argument("--main-only", action="store_true")
    p.add_argument("--ablation-only", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    for row, size, seed, tag in trained_runs(cfg, include_ablation=not a.main_only):
        if a.ablation_only and not tag:
            continue
        frac = 1.0 if not tag else int(tag[4:]) / 100
        print(row, size, seed, frac)


if __name__ == "__main__":
    main()
