"""YAML config loading with inheritance (`base:`) and command-line overrides."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads `5e-4` / `1e3` as floats (PyYAML follows YAML 1.1,
    which requires a dot, so plain `yaml.safe_load("5e-4")` returns a string)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                    |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
                    |[-+]?\.(?:inf|Inf|INF)
                    |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."))


def yaml_load(text_or_stream) -> Any:
    return yaml.load(text_or_stream, Loader=_Loader)


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursive merge; a dict with `_replace: true` replaces the base entry instead."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: copy.deepcopy(vv) for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_value(text: str) -> Any:
    # YAML parsing gives ints, floats (including `5e-4`), bools, null and lists for free.
    return yaml_load(text)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml_load(f) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _deep_merge(base, cfg)
    apply_overrides(cfg, overrides or [])
    cfg["_config_path"] = str(path)
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """In place: each item is `key.sub=value` (value parsed as YAML)."""
    for item in overrides:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = parse_value(value)
    return cfg


def add_config_args(parser) -> None:
    parser.add_argument("--config", required=True, help="YAML config (e.g. configs/stl10.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config entries, e.g. --set train.epochs=50")
