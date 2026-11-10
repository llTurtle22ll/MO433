"""Parameters, FLOPs and inference latency of every encoder architecture
(student sizes, the teacher, and timm resnet18 as an outside reference point).

Latency: fixed device, fp32, eval mode, batch `eval.latency_batch` and batch 1,
after `latency_warmup` warm-up iterations, averaged over `latency_iters` batches.

  python -m mo433.profile_models --config configs/stl10.yaml
  # extra sizes / teachers, and CPU latency with a fixed number of threads:
  python -m mo433.profile_models --config configs/stl10.yaml --extras --out results/stl10/extras/model_profile_extras.csv
  python -m mo433.profile_models --config configs/stl10.yaml --device cpu --threads 1 --extras \
      --set eval.latency_batch=64 eval.latency_iters=10 --out results/stl10/report/model_profile_cpu_t1.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from .config import add_config_args, load_config
from .models import build_student, build_teacher, count_params
from .utils import device_description, get_device, sync


def flops_per_image(model, res: int, device) -> int:
    x = torch.randn(1, 3, res, res, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return int(fc.get_total_flops())  # FLOPs (= 2 x multiply-accumulates)


@torch.no_grad()
def latency_ms(model, res: int, batch: int, device, warmup: int, iters: int) -> float:
    x = torch.randn(batch, 3, res, res, device=device)
    for _ in range(warmup):
        model(x)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    sync(device)
    return (time.perf_counter() - t0) / iters * 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--no-teacher", action="store_true")
    p.add_argument("--extras", action="store_true",
                   help="also the extra student sizes and extra teachers")
    p.add_argument("--device", default=None, help="cpu / cuda (default: best available)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--out", default=None, help="output CSV (default: <results>/model_profile.csv)")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    device = torch.device(a.device) if a.device else get_device()
    if a.threads:
        torch.set_num_threads(a.threads)
    ev = cfg["eval"]
    s_res = int(cfg["dataset"]["resolution"])
    sizes = list(cfg["students"]) + (list(cfg.get("extra_students") or {}) if a.extras else [])
    from .models import student_spec
    sizes.sort(key=lambda s: int(student_spec(cfg, s)["width"]))
    models = [(f"student-{s}", build_student(cfg, s, seed=0), s_res) for s in sizes]
    import timm
    models.append(("resnet18 (timm, reference)",
                   timm.create_model("resnet18", pretrained=False, num_classes=0), s_res))
    if not a.no_teacher:
        keys = [""] + (list(cfg.get("extra_teachers") or {}) if a.extras else [])
        for key in keys:
            t = build_teacher(cfg, key=key)
            models.append((f"teacher {t.name}", t, t.resolution))

    rows = []
    for name, m, res in models:
        m = m.eval().to(device)
        bs = int(ev["latency_batch"])
        lat_b = latency_ms(m, res, bs, device, int(ev["latency_warmup"]), int(ev["latency_iters"]))
        lat_1 = latency_ms(m, res, 1, device, int(ev["latency_warmup"]), int(ev["latency_iters"]))
        rows.append({"model": name, "params_M": count_params(m) / 1e6,
                     "feat_dim": m.num_features, "input_res": res,
                     "GFLOPs_per_img": flops_per_image(m, res, device) / 1e9,
                     f"latency_ms_batch{bs}": lat_b, "latency_ms_per_img_batched": lat_b / bs,
                     "latency_ms_batch1": lat_1, "device": device_description(device),
                     "threads": torch.get_num_threads() if device.type == "cpu" else None,
                     "precision": "fp32"})
        print(rows[-1])
        del m
    df = pd.DataFrame(rows)
    out = Path(a.out) if a.out else Path(cfg["paths"]["results"]) / "model_profile.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.drop(columns=["device"]).to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
