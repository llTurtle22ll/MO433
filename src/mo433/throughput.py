"""Throughput measurement (spec Section 3.9, week 2), with the real batch size and
mixed precision: (i) data pipeline with augmentation alone, (ii) one row-B step per
student size, (iii) teacher forward at 224 px, (iv) one row-C step per student size.
Then estimates the time of every training so that subset size / epochs can be fixed.

  python -m mo433.throughput --config configs/stl10.yaml [--steps 20]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import add_config_args, load_config
from .data import TrainStream, load_unlabeled
from .models import build_student, build_teacher
from .registry import trained_runs
from .train import DistillObjective, VICRegObjective
from .utils import device_description, get_device, save_json, sync


def _timeit(fn, steps: int, warmup: int, device) -> float:
    for _ in range(warmup):
        fn()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--backends", nargs="+", default=None, help="augmentation backends to time")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    device = get_device()
    tr = cfg["train"]
    bs = int(tr["batch_size"])
    use_amp = bool(tr.get("amp")) and device.type == "cuda"
    x = load_unlabeled(cfg)
    res = {"device": device_description(device), "batch_size": bs, "amp": use_amp,
           "cpu_threads": torch.get_num_threads()}

    # (i) data pipeline alone (2 views, as in row B)
    for backend in a.backends or [tr["aug_backend"]]:
        c = {**cfg, "train": {**tr, "aug_backend": backend}}
        stream = TrainStream(c, x, 2, device, seed=0)

        def batches():
            while True:  # restart epochs as needed
                yield from stream
        it = batches()
        dt = _timeit(lambda: next(it), a.steps, a.warmup, device)
        res[f"loader_{backend}_img_per_s"] = bs / dt
        print(f"(i) loader [{backend}] 2 views: {bs/dt:.0f} img/s")
        del stream, it

    teacher = build_teacher(cfg).to(device)
    xb = torch.randn(bs, 3, int(cfg["dataset"]["resolution"]), int(cfg["dataset"]["resolution"]),
                     device=device)

    def teacher_fwd():
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            teacher(xb)
    dt = _timeit(teacher_fwd, a.steps, a.warmup, device)
    res["teacher_fwd_img_per_s"] = bs / dt
    print(f"(iii) teacher forward @ {teacher.resolution}px: {bs/dt:.0f} img/s")

    for size in cfg["students"]:
        for row in ("B", "C"):
            student = build_student(cfg, size, seed=0).to(device)
            if tr.get("channels_last") and device.type == "cuda":
                student = student.to(memory_format=torch.channels_last)
            obj = (VICRegObjective(cfg, student.num_features) if row == "B"
                   else DistillObjective(cfg, student.num_features, teacher))
            obj.head.to(device)
            opt = torch.optim.AdamW(list(student.parameters()) + list(obj.head.parameters()), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            views = [xb.clone() for _ in range(obj.n_views)]
            timing = {"teacher_events": [], "teacher_seconds": 0.0}

            def step():
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    loss, _ = obj(student, views, timing)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                timing["teacher_events"].clear()
            dt = _timeit(step, a.steps, a.warmup, device)
            res[f"step_{row}_{size}_img_per_s"] = bs / dt
            if device.type == "cuda":
                res[f"peak_mem_GB_{row}_{size}"] = torch.cuda.max_memory_allocated() / 2**30
                torch.cuda.reset_peak_memory_stats()
            print(f"({'ii' if row == 'B' else 'iv'}) row {row} step, student {size}: {bs/dt:.0f} img/s")
            del student, obj, opt

    # Estimated duration of every training: limited by the slowest stage.
    loader = res[f"loader_{tr['aug_backend']}_img_per_s"]
    total = 0.0
    est = {}
    for row, size, seed, tag in trained_runs(cfg):
        frac = 1.0 if not tag else int(tag[4:]) / 100
        n_img = int(len(x) * frac) // bs * bs * int(tr["epochs"])
        rate = min(loader, res[f"step_{row}_{size}_img_per_s"])
        h = n_img / rate / 3600
        est[f"{row}-{size}-s{seed}{'-' + tag if tag else ''}"] = h
        total += h
    res["estimated_hours_per_training"] = est
    res["estimated_total_hours"] = total
    print(f"estimated total training time: {total:.1f} h for {len(est)} trainings "
          f"({len(x)} unlabeled imgs, {tr['epochs']} epochs)")
    out = Path(cfg["paths"]["results"]) / "throughput.json"
    save_json(res, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
