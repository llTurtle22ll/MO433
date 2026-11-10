"""Training for row B (direct self-supervised training, VICReg) and row C
(distillation from the frozen teacher).

Both rows go through the SAME code path: same student, same initialisation
(seed), same augmentation distribution, same optimizer, schedule, batch size,
number of epochs and number of optimizer steps.  Only the objective differs:

  B: two views -> student -> VICReg expander -> VICReg loss
  C: one view  -> student -> projector       -> 1 - cos(projector(student(v)), teacher(v))
     (the teacher sees exactly the same augmented view, resized to 224 px)

Extra experiments (each changes ONE thing and is tagged, see utils.run_tag):
  distill.target=cls+patch  also distil the teacher's patch tokens: a 1x1-conv
                            projector maps the student's last feature map (6x6 at
                            96 px) to the teacher dimension and the teacher's 14x14
                            token grid is area-averaged to 6x6 (same view, so the
                            grids are spatially aligned); loss = cos(CLS) +
                            distill.patch_weight * mean over positions of cos(patch)
  distill.teacher=mae       distil a different teacher (`extra_teachers.mae`)
  train.epochs=25           shorter training (warmup scaled to 10 %), B and C alike

Usage:
  python -m mo433.train --config configs/stl10.yaml --row B --size S --seed 0
  python -m mo433.train --config configs/stl10.yaml --row C --size L --seed 1 --set train.data_frac=0.5
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import add_config_args, load_config
from .data import TrainStream, load_unlabeled
from .models import build_student, build_teacher, count_params
from .utils import (run_tag, device_description, get_device, run_name, save_json,
                    seed_everything)


# --------------------------------------------------------------------------- #
# Objectives
# --------------------------------------------------------------------------- #

class VICRegObjective(nn.Module):
    n_views = 2

    def __init__(self, cfg: dict, feat_dim: int):
        super().__init__()
        from lightly.loss import VICRegLoss
        from lightly.models.modules.heads import VICRegProjectionHead
        v = cfg["vicreg"]
        self.head = VICRegProjectionHead(input_dim=feat_dim, hidden_dim=v["proj_hidden"],
                                         output_dim=v["proj_out"], num_layers=v["proj_layers"])
        self.loss_fn = VICRegLoss(lambda_param=v["lambda_inv"], mu_param=v["mu_var"],
                                  nu_param=v["nu_cov"])

    def forward(self, student, views, timing):
        x = torch.cat(views)  # one forward pass over both views (BN sees both)
        f = student(x)
        z = self.head(f)
        z0, z1 = z.float().chunk(2)
        return self.loss_fn(z0, z1), f


class DistillObjective(nn.Module):
    n_views = 1

    def __init__(self, cfg: dict, feat_dim: int, teacher: nn.Module):
        super().__init__()
        d = cfg["distill"]
        self.teacher = teacher
        h, t_dim = int(d["proj_hidden"]), teacher.num_features
        self.target = d.get("target", "cls")
        cls_head = nn.Sequential(  # spec Section 3.5
            nn.Linear(feat_dim, h), nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, t_dim))
        if self.target == "cls":
            self.head = cls_head
        elif self.target == "cls+patch":
            # the same projector applied at every position (1x1 convs)
            patch_head = nn.Sequential(
                nn.Conv2d(feat_dim, h, 1, bias=False), nn.BatchNorm2d(h), nn.GELU(),
                nn.Conv2d(h, t_dim, 1))
            self.head = nn.ModuleDict({"cls": cls_head, "patch": patch_head})
            self.patch_weight = float(d.get("patch_weight", 1.0))
        else:
            raise ValueError(f"unknown distill.target {self.target!r}")
        self.kind = d["loss"]
        self.teacher_amp = bool(cfg["teacher"].get("amp", True))

    def _loss(self, s, t, dim=-1):
        if self.kind == "cosine":
            return 1 - F.cosine_similarity(s, t, dim=dim).mean()
        if self.kind == "mse":
            return F.mse_loss(s, t)
        if self.kind == "smoothl1":
            return F.smooth_l1_loss(s, t)
        raise ValueError(self.kind)

    def forward(self, student, views, timing):
        # (only self.head is given to the optimizer; the teacher has requires_grad=False)
        (x,) = views
        dev = x.device
        with torch.no_grad():
            if dev.type == "cuda":
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
            else:
                t0 = time.perf_counter()
            with torch.autocast(dev.type, dtype=torch.float16,
                                enabled=self.teacher_amp and dev.type == "cuda"):
                if self.target == "cls":
                    t_feat = self.teacher(x.contiguous()).float()
                else:
                    t_feat, t_grid = self.teacher.forward_tokens(x.contiguous())
                    t_feat, t_grid = t_feat.float(), t_grid.float()
            if dev.type == "cuda":
                end.record()
                timing["teacher_events"].append((start, end))
            else:
                timing["teacher_seconds"] += time.perf_counter() - t0
        if self.target == "cls":
            f = student(x)
            return self._loss(self.head(f).float(), t_feat), f
        fmap = student.forward_map(x)
        f = torch.flatten(student.pool(fmap), 1)  # = student(x)
        loss_cls = self._loss(self.head["cls"](f).float(), t_feat)
        t_grid = F.adaptive_avg_pool2d(t_grid, fmap.shape[-2:])  # area average, e.g. 14x14 -> 6x6
        loss_patch = self._loss(self.head["patch"](fmap).float(), t_grid, dim=1)
        return loss_cls + self.patch_weight * loss_patch, f


# --------------------------------------------------------------------------- #
# Optimisation helpers
# --------------------------------------------------------------------------- #

def param_groups(modules, weight_decay: float):
    decay, no_decay = [], []
    for m in modules:
        for p in m.parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)  # no wd on BN / biases
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def train(cfg: dict, row: str, size: str, seed: int, force: bool = False) -> Path:
    assert row in ("B", "C"), "only rows B and C are trained (A is random, D is pretrained)"
    tag = run_tag(cfg)
    name = run_name(row, size, seed, tag)
    run_dir = Path(cfg["paths"]["runs"]) / name
    if (run_dir / "summary.json").exists() and not force:
        print(f"[skip] {name} already trained ({run_dir})")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    tr = cfg["train"]
    seed_everything(seed)
    student = build_student(cfg, size, seed=seed).to(device)
    if tr.get("channels_last") and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    feat_dim = student.num_features

    teacher = None
    if row == "B":
        obj = VICRegObjective(cfg, feat_dim)
    else:
        teacher = build_teacher(cfg, key=cfg["distill"].get("teacher") or "").to(device)
        obj = DistillObjective(cfg, feat_dim, teacher)
    obj.head.to(device)

    x_unl = load_unlabeled(cfg)
    stream = TrainStream(cfg, x_unl, obj.n_views, device, seed=seed)
    epochs = int(tr["epochs"])
    total_steps = epochs * len(stream)
    opt = torch.optim.AdamW(param_groups([student, obj.head], tr["weight_decay"]), lr=tr["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(total_steps, int(tr["warmup_epochs"]) * len(stream), tr["min_lr_ratio"]))
    use_amp = bool(tr.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "wall_seconds": 0.0, "teacher_seconds": 0.0, "log": []}
    ckpt = run_dir / "ckpt_last.pt"
    if ckpt.exists() and not force:
        c = torch.load(ckpt, map_location=device, weights_only=False)
        student.load_state_dict(c["student"]); obj.head.load_state_dict(c["head"])
        opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"]); stream.gen.set_state(c["gen"])
        torch.set_rng_state(c["torch_rng"])
        state = c["state"]
        print(f"[resume] {name} from epoch {state['epoch']}")

    print(f"[train] {name}: {len(x_unl)} unlabeled imgs, {epochs} epochs x {len(stream)} steps, "
          f"batch {tr['batch_size']}, student {count_params(student)/1e6:.2f}M params, "
          f"device {device_description(device)}")

    for epoch in range(state["epoch"], epochs):
        student.train(); obj.head.train()
        timing = {"teacher_events": [], "teacher_seconds": 0.0}
        t0 = time.perf_counter()
        loss_sum, std_sum, n = 0.0, 0.0, 0
        for views in stream:
            if tr.get("channels_last") and device.type == "cuda":
                views = [v.contiguous(memory_format=torch.channels_last) for v in views]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss, feats = obj(student, views, timing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():  # collapse monitor: per-dim std of L2-normalised features
                std_sum += F.normalize(feats.float(), dim=1).std(0).mean().item()
            loss_sum += loss.item(); n += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
            timing["teacher_seconds"] += sum(s.elapsed_time(e) for s, e in timing["teacher_events"]) / 1000
        dt = time.perf_counter() - t0
        state["wall_seconds"] += dt
        state["teacher_seconds"] += timing["teacher_seconds"]
        rec = {"epoch": epoch + 1, "loss": loss_sum / n, "feat_std": std_sum / n,
               "lr": opt.param_groups[0]["lr"], "seconds": dt,
               "teacher_seconds": timing["teacher_seconds"]}
        state["log"].append(rec)
        state["epoch"] = epoch + 1
        print(f"  ep {epoch+1:3d}/{epochs} loss {rec['loss']:.4f} feat_std {rec['feat_std']:.4f} "
              f"(1/sqrt(d)={feat_dim**-0.5:.4f}) lr {rec['lr']:.2e} {dt:.1f}s", flush=True)
        if not math.isfinite(rec["loss"]):
            raise RuntimeError(f"{name}: non-finite loss at epoch {epoch+1}")
        if (epoch + 1) % int(tr.get("ckpt_every", 10)) == 0 or epoch + 1 == epochs:
            torch.save({"student": student.state_dict(), "head": obj.head.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "gen": stream.gen.get_state(),
                        "torch_rng": torch.get_rng_state(), "state": state}, ckpt)

    torch.save({k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()},
               run_dir / "backbone.pt")
    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(state["log"][0].keys()))
        w.writeheader(); w.writerows(state["log"])
    save_json({
        "name": name, "row": row, "size": size, "seed": seed, "tag": tag,
        "objective": "vicreg" if row == "B" else (
            f"distill-{cfg['distill']['loss']}" + ("-patch" if obj.target != "cls" else "")),
        "student_params": count_params(student), "feat_dim": feat_dim,
        "head_params": count_params(obj.head),
        "teacher": teacher.name if teacher is not None else None,
        "distill_target": cfg["distill"].get("target", "cls") if teacher is not None else None,
        "warmup_epochs": tr["warmup_epochs"],
        "n_unlabeled": len(x_unl), "epochs": epochs, "steps": total_steps,
        "batch_size": tr["batch_size"], "aug_backend": tr["aug_backend"],
        "student_forwards_per_step": obj.n_views * int(tr["batch_size"]),
        "wall_seconds": state["wall_seconds"], "gpu_hours": state["wall_seconds"] / 3600,
        "teacher_forward_seconds": state["teacher_seconds"],
        "teacher_forward_gpu_hours": state["teacher_seconds"] / 3600,
        "final_loss": state["log"][-1]["loss"], "final_feat_std": state["log"][-1]["feat_std"],
        "device": device_description(device), "config": cfg,
    }, run_dir / "summary.json")
    ckpt.unlink(missing_ok=True)  # optimizer state no longer needed
    print(f"[done] {name}: {state['wall_seconds']/60:.1f} min "
          f"(teacher forward {state['teacher_seconds']/60:.1f} min)")
    return run_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--row", required=True, choices=["B", "C"])
    p.add_argument("--size", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--force", action="store_true", help="retrain even if finished")
    a = p.parse_args()
    train(load_config(a.config, a.set), a.row, a.size, a.seed, a.force)


if __name__ == "__main__":
    main()
