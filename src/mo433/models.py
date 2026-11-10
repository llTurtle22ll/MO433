"""Student family (own design) and frozen teacher.

Student design (see README, "Design do aluno"):
  * stem  : 3x3/s2 conv -> BN -> ReLU -> 3x3/s1 conv -> BN -> ReLU.  At 96 px this
            gives a 48x48 map.  The ImageNet ResNet stem (7x7/s2 + max-pool, /4)
            would throw away resolution too early for 96-px inputs; a CIFAR stem
            (3x3/s1, no downsampling) would quadruple the FLOPs of every stage.
  * body  : 4 stages of residual basic blocks (two 3x3 convs), widths
            (w, 2w, 4w, 8w) at resolutions 48, 24, 12, 6 (stride-2 first block in
            stages 2-4, 1x1 projection shortcut when the shape changes).  Plain
            3x3 convs are used instead of depthwise-separable ones because they are
            faster per FLOP on GPUs and behave well with BatchNorm in SSL.
  * norm  : BatchNorm (standard for VICReg; BN statistics are what row A keeps
            in eval() mode); activation ReLU.
  * head  : global average pooling -> feature vector of dimension 8w.  No
            classification head.
  * init  : Kaiming-normal convs; the last BN of every block is zero-initialised
            so each block starts as identity (stabilises early training).
  * size family: ONE scaling rule, the width multiplier w; depth, stem,
            resolution and everything else are shared, so S vs L differs only in
            width (params grow ~w^2).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD


def _conv_bn(cin, cout, k=3, stride=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = _conv_bn(cin, cout, 3, stride)
        self.conv2 = _conv_bn(cout, cout, 3, 1, act=False)
        self.shortcut = (nn.Identity() if stride == 1 and cin == cout
                         else _conv_bn(cin, cout, 1, stride, act=False))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class StudentNet(nn.Module):
    """Small residual convnet; forward() returns the pooled feature vector."""

    def __init__(self, width: int, depths=(2, 2, 2, 2), stem: str = "s2",
                 zero_init_residual: bool = True):
        super().__init__()
        widths = [width * m for m in (1, 2, 4, 8)]
        if stem == "s2":    # 96 px -> 48 px
            self.stem = nn.Sequential(_conv_bn(3, width, 3, 2), _conv_bn(width, width, 3, 1))
        elif stem == "s1":  # for native 32-64 px inputs (CIFAR-style adaptation)
            self.stem = _conv_bn(3, width, 3, 1)
        else:
            raise ValueError(stem)
        stages, cin = [], width
        for i, (w, d) in enumerate(zip(widths, depths)):
            blocks = []
            for j in range(d):
                blocks.append(BasicBlock(cin, w, stride=2 if (i > 0 and j == 0) else 1))
                cin = w
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = widths[-1]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.zeros_(m.conv2[1].weight)

    def forward_map(self, x):
        """Last-stage feature map (B, 8w, H/16, W/16), before pooling."""
        return self.stages(self.stem(x))

    def forward(self, x):
        return torch.flatten(self.pool(self.forward_map(x)), 1)


def student_spec(cfg: dict, size: str) -> dict:
    """Width of a size key: the main sizes (`students`) or the extra sizes of the
    student-size experiment (`extra_students`), which follow the same scaling rule."""
    if size in cfg["students"]:
        return cfg["students"][size]
    return (cfg.get("extra_students") or {})[size]


def build_student(cfg: dict, size: str, seed: int | None = None) -> StudentNet:
    if seed is not None:
        torch.manual_seed(seed)  # the random init is part of what a seed controls
    a = cfg["student_arch"]
    return StudentNet(width=int(student_spec(cfg, size)["width"]), depths=tuple(a["depths"]),
                      stem=a["stem"], zero_init_residual=bool(a.get("zero_init_residual", True)))


# --------------------------------------------------------------------------- #
# Teacher (row D, and distillation target for row C)
# --------------------------------------------------------------------------- #

class Teacher(nn.Module):
    """Frozen pretrained ViT. Takes images normalised with ImageNet statistics at any
    resolution, resizes them to the teacher's resolution and re-normalises if the
    checkpoint uses other statistics. Output: pooled feature -- the CLS token
    (pool="token", DINO) or the mean of the patch tokens after the final LayerNorm
    (pool="avg", used for MAE, whose class token receives no training signal)."""

    def __init__(self, name: str, resolution: int = 224, pretrained: bool = True,
                 pool: str = "token"):
        super().__init__()
        import timm
        self.name = name
        kw = {} if pool == "token" else {"global_pool": pool, "fc_norm": False}
        # fc_norm=False keeps the checkpoint's final LayerNorm (timm would otherwise
        # replace it by a freshly initialised fc_norm when global_pool="avg")
        self.model = timm.create_model(name, pretrained=pretrained, num_classes=0, **kw)
        dc = timm.data.resolve_model_data_config(self.model)
        self.mean, self.std = tuple(dc["mean"]), tuple(dc["std"])
        self.resolution = resolution
        self.num_features = self.model.num_features
        self.pooling = getattr(self.model, "global_pool", "token")
        m_in = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        s_in = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        m_t = torch.tensor(self.mean).view(1, 3, 1, 1)
        s_t = torch.tensor(self.std).view(1, 3, 1, 1)
        # x_t = (x * s_in + m_in - m_t) / s_t  ==  x * a + b
        self.register_buffer("a", s_in / s_t, persistent=False)
        self.register_buffer("b", (m_in - m_t) / s_t, persistent=False)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):  # the teacher never leaves eval mode
        return super().train(False)

    def forward(self, x):
        if x.shape[-1] != self.resolution or x.shape[-2] != self.resolution:
            x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bicubic",
                              align_corners=False)
        x = x * self.a + self.b
        return self.model(x)

    def forward_tokens(self, x):
        """(pooled feature, patch-token grid (B, D, h, w)) from ONE forward pass."""
        if x.shape[-1] != self.resolution or x.shape[-2] != self.resolution:
            x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bicubic",
                              align_corners=False)
        tokens = self.model.forward_features(x * self.a + self.b)  # (B, prefix + h*w, D)
        pooled = self.model.forward_head(tokens)
        patches = tokens[:, self.model.num_prefix_tokens:]
        h, w = self.model.patch_embed.grid_size
        return pooled, patches.transpose(1, 2).reshape(len(x), -1, h, w)


def teacher_spec(cfg: dict, key: str = "") -> dict:
    """The main teacher (`teacher`, key "") or one of `extra_teachers` (e.g. "mae")."""
    return cfg["teacher"] if not key else cfg["extra_teachers"][key]


def build_teacher(cfg: dict, pretrained: bool = True, key: str = "") -> Teacher:
    t = teacher_spec(cfg, key)
    return Teacher(t["name"], int(t["resolution"]), pretrained=pretrained,
                   pool=t.get("pool", "token"))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def backbone_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["runs"]) / name / "backbone.pt"


def load_encoder(cfg: dict, name: str, device: torch.device):
    """Returns (encoder module in eval mode, input resolution, (mean, std)) for any
    encoder name: A-*, B-*, C-* (students) or D (teacher)."""
    from .utils import parse_name
    info = parse_name(name)
    if info["row"] == "D":
        t = build_teacher(cfg, key=info["tag"]).to(device)
        # Teacher.forward expects ImageNet-normalised input and maps it to the
        # checkpoint's own statistics itself.
        return t, t.resolution, (IMAGENET_MEAN, IMAGENET_STD)
    model = build_student(cfg, info["size"], seed=info["seed"])
    if info["row"] in ("B", "C"):
        path = backbone_path(cfg, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: train {name} first")
        model.load_state_dict(torch.load(path, map_location="cpu"))
    # Row A: random init, BN layers keep their default running stats (mean 0, var 1)
    # because the model is in eval() mode during extraction.
    model.eval().to(device)
    return model, int(cfg["dataset"]["resolution"]), (IMAGENET_MEAN, IMAGENET_STD)
