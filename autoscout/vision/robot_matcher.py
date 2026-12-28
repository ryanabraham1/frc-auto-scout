"""Which robot is this, by its looks: a DINOv2 image model fine-tuned to put pictures of one robot close together.

The recipe and the first weights are FRC Vision Scout's (identity_match_model.py, MIT, Copyright (c) 2026 Jonathan
Norris; weights Apache-2.0, from Meta's DINOv2, Apache-2.0): a square 1.8 times the robot's box, seen at 196 px as
it is and mirrored; the class token and the mean of the patches through one linear layer to 256 numbers. Ours is a
plain ViT without the transformers package, and one file holds all it needs."""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

from .. import config

WEIGHTS = config.ROOT / "models" / "robot-matcher.pt"
SIDE, SIDE_MIN, PX = 1.8, 90, 192  # the square: times the box's longer side, its least size, and the size it is kept at
INPUT, BATCH = 196, 64
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def available() -> bool:
    return WEIGHTS.exists()


def square(image: np.ndarray, box) -> np.ndarray:
    """The square around a robot's box, PX wide, grey where the picture ends."""
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    s = max(SIDE * max(x1 - x0, y1 - y0), SIDE_MIN)
    n, left, top = int(round(s)), int(round((x0 + x1 - s) / 2)), int(round((y0 + y1 - s) / 2))
    out = np.full((n, n, 3), 110, np.uint8)
    H, W = image.shape[:2]
    a, b, c, d = max(0, left), max(0, top), min(W, left + n), min(H, top + n)
    if c > a and d > b:
        out[b - top: d - top, a - left: c - left] = image[b:d, a:c]
    return cv2.resize(out, (PX, PX), interpolation=cv2.INTER_AREA if n > PX else cv2.INTER_CUBIC)


def _net(width: int, depth: int, heads: int, out: int):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
            self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
            self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
            self.scale1, self.scale2 = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))

        def forward(self, x):
            B, N, C = x.shape
            q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, heads, C // heads).permute(2, 0, 3, 1, 4)
            x = x + self.scale1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))
            return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, width, 14, 14)
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
            self.pos = nn.Parameter(torch.zeros(1, 1 + (INPUT // 14) ** 2, width))  # already at this input size
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.norm = nn.LayerNorm(width, eps=1e-6)
            self.head, self.bn = nn.Linear(2 * width, out), nn.BatchNorm1d(out)

        def forward(self, x):
            x = self.patch(x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
            for b in self.blocks:
                x = b(x)
            x = self.norm(x)
            return F.normalize(self.bn(self.head(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1))).float(), dim=1)

    return Net()


@functools.lru_cache(maxsize=2)
def model(path: Path | None = None):
    import torch

    d = torch.load(path or WEIGHTS, map_location="cpu", weights_only=True)
    net = _net(*d["arch"])
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["net"].items()})
    dev = "cuda" if config.device() == "cuda" else "cpu"
    net = net.to(dev).eval()
    return (net.half() if dev == "cuda" else net), dev


def features(squares: list[np.ndarray], path: Path | None = None) -> np.ndarray:
    """(n, 256) unit-length features of `square` pictures (BGR): the mean over the picture and its mirror image."""
    import torch

    if not squares:
        return np.zeros((0, 256), np.float32)
    net, dev = model(path)
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (MEAN, STD))
    out = []
    with torch.inference_mode():
        for i in range(0, len(squares), BATCH):
            u8 = np.stack([cv2.resize(s, (INPUT, INPUT), interpolation=cv2.INTER_CUBIC if s.shape[0] <= INPUT else cv2.INTER_AREA)
                           for s in squares[i: i + BATCH]])
            x = (torch.from_numpy(u8).to(dev).flip(-1).permute(0, 3, 1, 2).float() / 255 - mean) / std
            x = torch.cat([x, x.flip(-1)]).to(next(net.parameters()).dtype)
            a, b = net(x).chunk(2)
            out.append(torch.nn.functional.normalize(a + b, dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
