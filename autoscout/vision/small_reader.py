"""A small network that reads a whole bumper in one look.

The network (`_net`) is the "look-and-read" bumper reader of FRC Vision Scout by Jonathan Norris
(https://github.com/jonathannorris/frc-vision-scout, src/frc_vision_scout/identity_small.py), and
models/bumper-reader.pt holds its published weights. Both are MIT licensed, copyright (c) 2026 Jonathan
Norris; models/licenses/bumper-reader-MIT.txt is the licence text.

One bumper strip (48 x 192 px) goes in. Five slots, one per digit, choose where on the strip to look and
say which digit is there, or that the number has ended. A team's score is the exact log probability of its
digits, so any team can be scored, also one the network never saw. PARSeq (bumper_ocr) needs some thirty
overlapping windows and a text decoder for the same robot; this needs one 2.5 M parameter pass.
"""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

from .. import config

H, W, DIGITS, END = 48, 192, 5, 10
WEIGHTS = config.ROOT / "models" / "bumper-reader.pt"


def _net(w: int, d: int, layers: int):
    import torch
    from torch import nn

    class Res(nn.Module):
        def __init__(self, a, b, st=(1, 1), k=(3, 3)):
            super().__init__()
            p = (k[0] // 2, k[1] // 2)
            self.c1, self.b1 = nn.Conv2d(a, b, k, st, p, bias=False), nn.BatchNorm2d(b)
            self.c2, self.b2 = nn.Conv2d(b, b, k, 1, p, bias=False), nn.BatchNorm2d(b)
            self.k = nn.Sequential(nn.AvgPool2d(st) if st != (1, 1) else nn.Identity(),
                                   nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b)) \
                if a != b or st != (1, 1) else nn.Identity()

        def forward(self, x):
            return torch.relu(self.k(x) + self.b2(self.c2(torch.relu(self.b1(self.c1(x))))))

    class Look(nn.Module):
        def __init__(self):
            super().__init__()
            v = (3, 1)
            self.f = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                                   Res(w, w, (2, 2)), Res(w, w), Res(w, 2 * w, (2, 2)), Res(2 * w, 2 * w),
                                   Res(2 * w, 4 * w, (2, 1), v), Res(4 * w, 4 * w, (1, 1), v), Res(4 * w, d, (1, 1), v))
            self.p = nn.Parameter(torch.zeros(1, H // 8 * W // 4, d))
            self.col = nn.Parameter(torch.zeros(1, W // 4, d))
            self.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 2 * d, .1, batch_first=True, norm_first=True),
                                           layers, enable_nested_tensor=False)
            self.q, self.endk = nn.Parameter(torch.zeros(1, DIGITS, d)), nn.Parameter(torch.zeros(1, 1, d))
            self.dec = nn.TransformerDecoderLayer(d, 6, 2 * d, .1, batch_first=True, norm_first=True)
            self.key, self.qk, self.n = nn.Linear(d, d), nn.Linear(d, d), nn.LayerNorm(d)
            self.o, self.scale = nn.Linear(d, 10), d ** -.5

        def forward(self, x):
            f = self.f(x)
            loc, c = f.flatten(2).transpose(1, 2), self.t(f.mean(2).transpose(1, 2) + self.col)
            q = self.qk(self.dec(self.q.expand(len(x), -1, -1), c))
            k = self.key(loc + self.p + c.repeat(1, H // 8, 1))
            a = (torch.cat([q @ k.transpose(1, 2), q @ self.endk.expand(len(x), -1, -1).transpose(1, 2)], 2)
                 * self.scale).float().log_softmax(-1)
            digit = self.o(self.n(loc)).float().log_softmax(-1)
            return torch.cat([torch.logsumexp(a[:, :, :-1, None] + digit[:, None], 2), a[:, :, -1:]], 2)

    return Look()


def strip(frame: np.ndarray, box) -> np.ndarray | None:
    """The band of a robot's box its bumpers are in, at the network's size (BGR). None: too small to read."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = y1 - y0, x1 - x0
    b = frame[max(0, y0 + int(.45 * h)): max(0, y1 + int(.08 * h)), max(0, x0 - int(.05 * w)): max(0, x1 + int(.05 * w))]
    if b.shape[0] < 4 or b.shape[1] < 8:
        return None
    return cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA if b.shape[0] > H else cv2.INTER_CUBIC)


@functools.lru_cache(maxsize=2)
def model(path: Path = WEIGHTS):
    import torch

    dev = "cuda" if config.device() == "cuda" else "cpu"
    q = torch.load(path, map_location="cpu", weights_only=True)
    if q.get("kind") != "look":
        raise ValueError(f"{path} is not a look-and-read bumper reader")
    net = _net(*q["arch"]).eval()
    net.load_state_dict(q["net"])
    return net.to(dev), dev


def digit_logprobs(strips: list[np.ndarray], batch: int = 256) -> np.ndarray:
    """(n, DIGITS, 11): log probability of 0..9 and of the number's end, for each digit place."""
    import torch

    net, dev = model()
    out = []
    with torch.inference_mode():
        for i in range(0, len(strips), batch):
            x = torch.from_numpy(np.stack(strips[i: i + batch])).to(dev).permute(0, 3, 1, 2).float()
            out.append(net((x / 255 - .5) / .25).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, DIGITS, 11), np.float32)


def number_scores(lp: np.ndarray, teams: list[int]) -> np.ndarray:
    """(n, len(teams)): log probability of each team number on each strip."""
    out = np.zeros((len(lp), len(teams)))
    for i, t in enumerate(teams):
        s = [int(c) for c in str(int(t))]
        out[:, i] = lp[:, range(len(s)), s].sum(1) + (lp[:, len(s), END] if len(s) < DIGITS else 0)
    return out


# A read counts when the number is likely on the strip at all (FLOOR, log probability) and clearly likelier
# than the match's other teams (MARGIN, nats). Measured on 8,000 labelled 2025 bumper strips (a season the
# network was not trained on): 69% read, against PARSeq's 56%. 0.5% disagreed with the label, and of those
# 41, looked at by eye, about 5 were misreads: in the rest the label was wrong.
FLOOR = -5.0
MARGIN = 2.0


class SmallReader:
    """Stands where bumper_ocr.BumperReader does: read_many() for live reads, view_scores() for fused ones."""

    def view_scores(self, items: list[tuple[np.ndarray, tuple]], teams: list[int]) -> np.ndarray:
        """(n_items, n_teams) log probability of each team's number on each robot; NaN where it is too small."""
        strips = [strip(frame, box) for frame, box in items]
        ok = [k for k, s in enumerate(strips) if s is not None]
        out = np.full((len(items), len(teams)), np.nan)
        if ok:
            out[ok] = number_scores(digit_logprobs([strips[k] for k in ok]), teams)
        return out

    def read_many(self, items: list[tuple[np.ndarray, tuple]], teams: list[int]) -> list[dict[int, float]]:
        """For each (frame, box), evidence {team: weight 0..1}, empty where no number is read for sure."""
        return [self.decide(s, teams) for s in self.view_scores(items, teams)]

    def read(self, frame: np.ndarray, box, teams: list[int]) -> dict[int, float]:
        return self.read_many([(frame, box)], teams)[0]

    @staticmethod
    def decide(scores: np.ndarray, teams: list[int]) -> dict[int, float]:
        if np.isnan(scores).any():
            return {}
        order = np.argsort(-scores)
        top = int(order[0])
        lead = scores[top] - (scores[order[1]] if len(order) > 1 else -30.0)
        if scores[top] < FLOOR or lead < MARGIN:
            return {}
        p = float(np.exp(scores[top] / len(str(teams[top]))))  # per digit, as PARSeq's evidence is weighed
        return {teams[top]: float(min(1.0, lead / 6.0) * min(1.0, p / 0.6))}


def available() -> bool:
    return WEIGHTS.exists()
