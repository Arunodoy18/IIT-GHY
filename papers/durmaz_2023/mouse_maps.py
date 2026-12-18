"""Durmaz & Keskinoz (IEEE IRI 2023): every 100 mouse events drawn as one picture, classified by a ResNet-50 per user.

Table II of the paper gives the symbols; line colour shows speed (Eqs. 1, 2). Augmentation turns the movement itself by
up to 60 degrees and draws it again, instead of turning the whole picture. The common-protocol run is in
benchmark/methods/durmaz.py. Choices the paper leaves open are listed in README.md.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

M = 100                                                           # events per picture
SIZE = 224                                                        # pixels, ResNet-50's ImageNet size; not given in the paper
MAX_ANGLE = 60.0                                                  # degrees
STAY_S = 1.0                                                      # a pause this long is a "stay"; not given in the paper
LR, WEIGHT_DECAY, EPS, BATCH, EPOCHS = 1e-4, 2e-4, 1e-7, 128, 100
MOVE, DRAG, LEFT_DOWN, RIGHT_DOWN, LEFT_UP, RIGHT_UP, SCROLL_UP, SCROLL_DOWN, OTHER = range(9)
MARGIN = 10                                                       # keeps symbols at the screen edge inside the picture


# ---------------------------------------------------------------- events -> segments
def segments(df) -> np.ndarray:
    """One recording -> (pictures, M, 5): x and y as a share of the largest coordinate, speed colour 0-255, code, stay."""
    n = len(df) // M * M
    if n == 0:
        return np.empty((0, M, 5), np.float32)
    x, y, t = (df[c].to_numpy(float) for c in ("x", "y", "client_ts"))
    button, state = df["button"].to_numpy(str), df["state"].to_numpy(str)
    right = button == "Right"
    code = np.select([state == "Move", state == "Drag", (state == "Pressed") & ~right, (state == "Pressed") & right,
                      (state == "Released") & ~right, (state == "Released") & right, state == "Up", state == "Down"],
                     range(8), OTHER)
    dt = np.diff(t, prepend=t[:1])
    speed = np.hypot(np.diff(x, prepend=x[:1]), np.diff(y, prepend=y[:1])) / np.maximum(dt, 1e-3)     # Eq. 1
    out = np.stack([x / max(x.max(), 1), y / max(y.max(), 1), 255 * np.clip(speed, 0, 1000) / 1000,   # Eq. 2
                    code, dt >= STAY_S], -1)
    return out[:n].reshape(-1, M, 5).astype(np.float32)


# ---------------------------------------------------------------- segments -> pictures
def draw(seg: np.ndarray, angle: float = 0.0) -> np.ndarray:
    """One segment as (SIZE, SIZE, 3) uint8. `angle` turns the movement about its own centre; symbols stay upright."""
    p = MARGIN + seg[:, :2].astype(float) * (SIZE - 1 - 2 * MARGIN)
    if angle:
        c = (p.min(0) + p.max(0)) / 2
        a = np.deg2rad(angle)
        p = (p - c) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c
    img = Image.new("RGB", (SIZE, SIZE), "white")
    g = ImageDraw.Draw(img, "RGBA")                               # RGBA drawing mode blends translucent shapes
    code, pts = seg[:, 3].astype(int), [tuple(v) for v in p]
    for i in np.flatnonzero(seg[1:, 4]) + 1:                      # the pointer rested at the previous position
        x, y = pts[i - 1]
        g.rectangle([x - 10, y - 10, x + 10, y + 10], fill=(255, 120, 120, 90))
    for i in range(1, len(seg)):
        if code[i] == MOVE:                                       # red; darker = faster
            g.line([pts[i - 1], pts[i]], fill=(255 - int(seg[i, 2]), 0, 0), width=2)
        elif code[i] == DRAG:
            g.line([pts[i - 1], pts[i]], fill=(255, 215, 0), width=2)
    for i in np.flatnonzero((code >= LEFT_DOWN) & (code < OTHER)):
        x, y = pts[i]
        if code[i] == LEFT_DOWN:
            g.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(0, 0, 255), width=2)
        elif code[i] == RIGHT_DOWN:
            g.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(0, 0, 0))
        elif code[i] in (LEFT_UP, RIGHT_UP):
            col = (0, 160, 0) if code[i] == LEFT_UP else (0, 0, 0)
            g.line([x - 5, y - 5, x + 5, y + 5], fill=col, width=2)
            g.line([x - 5, y + 5, x + 5, y - 5], fill=col, width=2)
        else:
            s = 5 if code[i] == SCROLL_UP else -5
            g.polygon([(x, y - s), (x - 5, y + s), (x + 5, y + s)], fill=(0, 200, 200))
    return np.asarray(img)


def _draw_many(args):
    segs, angles = args
    return np.stack([draw(s, a) for s, a in zip(segs, angles)])


def pictures(segs: np.ndarray, angles=None, pool=None) -> torch.Tensor:
    """(N, 3, SIZE, SIZE) uint8."""
    if len(segs) == 0:
        return torch.empty((0, 3, SIZE, SIZE), dtype=torch.uint8)
    angles = np.zeros(len(segs)) if angles is None else angles
    jobs = [(segs[i:i + 256], angles[i:i + 256]) for i in range(0, len(segs), 256)]
    done = pool.map(_draw_many, jobs) if pool else map(_draw_many, jobs)
    return torch.from_numpy(np.concatenate(list(done))).permute(0, 3, 1, 2).contiguous()


def plan_augmentation(rows: np.ndarray, n: int, rng):
    """`n` pictures from `rows`: every original once, then further copies turned by a random angle."""
    k = -(-n // len(rows))                                        # passes over the originals, rounded up
    src = np.concatenate([rng.permutation(rows) for _ in range(k)])[:n]
    angle = rng.uniform(-MAX_ANGLE, MAX_ANGLE, n)
    angle[: len(rows)] = 0
    return src, angle


# ---------------------------------------------------------------- model
class ResNet50(nn.Module):
    """torchvision ResNet-50 from ImageNet weights, no layer frozen, last layer replaced by two outputs."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 2)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, x):                                         # uint8 pictures
        return self.net((x.float() / 255 - self.mu) / self.sd)
