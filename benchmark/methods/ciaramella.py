"""Ciaramella et al. 2022: a stretch of mouse activity drawn as a 2x2 picture -> CNN, here one per user.

The paper classifies whole Balabit test sessions as legal or illegal. Under the common protocol every user gets a model
"this user or someone else", trained on pictures of 1,000-event stretches from the training part, with the paper's
augmentation and balanced classes. The epoch is chosen on the validation part.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import session_images as SI

from ..protocol import spread

NAME = "Ciaramella 2022 (session image + VGG-16)"
CHUNK, STEP = 1000, 500                                           # events per picture; start of one picture to the next
DPI = 30                                                          # same drawing as the paper's at 30% of the pixels
CAP = {"train": 600, "val": 150, "test": 150}                     # pictures per user and part, evenly spread in time
MODEL = "vgg16_imagenet"                                          # best of the paper's CNNs in our reproduction
PER_CLASS = 2000                                                  # augmented training pictures per class and user
PATIENCE = 5
EVENTS_PER_SAMPLE = CHUNK


def _draw(events):
    return SI.draw_session(events, as_text=True, dpi=DPI)


def samples(pieces, part, quick=False):
    chunks = [r.iloc[s:s + CHUNK] for r in pieces for s in range(0, len(r) - CHUNK + 1, STEP)]
    chunks = [chunks[i] for i in spread(len(chunks), 4 if quick else CAP[part])]
    if quick or len(chunks) < 8:
        img = [_draw(c) for c in chunks]
    else:
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            img = list(ex.map(_draw, chunks, chunksize=8))
    return {"X": img}                                             # list: sizes can differ by a pixel, cropped later


def stack(images: list) -> np.ndarray:
    h, w = min(i.shape[0] for i in images), min(i.shape[1] for i in images)
    return np.stack([i[:h, :w] for i in images])


def _fit(Xtr, ytr, Xva, yva, device, seed, quick):
    """The paper's optimiser and batch size; the epoch with the lowest validation loss is kept."""
    torch.manual_seed(seed)
    name = "lenet" if quick else MODEL
    batch, epochs = SI.SETTINGS[name]
    model = SI.build_model(name, pretrained=not quick).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=SI.LR)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    y = torch.from_numpy(ytr).long()
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(1, (1 if quick else epochs) + 1):
        model.train()
        for b in torch.randperm(len(Xtr)).split(batch):
            with torch.autocast(device.type, enabled=amp):
                loss = F.cross_entropy(model(Xtr[b].to(device).float() / 255), y[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vl = float(F.cross_entropy(SI._predict(model, Xva, device), torch.from_numpy(yva).long()))
        if vl < best:
            best, state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, ep


def _resize(X):
    """Un-augmented pictures at the network's 110x110."""
    n = len(X)
    return SI.render(X, np.arange(n), np.full(n, SI.KINDS.index("brightness")), np.zeros((n, 2)))


def run(data, users, device, seed, quick=False, log=print, done=None, save=None):
    X, owner, part = data["X"], data["owner"], data["part"]
    tr = np.flatnonzero(part == 0)
    Xva, Xte = _resize(X[part == 1]), _resize(X[part == 2])
    rng = np.random.default_rng(seed)
    out = dict(done or {})                                        # users finished before a disconnect
    for ui, u in enumerate(users):
        mine = (owner == ui).astype(int)
        src, kind, p = SI.plan_augmentation(tr, mine, 20 if quick else PER_CLASS, rng)   # always drawn: same rng as a run without breaks
        if u in out:
            continue
        p[kind == SI.KINDS.index("shift_x"), 0] *= DPI / 100      # the paper's 200-pixel shift, at this picture size
        Xtr = SI.render(X, src, kind, p, device)
        model, ep = _fit(Xtr, mine[src], Xva, mine[part == 1], device, seed, quick)
        out[u] = SI._predict(model, Xte, device).softmax(1)[:, 1].numpy()
        if save:
            save(u, out[u])
        log(f"  {u}: {ep} epochs")
    return out, owner[part == 2]
