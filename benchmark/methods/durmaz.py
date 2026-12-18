"""Durmaz & Keskinoz 2023: every 100 events drawn as a picture with speed as colour -> one ResNet-50 per user.

Pictures of the training part are turned by up to 60 degrees to balance and enlarge the classes; validation and test
pictures are never augmented. The epoch is chosen on the validation part.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn.functional as F

import mouse_maps as MM

from ..protocol import spread

NAME = "Durmaz 2023 (speed-coloured image + ResNet-50)"
CAP = {"train": 3000, "val": 250, "test": 500}                    # pictures per user and part, evenly spread in time
PER_CLASS = 4000                                                  # training pictures per class and user (paper: 18,000)
PATIENCE = 5
EVENTS_PER_SAMPLE = MM.M


def samples(pieces, part, quick=False):
    s = [MM.segments(r) for r in pieces]
    X = np.concatenate(s) if s else np.empty((0, MM.M, 5), np.float32)
    return {"X": X[spread(len(X), 12 if quick else CAP[part])]}


def _predict(model, X, device, batch=512):
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        return torch.cat([model(X[i:i + batch].to(device)).float().cpu() for i in range(0, len(X), batch)])


def _fit(Xtr, ytr, Xva, yva, device, seed, quick):
    """The paper's Adam settings and batch size; the epoch with the lowest validation loss is kept."""
    torch.manual_seed(seed)
    model = MM.ResNet50(pretrained=not quick).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=MM.LR, betas=(0.9, 0.999), eps=MM.EPS, weight_decay=MM.WEIGHT_DECAY)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    y, yv = torch.from_numpy(ytr).long(), torch.from_numpy(yva).long()
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(1, (1 if quick else MM.EPOCHS) + 1):
        model.train()
        for b in torch.randperm(len(Xtr)).split(MM.BATCH):
            with torch.autocast(device.type, enabled=amp):
                loss = F.cross_entropy(model(Xtr[b].to(device)), y[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        vl = float(F.cross_entropy(_predict(model, Xva, device), yv))
        if vl < best:
            best, state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, ep


def run(data, users, device, seed, quick=False, log=print, done=None, save=None):
    X, owner, part = data["X"], data["owner"], data["part"]
    tr, out = part == 0, dict(done or {})                         # `done`: users finished before a disconnect
    # spawn: forking a process that already uses the GPU is not safe
    pool = None if quick else ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn"))
    try:
        Xva, Xte = MM.pictures(X[part == 1], pool=pool), MM.pictures(X[part == 2], pool=pool)
        for ui, u in enumerate(users):
            if u in out:
                continue
            rng = np.random.default_rng([seed, ui])               # own random draws: a resumed run matches a full one
            n = 16 if quick else PER_CLASS
            s1, a1 = MM.plan_augmentation(np.flatnonzero(tr & (owner == ui)), n, rng)
            s0, a0 = MM.plan_augmentation(np.flatnonzero(tr & (owner != ui)), n, rng)
            Xtr = MM.pictures(X[np.concatenate([s1, s0])], np.concatenate([a1, a0]), pool)
            ytr = np.repeat([1, 0], n)
            model, ep = _fit(Xtr, ytr, Xva, (owner[part == 1] == ui).astype(int), device, seed, quick)
            out[u] = _predict(model, Xte, device).double().softmax(1)[:, 1].numpy()
            if save:
                save(u, out[u])
            log(f"  {u}: {ep} epochs")
    finally:
        if pool:
            pool.shutdown()
    return out, owner[part == 2]
