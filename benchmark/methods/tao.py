"""Tao et al. 2026: windows of 160 events -> sLSTM-MixConv feature extractor -> one Isolation Forest per user.

The extractor is trained to tell the users apart on the training part, with early stopping on the validation part.
Each user's Isolation Forest is fitted on the embeddings of that user's own training windows.
"""
from __future__ import annotations

import numpy as np

from mouseauth.preprocess import N_FEATURES, event_features
from mouseauth.protocols import _iforest
from mouseauth.train import TrainConfig, embed, train_extractor

from ..protocol import spread

NAME = "Tao 2026 (sLSTM-MixConv + iForest)"
WINDOW, STRIDE = 160, 32                                          # as in our reproduction of the paper
VARIANT = "full_noskip"
CAP = {"train": 6000, "val": 1500, "test": 1500}                  # windows per user and part, evenly spread in time
EVENTS_PER_SAMPLE = WINDOW


def samples(pieces, part, quick=False):
    # Choose the windows first, then build only those: all windows of a large DFL user would need several GB.
    starts = [(i, s) for i, r in enumerate(pieces) for s in range(0, len(r) - WINDOW + 1, STRIDE)]
    keep = [starts[j] for j in spread(len(starts), 50 if quick else CAP[part])]
    X = np.empty((len(keep), WINDOW, N_FEATURES), np.float16)
    for i in sorted({i for i, _ in keep}):
        f = event_features(pieces[i])                             # same features as make_windows would see
        for j, (k, s) in enumerate(keep):
            if k == i:
                X[j] = f[s:s + WINDOW]
    return {"X": X}


def _embed(model, X, chunk=50_000):
    return np.concatenate([embed(model, X[i:i + chunk].astype(np.float32)) for i in range(0, len(X), chunk)])


def run(data, users, device, seed, quick=False, log=print):
    X, owner, part = data["X"], data["owner"], data["part"]
    tr, va, te = (part == i for i in range(3))
    cfg = TrainConfig(device=str(device), epochs=1 if quick else 100)
    model, hist = train_extractor(X[tr].astype(np.float32), owner[tr], len(users), VARIANT, cfg, seed,
                                  X[va].astype(np.float32), owner[va], verbose=False)
    log(f"  extractor: {len(hist.val_loss)} epochs, best validation accuracy {max(hist.val_acc):.3f}")
    E_fit, E_test = _embed(model, X[tr]), _embed(model, X[te])
    o_fit = owner[tr]
    return {u: _iforest(E_fit[o_fit == i], seed).score_samples(E_test) for i, u in enumerate(users)}, owner[te]
