"""Szilagyi et al. 2024: mouse actions (23 features) -> sequences of 10 actions -> one LSTM classifier per user.

Each user's model learns "this user or someone else" on the training part. The epoch is chosen, and training stopped, on
the validation part only.
"""
from __future__ import annotations

import numpy as np
import torch

from action_lstm import FEATURES, extract_actions, normalise, train_user

NAME = "Szilagyi 2024 (action LSTM)"
STEPS = 10                                                        # actions per sequence: the paper's main setting


def samples(pieces, part, quick=False):
    acts = [extract_actions(r.client_ts.to_numpy(float), r.button.to_numpy(str), r.state.to_numpy(str),
                            r.x.to_numpy(float), r.y.to_numpy(float)) for r in pieces]
    return {"X": np.concatenate(acts) if acts else np.empty((0, 23), np.float32),
            "piece": np.concatenate([np.full(len(a), i) for i, a in enumerate(acts)]) if acts else np.empty(0, int)}


def sequence_starts(piece: np.ndarray, part: np.ndarray, n: int = STEPS) -> np.ndarray:
    """Rows where n actions in a row stay inside one recording piece (pieces are numbered per user and part)."""
    if len(piece) < n:
        return np.empty(0, int)
    s = np.arange(len(piece) - n + 1)
    key = piece * 3 + part                                        # piece ids restart for each user; rows never mix users
    same = np.ones(len(s), bool)
    for k in range(1, n):
        same &= key[s + k] == key[s]
    return s[same]


def events_per_sample(data) -> float:
    te = data["part"] == 2
    return float(data["X"][te, FEATURES.index("n_points")].mean() * STEPS)


def run(data, users, device, seed, quick=False, log=print, done=None, save=None):
    X, owner, part = data["X"], data["owner"], data["part"]
    piece = data["piece"] + 1_000_000 * owner                     # unique piece id over all users
    st = sequence_starts(piece, part)
    parts = {name: (st[part[st] == i], owner[st[part[st] == i]]) for i, name in enumerate(("train", "val", "test"))}
    table = torch.from_numpy(normalise(X, part == 0)).to(device)
    out = dict(done or {})                                        # users finished before a disconnect
    for ui, u in enumerate(users):
        if u in out:
            continue
        r = train_user(table, parts, ui, STEPS, device, seed, epochs=1 if quick else 100, patience=10, checks=4,
                       stop_on=("val",), return_scores=True)
        out[u] = r["scores"]
        if save:
            save(u, out[u])
        log(f"  {u}: AUC {r['by_val']['auc']:.4f}  EER {r['by_val']['eer']:.3f}  ({r['epochs_run']:g} epochs)")
    return out, parts["test"][1]
