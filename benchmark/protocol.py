"""The common protocol: one split of the raw mouse events, used by every method.

For every user, all of their recordings are put in time order and joined into one stream of events. The first 70% of the
events is training data, the next 20% validation, the last 10% test. The cut is made on the raw events, before any method
builds its samples, so all three methods learn from and are tested on exactly the same stretches of mouse activity.
A sample (window, image or action sequence) is only ever built inside one recording piece of one part, never across a cut.

Scoring is the same for every method: a method gives, for every user, a score to every test sample of every user
(higher = more likely that user). Genuine = the user's own test samples, impostor = everyone else's. AUC and EER per
user, then the mean over users.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from mouseauth.data import load_balabit
from mouseauth.metrics import auc, eer
from mouseauth.preprocess import clean

PARTS = ("train", "val", "test")
SHARES = (0.7, 0.2, 0.1)
DATASETS = ("balabit", "dfl")
COLUMNS = ["client_ts", "button", "state", "x", "y"]             # client_ts in seconds


# ---------------------------------------------------------------- raw events, per user, in time order
def _dfl_csv(f) -> pd.DataFrame:
    df = pd.read_csv(f, header=0, names=COLUMNS, dtype={"button": "category", "state": "category"}, on_bad_lines="skip")
    df[["client_ts", "x", "y"]] = df[["client_ts", "x", "y"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    df["client_ts"] = df["client_ts"] / 1000.0                     # DFL logs milliseconds
    return df


def user_recordings(dataset: str, root, users: int | None = None) -> Iterator[tuple[str, list[pd.DataFrame]]]:
    """Yields (user, [cleaned recording, ...]) one user at a time, recordings in time order.

    dfl      one CSV per recording, named by its start time: sorted names are time order.
    balabit  the training sessions of each user. Balabit gives no recording dates (every session's clock starts at 0), so
             sorted session names stand in for time order.
    """
    root = Path(root)
    if dataset == "dfl":
        files = sorted(root.glob("User*.zip"), key=lambda p: int(p.stem[4:]))[:users]
        if not files:
            raise FileNotFoundError(f"no DFL data in {root}; run scripts/download_data.sh dfl")
        for f in files:
            with zipfile.ZipFile(f) as z:
                names = sorted(i for i in z.namelist() if i.lower().endswith(".csv"))
                yield f.stem, [r for r in (clean(_dfl_csv(z.open(i))) for i in names) if len(r)]
    elif dataset == "balabit":
        by_user: dict[str, list] = {}
        for s in load_balabit(root):                               # training_files only; sorted by user, then session
            by_user.setdefault(s.user, []).append(clean(s.events[COLUMNS]))
        for u in list(by_user)[:users]:
            yield u, [r for r in by_user[u] if len(r)]
    else:
        raise ValueError(dataset)


def cut(recordings: list[pd.DataFrame], shares=SHARES) -> dict[str, list[pd.DataFrame]]:
    """Split one user's events 70/20/10 in time order. Returns {part: [recording pieces]}.

    A recording that straddles a cut is split there; its two pieces go to different parts.
    """
    n = np.array([len(r) for r in recordings])
    total, start = n.sum(), np.concatenate([[0], np.cumsum(n)])
    edges = np.round(np.cumsum([0, *shares]) * total).astype(int)
    out = {p: [] for p in PARTS}
    for p, lo, hi in zip(PARTS, edges[:-1], edges[1:]):
        for r, s in zip(recordings, start):
            a, b = max(lo - s, 0), min(hi - s, len(r))
            if a < b:
                out[p].append(r.iloc[a:b].reset_index(drop=True))
    return out


def spread(n: int, cap: int | None) -> np.ndarray:
    """Indices of at most `cap` items out of n, evenly spread (so a cap keeps the whole time span)."""
    if cap is None or n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).round().astype(int))


# ---------------------------------------------------------------- scoring
def score_users(scores: dict[str, np.ndarray], owner: np.ndarray, users: list[str]) -> dict:
    """scores[u] = user u's score for every test sample; owner = index (into users) of each test sample's real user."""
    per_user = {}
    for u, s in scores.items():
        y = (owner == users.index(u)).astype(int)
        if 0 < y.sum() < len(y):
            per_user[u] = {"auc": auc(y, s), "eer": eer(y, s)[0], "n_genuine": int(y.sum()),
                           "n_impostor": int(len(y) - y.sum())}
    a = np.array([v["auc"] for v in per_user.values()])
    e = np.array([v["eer"] for v in per_user.values()])
    return {"auc": float(a.mean()), "eer": float(e.mean()), "auc_median": float(np.median(a)),
            "eer_median": float(np.median(e)), "n_users": len(per_user), "per_user": per_user}
