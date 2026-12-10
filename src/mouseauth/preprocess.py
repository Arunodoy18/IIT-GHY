"""Cleaning, per-event features and fixed-size windowing.

The paper only says data were "cleaned, transformed and formatted" and windowed by
number of mouse actions. The concrete choices here are ours (see docs/gaps.md, Gap 1).

Per-event feature vector (F = 12):
    0 dx, 1 dy            displacement since previous event (pixels)
    2 dt                  time since previous event (ms, client timestamp, capped)
    3 vx, 4 vy            velocity (px/s)
    5..10 state one-hot   Move, Drag, Pressed, Released, Up, Down
    11 right button flag
Continuous features use a signed log1p transform, which needs no fitted statistics
(so no train/test leakage) and tames heavy-tailed speeds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STATES = ["Move", "Drag", "Pressed", "Released", "Up", "Down"]
N_FEATURES = 5 + len(STATES) + 1

MAX_COORD = 10_000      # Balabit uses 65535 as an invalid-coordinate marker
MAX_DT_S = 2.0          # idle gaps longer than this are capped
MIN_DT_S = 0.001        # floor used only when computing velocity


def clean(events: pd.DataFrame) -> pd.DataFrame:
    df = events.copy()
    df = df[(df["x"] < MAX_COORD) & (df["y"] < MAX_COORD)]
    # exact repeats (same time, same action, same position) carry no information
    df = df.drop_duplicates(subset=["client_ts", "button", "state", "x", "y"])
    df = df.sort_values("client_ts", kind="stable").reset_index(drop=True)
    return df


def _slog(v: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.log1p(np.abs(v))


def event_features(df: pd.DataFrame) -> np.ndarray:
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    t = df["client_ts"].to_numpy(dtype=np.float64)

    dx = np.diff(x, prepend=x[:1])
    dy = np.diff(y, prepend=y[:1])
    dt = np.clip(np.diff(t, prepend=t[:1]), 0.0, MAX_DT_S)
    safe_dt = np.maximum(dt, MIN_DT_S)
    vx, vy = dx / safe_dt, dy / safe_dt

    feats = np.zeros((len(df), N_FEATURES), dtype=np.float32)
    feats[:, 0] = _slog(dx)
    feats[:, 1] = _slog(dy)
    feats[:, 2] = np.log1p(dt * 1000.0)
    feats[:, 3] = _slog(vx)
    feats[:, 4] = _slog(vy)
    state_idx = df["state"].map({s: i for i, s in enumerate(STATES)}).to_numpy()
    valid = ~pd.isna(state_idx)
    feats[np.nonzero(valid)[0], 5 + state_idx[valid].astype(int)] = 1.0
    feats[:, 5 + len(STATES)] = (df["button"].to_numpy() == "Right").astype(np.float32)
    return feats


def make_windows(feats: np.ndarray, window: int, stride: int | None = None, pad_short: bool = False) -> np.ndarray:
    """Cut a session into windows of `window` events. Windows never cross sessions."""
    stride = stride or window
    n = len(feats)
    if n < window:
        if not pad_short or n == 0:
            return np.empty((0, window, feats.shape[1]), dtype=np.float32)
        pad = np.zeros((window - n, feats.shape[1]), dtype=np.float32)
        return np.concatenate([pad, feats])[None]
    starts = range(0, n - window + 1, stride)
    return np.stack([feats[s : s + window] for s in starts]).astype(np.float32)


@dataclass
class WindowSet:
    X: np.ndarray            # (N, T, F)
    user: np.ndarray         # (N,) claimed user name
    session: np.ndarray      # (N,) session id
    is_illegal: np.ndarray   # (N,) -1 for training sessions, else 0/1

    def subset(self, mask: np.ndarray) -> "WindowSet":
        return WindowSet(self.X[mask], self.user[mask], self.session[mask], self.is_illegal[mask])

    def __len__(self) -> int:
        return len(self.X)


def build_windows(sessions, window: int = 160, stride: int | None = None, pad_short: bool = False) -> WindowSet:
    Xs, users, sids, illegal = [], [], [], []
    for s in sessions:
        w = make_windows(event_features(clean(s.events)), window, stride, pad_short)
        if len(w) == 0:
            continue
        Xs.append(w)
        users += [s.user] * len(w)
        sids += [s.session_id] * len(w)
        illegal += [-1 if s.is_illegal is None else s.is_illegal] * len(w)
    return WindowSet(
        np.concatenate(Xs) if Xs else np.empty((0, window, N_FEATURES), np.float32),
        np.array(users),
        np.array(sids),
        np.array(illegal),
    )
