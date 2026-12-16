"""Szilagyi et al. (LINDI 2024): mouse actions -> 23 features -> one LSTM classifier per user (DFL dataset).

    python papers/szilagyi_2024/action_lstm.py --steps 10 --folds 1

split=paper    consecutive 20% of every user's actions is the test block; it slides through 5 folds. Sequences of n actions
               never cross a block edge, so no action is in both training and test.
split=random   sequences overlap (step 1) and are split at random. Not what the paper says it did; included because it shows
               how high the scores go when training and test share actions.

The paper keeps the epoch with the lowest loss on the *test* data. Both choices are reported from the same training run:
"by_val" (epoch chosen on validation data, the honest one) and "by_test" (the paper's rule).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn

from mouseauth.metrics import auc, eer
from mouseauth.train import pick_device

FEATURES = ["d", "dx", "dy", "dp", "speed", "speed_x", "speed_y", "v_mean", "vx_mean", "vy_mean", "acc", "acc_x", "acc_y",
            "a_mean", "ax_mean", "ay_mean", "jerk", "jerk_mean", "angle_sum", "angular_velocity", "n_points",
            "action_type", "button"]                              # Table II
DRAG, CLICK, MOVE = 0, 1, 2                                       # Eq. 25
MIN_EVENTS = 4
GAP_S = 10.0
MIN_DT = 0.001                                                    # seconds; repeated timestamps occur in the logs
PAPER = {  # Tables III, IV (means): precision, recall, F1, AUC, accuracy
    1: (0.248, 0.032, 0.045, 0.7842, 0.9672), 2: (0.656, 0.106, 0.149, 0.8583, 0.9671),
    5: (0.690, 0.447, 0.532, 0.9585, 0.9772), 10: (0.976, 0.952, 0.964, 0.9997, 0.9978),
    20: (0.994, 0.995, 0.995, 1.0000, 0.9997)}


# ---------------------------------------------------------------- events -> actions
def extract_actions(t, button, state, x, y) -> np.ndarray:
    """One session -> (actions, 23). t in seconds; button and state are string arrays."""
    keep = np.isin(state, ["Move", "Drag", "Pressed", "Released"]) & (x < 60_000) & (y < 60_000)
    t, button, state, x, y = (v[keep] for v in (t, button, state, x, y))
    n = len(t)
    if n < MIN_EVENTS:
        return np.empty((0, 23), np.float32)
    x, y, t = x.astype(float), y.astype(float), t.astype(float)
    press, release = state == "Pressed", state == "Released"
    after = np.append(state[1:], "Released")
    drag_press = press & (after != "Released")                    # press followed by movement: drag and drop
    cut = drag_press.copy()                                       # a drag starts at its press ...
    cut[1:] |= release[:-1]                                       # ... any action ends at a release
    cut[1:] |= (np.diff(t) > GAP_S) & (state[1:] == "Move") & (state[:-1] == "Move")
    cut[0] = True
    s = np.flatnonzero(cut)
    e = np.append(s[1:], n) - 1
    count = e - s + 1
    cs = lambda v: np.add.reduceat(v, s)                          # sum within each action

    has_press = cs(press.astype(int)) > 0
    kind = np.where(drag_press[s], DRAG, np.where(has_press, CLICK, MOVE))
    code = np.where(button == "Left", 1, np.where(button == "Right", 2, 0)) * press
    btn = np.maximum.reduceat(code, s)

    inside = ~cut                                                 # False on the first point of each action
    d = lambda v: np.where(inside, np.diff(v, prepend=v[:1]), 0.0)
    dt = np.where(inside, np.maximum(d(t), MIN_DT), 1.0)
    ddx, ddy = d(x), d(y)
    step = np.hypot(ddx, ddy)
    v, vx, vy = step / dt, np.abs(ddx) / dt, np.abs(ddy) / dt     # Eqs. 10-12, 0 at the first point
    a, ax, ay = d(v) / dt, d(vx) / dt, d(vy) / dt
    jerk = d(a) / dt
    theta = np.where(inside, np.arctan2(ddy, ddx), 0.0)
    second = np.zeros(n, bool)
    second[s[count > 1] + 1] = True
    dtheta = np.where(inside & ~second, np.diff(theta, prepend=0.0), 0.0) / dt

    T = np.maximum(t[e] - t[s], MIN_DT)
    m = np.maximum(count - 1, 1)
    dp = cs(step)
    ex, ey = np.abs(x[e] - x[s]), np.abs(y[e] - y[s])
    acc = (v[e] - v[s]) / T
    out = np.stack([np.hypot(ex, ey), ex, ey, dp, dp / T, ex / T, ey / T, cs(v) / m, cs(vx) / m, cs(vy) / m,
                    acc, (vx[e] - vx[s]) / T, (vy[e] - vy[s]) / T, cs(a) / m, cs(ax) / m, cs(ay) / m,
                    acc / T, cs(jerk) / m, cs(theta), cs(dtheta) / m, count, kind, btn], 1)
    return out[count >= MIN_EVENTS].astype(np.float32)


def _read(f, ms: bool, chunk: int = 3_000_000):
    names = ["t", "button", "state", "x", "y"] if ms else ["_", "t", "button", "state", "x", "y"]
    df = pd.read_csv(f, header=0, names=names, dtype={"button": "category", "state": "category"}, on_bad_lines="skip")
    df[["t", "x", "y"]] = df[["t", "x", "y"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    # Some DFL logs hold tens of millions of events. Work in pieces that end at a button release, where an action always ends.
    ends = np.flatnonzero((df.state == "Released").to_numpy()) + 1
    out, lo = [], 0
    while lo < len(df):
        hi = len(df)
        if hi - lo > chunk:
            k = np.searchsorted(ends, lo + chunk, side="right") - 1       # last release inside the piece
            if k < 0 or ends[k] <= lo:
                k += 1                                                    # none: run on to the next one
            hi = ends[k] if k < len(ends) else hi
        c = df.iloc[lo:hi]
        out.append(extract_actions(c.t.to_numpy(float) / (1000 if ms else 1), c.button.to_numpy(str), c.state.to_numpy(str),
                                   c.x.to_numpy(float), c.y.to_numpy(float)))
        lo = hi
    return np.concatenate(out) if out else np.empty((0, 23), np.float32)


def load_actions(root, dataset: str, cache_dir="data/cache") -> dict[str, np.ndarray]:
    """{user: (actions, 23)} in recording order."""
    cache = Path(cache_dir) / f"actions_{dataset}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {u: z[u] for u in z.files}
    root, out = Path(root), {}
    if dataset == "dfl":                                          # UserN.zip, read without unpacking (4.8 GB)
        for f in sorted(root.glob("User*.zip"), key=lambda p: int(p.stem[4:])):
            with zipfile.ZipFile(f) as z:
                names = sorted(i for i in z.namelist() if i.lower().endswith(".csv"))      # names are timestamps
                out[f.stem] = np.concatenate([_read(z.open(i), True) for i in names])
            print(f"{f.stem}: {len(out[f.stem])} actions", flush=True)
    else:
        for d in sorted((root / "training_files").iterdir()):
            out[d.name] = np.concatenate([_read(f, False) for f in sorted(d.iterdir())])
    if not out:
        raise FileNotFoundError(f"no {dataset} data in {root}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


# ---------------------------------------------------------------- splits
def make_sequences(actions: dict, n: int, fold: int, split: str, seed: int, folds: int = 5):
    """Start positions of every n-action sequence in the concatenated action table.

    Returns table, {"train"/"val"/"test": (starts, owner index)}, row mask of training actions, user names.
    """
    users = list(actions)
    table = np.concatenate([actions[u] for u in users])
    rng = np.random.default_rng(seed)
    parts = {k: ([], []) for k in ("train", "val", "test")}
    train_rows = np.zeros(len(table), bool)
    base = 0

    def add(part, starts, u):
        parts[part][0].append(starts)
        parts[part][1].append(np.full(len(starts), u))

    for ui, u in enumerate(users):
        N = len(actions[u])
        if split == "random":
            st = base + rng.permutation(max(N - n + 1, 0))
            a, b = round(0.72 * len(st)), round(0.8 * len(st))
            for part, s in [("train", st[:a]), ("val", st[a:b]), ("test", st[b:])]:
                add(part, s, ui)
            train_rows[base:base + N] = True
        else:
            lo, hi = N * fold // folds, N * (fold + 1) // folds
            blocks = [("test", lo, hi)]
            for l, h in [(0, lo), (hi, N)]:                       # last 10% of each training stretch: validation
                c = h - round(0.1 * (h - l))
                blocks += [("train", l, c), ("val", c, h)]
                train_rows[base + l:base + c] = True
            for part, l, h in blocks:
                add(part, base + np.arange(l, max(h - n + 1, l)), ui)
        base += N
    return table, {k: (np.concatenate(s), np.concatenate(o)) for k, (s, o) in parts.items()}, train_rows, users


def normalise(table, train_rows):
    """Signed log, then standardise with training rows only (the paper does not mention scaling)."""
    z = np.sign(table) * np.log1p(np.abs(table))
    mu, sd = z[train_rows].mean(0), z[train_rows].std(0)
    return ((z - mu) / np.maximum(sd, 1e-6)).astype(np.float32)


# ---------------------------------------------------------------- model (Fig. 1)
class ActionLSTM(nn.Module):
    """3 x LSTM(128) -> average over time -> 2 x [Dense(64) ReLU, Dropout 0.2] -> 2 classes."""

    def __init__(self, n_features=23):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 128, num_layers=3, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, x):
        return self.head(self.lstm(x)[0].mean(1))


def _scores(p: np.ndarray, y: np.ndarray) -> dict:
    pred = (p > 0.5).astype(int)
    P, R, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(P), "recall": float(R), "f1": float(f1), "auc": float(auc(y, p)),
            "accuracy": float((pred == y).mean()), "eer": float(eer(y, p)[0]),
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def train_user(table, parts, user: int, n: int, device, seed, epochs=100, patience=10, batch=2048, lr=1e-3, checks=1,
               stop_on=("val", "test"), return_scores=False):
    """Binary classifier "is this user `user`?", everyone else negative. `table` is a tensor on `device`.

    Training stops once no loss named in `stop_on` has improved for `patience` checks. return_scores=True adds the
    test-set probabilities of the epoch chosen on validation data ("scores").

    Validation and test loss are measured `checks` times per pass over the training data; `patience` counts those checks.
    """
    amp = torch.autocast("cuda", torch.float16, enabled=device.type == "cuda")      # half precision: faster on a GPU
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    torch.manual_seed(seed)
    win = torch.arange(n, device=device)
    D = {k: (torch.from_numpy(s).to(device), torch.from_numpy((o == user).astype(np.int64)).to(device))
         for k, (s, o) in parts.items()}
    model = ActionLSTM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def predict(part):
        model.eval()
        s, y = D[part]
        with torch.no_grad(), amp:
            z = torch.cat([model(table[i[:, None] + win]) for i in s.split(16384)]).float()
            return F.cross_entropy(z, y).item(), z.softmax(1)[:, 1]

    best = {"val": (np.inf, None, 0), "test": (np.inf, None, 0)}
    s, y = D["train"]
    for ep in range(1, epochs * checks + 1):
        if (ep - 1) % checks == 0:                                # new pass: every sequence is used once per pass
            pieces = torch.randperm(len(s), device=device).tensor_split(checks)
        model.train()
        for b in pieces[(ep - 1) % checks].split(batch):
            with amp:
                loss = F.cross_entropy(model(table[s[b][:, None] + win]).float(), y[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        lv, _ = predict("val")
        lt, pt = predict("test")
        for k, l in (("val", lv), ("test", lt)):
            if l < best[k][0]:
                best[k] = (l, pt.cpu().numpy(), ep)
        if patience and ep - max(best[k][2] for k in stop_on) >= patience:
            break
    yt = D["test"][1].cpu().numpy()
    out = {f"by_{k}": {**_scores(best[k][1], yt), "epoch": best[k][2] / checks} for k in best} | {"epochs_run": ep / checks}
    return out | ({"scores": best["val"][1]} if return_scores else {})


METRICS = ["precision", "recall", "f1", "auc", "accuracy", "eer"]


def summarise(out) -> pd.DataFrame:
    """Mean over users and folds for every finished setting in folder `out`."""
    rows = []
    for f in Path(out).glob("*_user*.json"):
        r = json.loads(f.read_text())
        for pick in ("by_val", "by_test"):
            rows.append({**{k: r[k] for k in ("dataset", "split", "steps", "fold", "user")}, "epoch_choice": pick,
                         **{m: r[pick][m] for m in METRICS}})
    if not rows:
        return pd.DataFrame()
    g = pd.DataFrame(rows).groupby(["dataset", "split", "steps", "epoch_choice"])
    return g[METRICS].mean().join(g.size().rename("models")).reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["dfl", "balabit"], default="dfl")
    p.add_argument("--data", default=None)
    p.add_argument("--steps", default="1,2,5,10,20")
    p.add_argument("--folds", type=int, default=1, help="how many of the 5 folds to run")
    p.add_argument("--split", choices=["paper", "random"], default="paper")
    p.add_argument("--users", type=int, default=None, help="only the first N users (quick test)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10, help="stop after N checks without improvement; 0 = never")
    p.add_argument("--checks", type=int, default=4, help="validation/test checks per pass over the training data")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--max-actions", type=int, default=None, help="keep only the first N actions per user (quick test)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/szilagyi_2024")
    a = p.parse_args()
    device, out = pick_device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    actions = load_actions(a.data or f"data/{a.dataset}", a.dataset)
    if a.max_actions:
        actions = {u: v[: a.max_actions] for u, v in actions.items()}
    print(f"{a.dataset}: {len(actions)} users, {sum(map(len, actions.values()))} actions", flush=True)
    settings = {"epochs": a.epochs, "patience": a.patience, "batch": a.batch, "checks": a.checks, "max_actions": a.max_actions}
    for n in map(int, a.steps.split(",")):
        for fold in range(a.folds):
            table = parts = None
            for ui, u in enumerate(list(actions)[: a.users]):
                f = out / f"{a.dataset}_{a.split}_n{n}_fold{fold}_user{ui}.json"
                if f.exists() and json.loads(f.read_text())["settings"] == settings:
                    continue
                if table is None:
                    table, parts, rows, _ = make_sequences(actions, n, fold, a.split, fold)
                    table = torch.from_numpy(normalise(table, rows)).to(device)
                t0 = time.time()
                r = train_user(table, parts, ui, n, device, fold, a.epochs, a.patience, a.batch, checks=a.checks)
                r |= {"dataset": a.dataset, "split": a.split, "steps": n, "fold": fold, "user": u, "settings": settings,
                      "seconds": time.time() - t0}
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(r))
                tmp.replace(f)
                v = r["by_val"]
                print(f"{a.split} n={n:2d} fold {fold} {u:7s} AUC {v['auc']:.4f}  F1 {v['f1']:.3f}  EER {v['eer']:.3f}  "
                      f"({r['epochs_run']:g} epochs, {r['seconds']:.0f}s)", flush=True)
    print(summarise(out).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
