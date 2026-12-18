"""Run every method on every dataset under the common protocol (see protocol.py and README.md).

    python -m benchmark.run --dataset balabit,dfl --method szilagyi,tao,ciaramella --device cuda

Steps, each saved so a rerun skips what is done:
  1. samples  read each user's events once, cut them 70/20/10, let every method build its samples from each part
              -> <cache>/bench_<dataset>_<method>.npz
  2. train    every method trains on the training part, uses the validation part to stop, scores the test part
              -> <out>/<dataset>_<method>.json   (per-user AUC and EER, and the test scores)
  3. table    <out>/summary.csv and summary.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mouseauth.train import pick_device

from .methods import METHODS
from .protocol import DATASETS, PARTS, SHARES, cut, score_users, user_recordings


def prepare(dataset, root, methods, cache, users=None, quick=False, log=print) -> None:
    """Step 1 for the methods whose samples are not cached yet. Reads the raw data once for all of them."""
    todo = [m for m in methods if not _cache(cache, dataset, m, quick).exists()]
    if not todo:
        return
    acc = {m: {} for m in todo}
    names, events = [], []
    for ui, (u, recs) in enumerate(user_recordings(dataset, root, users)):
        t0 = time.time()
        pieces = cut(recs)
        names.append(u)
        events.append([sum(map(len, pieces[p])) for p in PARTS])
        for m in todo:
            for pi, p in enumerate(PARTS):
                s = METHODS[m].samples(pieces[p], p, quick)
                n = len(s["X"])
                for k, v in s.items():
                    acc[m].setdefault(k, []).append(v)
                acc[m].setdefault("owner", []).append(np.full(n, ui))
                acc[m].setdefault("part", []).append(np.full(n, pi))
        log(f"{dataset} {u}: {sum(events[-1]):,} events -> train/val/test {events[-1]}  ({time.time() - t0:.0f}s)")
        del recs, pieces
    for m in todo:
        a = acc[m]
        X = METHODS[m].stack(sum(a["X"], [])) if m == "ciaramella" else np.concatenate(a["X"])
        arrays = {k: np.concatenate(v) for k, v in a.items() if k != "X"}
        f = _cache(cache, dataset, m, quick)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, X=X, users=np.array(names), events=np.array(events), **arrays)
        log(f"{dataset} {m}: {len(X):,} samples, train/val/test {np.bincount(arrays['part'], minlength=3).tolist()}")


def _cache(cache, dataset, method, quick):
    return Path(cache) / f"bench_{dataset}_{method}{'_quick' if quick else ''}.npz"


def evaluate(dataset, method, cache, out, device, seed=0, quick=False, log=print) -> dict:
    """Step 2 for one method on one dataset."""
    f = Path(out) / f"{dataset}_{method}.json"
    if f.exists():
        return json.loads(f.read_text())
    with np.load(_cache(cache, dataset, method, quick)) as z:
        data = {k: z[k] for k in z.files}
    users = data.pop("users").tolist()
    mod = METHODS[method]
    t0 = time.time()
    part_dir = Path(out) / "partial" / f"{dataset}_{method}"        # one file per finished user: survives a disconnect
    if "done" in mod.run.__code__.co_varnames:
        part_dir.mkdir(parents=True, exist_ok=True)
        done = {u: np.load(part_dir / f"{u}.npy") for u in users if (part_dir / f"{u}.npy").exists()}
        if done:
            log(f"  reusing {len(done)} finished users")
        save = lambda u, s: np.save(part_dir / f"{u}.npy", np.asarray(s, np.float32))
        scores, owner = mod.run(data, users, device, seed, quick, log, done=done, save=save)
    else:
        scores, owner = mod.run(data, users, device, seed, quick, log)
    eps = mod.events_per_sample(data) if hasattr(mod, "events_per_sample") else mod.EVENTS_PER_SAMPLE
    r = {"dataset": dataset, "method": method, "name": mod.NAME, "seed": seed, "quick": quick,
         "seconds": time.time() - t0, "events_per_sample": eps, "split": dict(zip(PARTS, SHARES)),
         "rows": dict(zip(PARTS, np.bincount(data["part"], minlength=3).tolist())), "test_samples": len(owner),
         "events": dict(zip(PARTS, data["events"].sum(0).tolist())),
         **score_users(scores, owner, users),
         "test_owner": owner.tolist(), "scores": {u: np.asarray(s, float).round(6).tolist() for u, s in scores.items()}}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(r))
    tmp.replace(f)
    return r


def summarise(out) -> pd.DataFrame:
    """Step 3: one row per dataset and method."""
    rows = []
    for f in sorted(Path(out).glob("*_*.json")):
        r = json.loads(f.read_text())
        rows.append({"dataset": r["dataset"], "method": r["name"], "AUC": r["auc"], "EER": r["eer"],
                     "AUC median": r["auc_median"], "EER median": r["eer_median"], "users": r["n_users"],
                     "test samples": r["test_samples"], "events per sample": round(r["events_per_sample"]),
                     "minutes": round(r["seconds"] / 60, 1)})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["dataset", "AUC"], ascending=[True, False]).reset_index(drop=True)
        df.to_csv(Path(out) / "summary.csv", index=False)
        per_user = []
        for f in sorted(Path(out).glob("*_*.json")):
            r = json.loads(f.read_text())
            per_user += [{"dataset": r["dataset"], "method": r["method"], "user": u, "AUC": v["auc"], "EER": v["eer"]}
                         for u, v in r["per_user"].items()]
        pd.DataFrame(per_user).to_csv(Path(out) / "per_user.csv", index=False)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="balabit,dfl")
    p.add_argument("--method", default="szilagyi,tao,ciaramella,durmaz")
    p.add_argument("--data", default="data", help="folder holding balabit/ and dfl/")
    p.add_argument("--cache", default="data/cache")
    p.add_argument("--out", default="results/benchmark")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--users", type=int, default=None, help="only the first N users (quick test)")
    p.add_argument("--quick", action="store_true", help="tiny samples and one epoch: checks that everything runs")
    a = p.parse_args()
    device = pick_device(a.device)
    methods = a.method.split(",")
    for d in a.dataset.split(","):
        assert d in DATASETS, d
        prepare(d, Path(a.data) / d, methods, a.cache, a.users, a.quick)
        for m in methods:
            print(f"--- {d}: {METHODS[m].NAME}", flush=True)
            r = evaluate(d, m, a.cache, a.out, device, a.seed, a.quick, lambda s: print(s, flush=True))
            print(f"=== {d} {m}: AUC {r['auc']:.4f}  EER {r['eer']:.4f}  ({r['n_users']} users)", flush=True)
    print(summarise(a.out).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
