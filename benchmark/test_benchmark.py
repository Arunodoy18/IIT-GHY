import numpy as np
import pandas as pd

from benchmark.methods.szilagyi import sequence_starts
from benchmark.protocol import cut, score_users, spread


def _rec(n, start):
    return pd.DataFrame({"client_ts": np.arange(n) * 0.01, "button": "NoButton", "state": "Move",
                         "x": np.arange(start, start + n), "y": 0})


def test_cut_is_70_20_10_in_time_order_without_overlap():
    recs = [_rec(n, s) for n, s in [(300, 0), (450, 300), (250, 750)]]       # x numbers every event 0..999 in order
    parts = cut(recs)
    got = {p: np.concatenate([r.x.to_numpy() for r in v]) for p, v in parts.items()}
    assert [len(got[p]) for p in ("train", "val", "test")] == [700, 200, 100]
    assert (np.concatenate([got["train"], got["val"], got["test"]]) == np.arange(1000)).all()
    assert [len(r) for r in parts["train"]] == [300, 400]                     # recording 2 is split at the cut


def test_spread_keeps_the_whole_span():
    assert spread(5, None).tolist() == [0, 1, 2, 3, 4]
    i = spread(1000, 10)
    assert len(i) == 10 and i[0] == 0 and i[-1] == 999


def test_sequences_stay_inside_one_piece_and_part():
    piece = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    part = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    assert sequence_starts(piece, part, 3).tolist() == [0, 3, 4, 7]


def test_score_users():
    owner = np.array([0, 0, 1, 1])
    r = score_users({"a": np.array([.9, .8, .1, .2]), "b": np.array([.9, .8, .1, .2])}, owner, ["a", "b"])
    assert r["per_user"]["a"]["auc"] == 1 and r["per_user"]["b"]["auc"] == 0 and r["auc"] == 0.5
