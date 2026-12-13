import numpy as np
import torch

from mouseauth.action_lstm import CLICK, DRAG, FEATURES, MOVE, ActionLSTM, _read, extract_actions, make_sequences


def _session(rows):
    t, b, s, x, y = zip(*rows)
    return np.array(t, float), np.array(b), np.array(s), np.array(x, float), np.array(y, float)


def test_segmentation_and_features():
    N, L = "NoButton", "Left"
    rows = [(i * 0.1, N, "Move", 3 * i, 4 * i) for i in range(5)]                      # move straight, 5 px per 0.1 s
    rows += [(0.5, L, "Pressed", 12, 16), (0.6, L, "Released", 12, 16)]                # ... and click
    rows += [(1.0 + i * 0.1, N, "Move", i, 0) for i in range(4)]                       # plain move
    rows += [(20.0 + i * 0.1, N, "Move", i, 0) for i in range(4)]                      # after a gap of more than 10 s
    rows += [(21, L, "Pressed", 5, 5), (21.1, N, "Drag", 6, 5), (21.2, N, "Drag", 7, 5), (21.3, L, "Released", 8, 5)]
    f = extract_actions(*_session(rows))
    g = lambda i, name: f[i, FEATURES.index(name)]
    assert f.shape == (4, 23) and np.isfinite(f).all()
    assert [g(i, "action_type") for i in range(4)] == [CLICK, MOVE, MOVE, DRAG]
    assert [g(i, "button") for i in range(4)] == [1, 0, 0, 1]
    assert [g(i, "n_points") for i in range(4)] == [7, 4, 4, 4]
    assert np.isclose(g(0, "d"), 20) and np.isclose(g(0, "dp"), 20) and np.isclose(g(0, "speed"), 20 / 0.6)
    assert np.isclose(g(3, "v_mean"), 10) and np.isclose(g(3, "angle_sum"), 0)


def test_paper_split_shares_no_actions():
    acts = {u: np.zeros((k, 23), np.float32) for u, k in [("a", 203), ("b", 97)]}
    for fold in range(5):
        _, parts, rows, _ = make_sequences(acts, 10, fold, "paper", 0)
        used = {k: set((s[:, None] + np.arange(10)).ravel()) for k, (s, _) in parts.items()}
        assert not used["test"] & (used["train"] | used["val"]) and not used["train"] & used["val"]
        assert used["train"] <= set(np.flatnonzero(rows))
        for k, (s, o) in parts.items():                                                 # no sequence mixes users
            assert ((s + 9 < 203) == (o == 0)).all() and ((s >= 203) == (o == 1)).all()


def test_model_shape():
    assert ActionLSTM()(torch.zeros(3, 10, 23)).shape == (3, 2)


def test_reading_in_pieces_changes_nothing(tmp_path):
    r = np.random.default_rng(0)
    lines, t = ["client timestamp,button,state,x,y"], 0
    for _ in range(60):
        states = ["Move"] * r.integers(0, 30) + ["Pressed"] + ["Drag"] * r.integers(0, 6) + ["Released"]
        for s in states:
            t += int(r.integers(1, 40))
            lines.append(f"{t},{'Left' if s in ('Pressed', 'Released') else 'NoButton'},{s},{r.integers(0, 900)},{r.integers(0, 900)}")
    f = tmp_path / "log.csv"
    f.write_text("\n".join(lines))
    whole = _read(f, True)
    assert len(whole) > 40
    for chunk in (5, 50, 333):
        assert np.array_equal(whole, _read(f, True, chunk))
