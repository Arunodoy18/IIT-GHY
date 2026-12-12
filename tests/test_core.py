import numpy as np
import pandas as pd
import torch

from mouseauth.metrics import eer
from mouseauth.models import VARIANTS, FeatureExtractor, count_params
from mouseauth.preprocess import N_FEATURES, WindowSet, clean, event_features, make_windows
from mouseauth.protocols import TUNE_GRID, _hold_out_sessions, _split_sessions, run_session
from mouseauth.train import TrainConfig


def _events(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "record_ts": np.arange(n) * 0.05, "client_ts": np.arange(n) * 0.05,
        "button": ["NoButton"] * n, "state": ["Move"] * n,
        "x": rng.integers(0, 1900, n), "y": rng.integers(0, 1000, n),
    })


def test_clean_drops_invalid_coords_and_duplicates():
    df = _events(10)
    df.loc[3, "x"] = 65535
    df = pd.concat([df, df.iloc[[5]]])
    out = clean(df)
    assert (out["x"] < 10_000).all() and len(out) == 9


def test_features_and_windows_shapes():
    f = event_features(clean(_events(400)))
    assert f.shape == (400, N_FEATURES) and np.isfinite(f).all()
    assert make_windows(f, 160).shape == (2, 160, N_FEATURES)
    assert make_windows(f[:100], 160).shape[0] == 0
    assert make_windows(f[:100], 160, pad_short=True).shape == (1, 160, N_FEATURES)


def test_all_variants_forward():
    x = torch.randn(4, 160, N_FEATURES)
    for name, kw in VARIANTS.items():
        m = FeatureExtractor(N_FEATURES, 10, **kw)
        assert m(x).shape == (4, 10), name
        assert m.embed(x).shape == (4, 128), name


def test_full_model_size_close_to_paper():
    # paper Table 3: 114.4k parameters for the feature extractor
    n = count_params(FeatureExtractor(N_FEATURES, 10, **VARIANTS["full"]))
    assert 90_000 < n < 140_000, n


def test_eer_perfect_and_random():
    y = np.array([1] * 50 + [0] * 50)
    assert eer(y, y.astype(float))[0] == 0.0
    assert abs(eer(y, np.random.default_rng(0).random(100))[0] - 0.5) < 0.2


def _fake_windows():
    rng = np.random.default_rng(0)
    user = np.repeat(["a", "b"], 60)
    session = np.array([f"{u}{i // 10}" for u in "ab" for i in range(60)])       # 6 sessions per user, 10 windows each
    X = rng.normal(size=(120, 160, N_FEATURES)).astype(np.float32)
    return WindowSet(X, user, session, np.full(120, -1))


def test_held_out_sessions_are_whole_and_per_user():
    ws = _fake_windows()
    ext, fit, test = _split_sessions(ws, np.random.default_rng(0))
    val = _hold_out_sessions(ws, ext, np.random.default_rng(0))
    assert val < ext and not val & (fit | test)
    assert {v[0] for v in val} == {"a", "b"}


def test_tuning_picks_lowest_validation_loss():
    res = run_session(_fake_windows(), "full_noskip", TrainConfig(epochs=1, device="cpu"), 0, verbose=False, tune=True)
    assert len(res["tuning"]) == len(TUNE_GRID)
    assert min(res["history"].val_loss) == min(t["val_loss"] for t in res["tuning"])
