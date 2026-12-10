import numpy as np
import pandas as pd
import torch

from mouseauth.metrics import eer
from mouseauth.models import VARIANTS, FeatureExtractor, count_params
from mouseauth.preprocess import N_FEATURES, clean, event_features, make_windows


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
