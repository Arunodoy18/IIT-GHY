import io

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import session_images as S


def test_standard_cnn_matches_table_1():
    m = S.build_model("standard_cnn", size=250, channels=1)
    assert sum(p.numel() for p in m.parameters()) == 55_340_802


def test_all_models_run_at_110():
    for name in S.SETTINGS:
        assert S.build_model(name, pretrained=False)(torch.zeros(1, 3, 110, 110)).shape == (1, 2)


def _events(n=300):
    r = np.random.default_rng(0)
    return pd.DataFrame({"state": r.choice(["Move", "Drag", "Pressed", "Released"], n),
                         "x": r.integers(0, 900, n), "y": r.integers(0, 900, n)})


def test_text_axes_match_matplotlib():
    """Our shortcut gives the same picture as handing matplotlib strings, which is what the authors' script does."""
    import matplotlib.pyplot as plt
    from PIL import Image
    e = _events()
    fig = plt.figure()
    axes = fig.add_gridspec(2, 2, hspace=0, wspace=0).subplots().ravel()
    for ax, state, c in zip(axes, ["Move", "Drag", "Pressed", "Released"], "gbry"):
        p = e[e.state == state]
        x, y = p.x.astype(str).tolist(), p.y.astype(str).tolist()
        ax.plot(x, y, c=c) if state in ("Move", "Drag") else ax.scatter(x, y, c=c, marker="x")
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    want, got = np.asarray(Image.open(buf).convert("RGB")), S.draw_session(e)
    assert want.shape == got.shape and (want != got).mean() < 0.001


def test_splits():
    img = np.random.default_rng(0).integers(0, 255, (40, 60, 80, 3), dtype=np.uint8)
    legal = np.arange(40) % 2
    paper = S.twin_share(S.make_split(img, legal, "paper", 0, per_class=400))
    strict = S.make_split(img, legal, "session", 0, per_class=400)
    assert paper["same_session"] > 0.9
    assert S.twin_share(strict) == {"same_session": 0.0, "identical_image": 0.0}
    assert not set(strict["val"][2]) & (set(strict["train"][2]) | set(strict["test"][2]))


def test_grad_cam_shape():
    cam, cls, p = S.grad_cam(S.build_model("lenet"), torch.zeros(3, 110, 110, dtype=torch.uint8))
    assert cam.shape == (110, 110) and cls in (0, 1) and 0 <= p <= 1
