import numpy as np
import pandas as pd

import mouse_maps as MM


def _rec(n=250, state="Move", button="NoButton"):
    return pd.DataFrame({"client_ts": np.arange(n) * 0.1, "button": button, "state": state,
                         "x": np.arange(n) * 10, "y": 100})


def test_segments_are_100_events_and_drop_the_remainder():
    s = MM.segments(_rec())
    assert s.shape == (2, 100, 5) and len(MM.segments(_rec(99))) == 0
    assert np.isclose(s[1, 0, 0], 1000 / 2490)                    # share of the recording's largest x


def test_speed_colour_follows_equations_1_and_2():
    s = MM.segments(_rec())                                       # 10 px per 0.1 s = 100 px/s -> 25.5
    assert np.allclose(s[0, 1:, 2], 25.5)
    fast = _rec()
    fast["x"] *= 1000
    assert MM.segments(fast)[0, 1:, 2].max() == 255               # capped at 1000 px/s


def test_stay_is_marked_after_a_long_pause():
    d = _rec()
    d.loc[50:, "client_ts"] += MM.STAY_S
    assert np.flatnonzero(MM.segments(d)[0, :, 4]).tolist() == [50]


def test_faster_is_darker_and_rotation_turns_the_drawing():
    slow, fast = MM.segments(_rec())[0], MM.segments(_rec())[0]
    fast[:, 2] = 250
    red = lambda im: int(im[(im[..., 1] == 0)][:, 0].mean())
    assert red(MM.draw(fast)) < red(MM.draw(slow))
    rows = lambda im: np.ptp(np.flatnonzero((im[..., 1] == 0).any(1)))
    assert rows(MM.draw(slow, 60)) > rows(MM.draw(slow)) + 10     # a flat line becomes tilted


def test_augmentation_keeps_every_original_once_unturned():
    rows = np.array([3, 5, 9])
    src, angle = MM.plan_augmentation(rows, 10, np.random.default_rng(0))
    assert sorted(src[:3]) == [3, 5, 9] and (angle[:3] == 0).all() and len(src) == 10
    assert (np.abs(angle) <= 60).all() and (angle[3:] != 0).all()
