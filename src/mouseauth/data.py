"""Loading the Balabit Mouse Dynamics Challenge dataset.

Layout (https://github.com/balabit/Mouse-Dynamics-Challenge):
    training_files/<user>/<session>   genuine sessions of each user
    test_files/<user>/<session>       sessions claimed to be <user>
    public_labels.csv                 filename,is_illegal for 816 test sessions
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ["record_ts", "client_ts", "button", "state", "x", "y"]


@dataclass
class Session:
    user: str           # claimed user (folder name)
    session_id: str
    split: str          # "train" or "test"
    events: pd.DataFrame
    is_illegal: int | None = None  # only for labelled test sessions


def _read_session(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=0, names=COLUMNS)
    return df


def load_balabit(root: str | Path, include_test: bool = False) -> list[Session]:
    root = Path(root)
    if not (root / "training_files").is_dir():
        raise FileNotFoundError(f"{root} does not look like the Balabit dataset; run scripts/download_data.sh")

    sessions: list[Session] = []
    for user_dir in sorted((root / "training_files").iterdir()):
        if not user_dir.is_dir():
            continue
        for f in sorted(user_dir.iterdir()):
            sessions.append(Session(user_dir.name, f.name, "train", _read_session(f)))

    if include_test:
        labels = pd.read_csv(root / "public_labels.csv")
        label_map = dict(zip(labels["filename"], labels["is_illegal"]))
        for user_dir in sorted((root / "test_files").iterdir()):
            if not user_dir.is_dir():
                continue
            for f in sorted(user_dir.iterdir()):
                if f.name not in label_map:
                    continue  # unlabelled test sessions cannot be scored
                sessions.append(
                    Session(user_dir.name, f.name, "test", _read_session(f), int(label_map[f.name]))
                )
    return sessions
