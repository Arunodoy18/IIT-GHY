"""Train and save the models used by the notebook and the report (Balabit, paper split, seed 0).

    .venv/bin/python scripts/train_demo_models.py
"""
import json
from dataclasses import asdict
from pathlib import Path

from mouseauth.cli import _cached_windows
from mouseauth.protocols import split_paper
from mouseauth.train import TrainConfig, save_model, train_extractor

SEED, WINDOW, STRIDE = 0, 160, 32
OUT = Path("models")
OUT.mkdir(exist_ok=True)

ws = _cached_windows(Path("data/balabit"), WINDOW, STRIDE, test=False)
users = sorted(set(ws.user))
idx = {u: i for i, u in enumerate(users)}
ext_mask, _, _ = split_paper(ws, SEED)
train = ws.subset(ext_mask)
y = [idx[u] for u in train.user]

for variant in ["full", "lstm", "full_noskip"]:
    print(f"== {variant}")
    import numpy as np
    model, hist = train_extractor(train.X, np.array(y), len(users), variant, TrainConfig(), SEED, verbose=False)
    save_model(OUT / f"balabit_paper_{variant}_seed{SEED}.pt", model, variant, users, TrainConfig(),
               meta={"dataset": "balabit", "split": "paper", "seed": SEED, "window": WINDOW, "stride": STRIDE})
    (OUT / f"balabit_paper_{variant}_seed{SEED}_history.json").write_text(json.dumps(asdict(hist)))
    print(f"   epochs {len(hist.val_loss)}  best val_acc {max(hist.val_acc):.3f}")
