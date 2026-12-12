"""Training the shared feature extractor (paper Section 5.3 hyper-parameters)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .models import VARIANTS, FeatureExtractor


@dataclass
class TrainConfig:
    hidden: int = 128
    conv_channels: int = 32
    embed_dim: int = 128
    lr: float = 0.002
    batch_size: int = 64
    epochs: int = 100
    patience: int = 5
    val_fraction: float = 0.1
    weight_decay: float = 0.01          # AdamW default
    dropout: float = 0.0                # on the embedding, before the classification head
    device: str = "auto"


@dataclass
class TrainHistory:
    train_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    grad_norm: list = field(default_factory=list)   # per-step L2 norm (paper Fig. 9)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _loader(X, y, batch_size, shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=batch_size, shuffle=shuffle)


def train_extractor(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    variant: str = "full",
    cfg: TrainConfig | None = None,
    seed: int = 0,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    verbose: bool = True,
) -> tuple[FeatureExtractor, TrainHistory]:
    """Train with a user-classification head; early stopping on validation loss."""
    cfg = cfg or TrainConfig()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = pick_device(cfg.device)

    if X_val is None:
        idx = rng.permutation(len(X))
        n_val = max(1, int(len(X) * cfg.val_fraction))
        X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]
        X, y = X[idx[n_val:]], y[idx[n_val:]]

    model = FeatureExtractor(
        X.shape[2], n_classes, cfg.hidden, cfg.conv_channels, cfg.embed_dim, dropout=cfg.dropout, **VARIANTS[variant]
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train_dl = _loader(X, y.astype(np.int64), cfg.batch_size, True)
    val_dl = _loader(X_val, y_val.astype(np.int64), 512, False)

    hist = TrainHistory()
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(cfg.epochs):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            gn = torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
            hist.grad_norm.append(float(gn))
            opt.step()
            tot += loss.item() * len(xb)
            correct += int((logits.argmax(1) == yb).sum())
            n += len(xb)
        hist.train_loss.append(tot / n)
        hist.train_acc.append(correct / n)

        vl, va = _evaluate(model, val_dl, loss_fn, device)
        hist.val_loss.append(vl)
        hist.val_acc.append(va)
        if verbose:
            print(f"  epoch {epoch + 1:3d}  loss {tot / n:.4f}  acc {correct / n:.3f}  val_loss {vl:.4f}  val_acc {va:.3f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def _evaluate(model, dl, loss_fn, device):
    model.eval()
    tot, correct, n = 0.0, 0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        tot += float(loss_fn(logits, yb)) * len(xb)
        correct += int((logits.argmax(1) == yb).sum())
        n += len(xb)
    return tot / n, correct / n


@torch.no_grad()
def embed(model: FeatureExtractor, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = [model.embed(torch.from_numpy(X[i : i + batch_size]).to(device)).cpu().numpy() for i in range(0, len(X), batch_size)]
    return np.concatenate(out) if out else np.empty((0, model.fuse[0].out_features), np.float32)


def save_model(path, model: FeatureExtractor, variant: str, users: list, cfg: TrainConfig, meta: dict | None = None) -> None:
    """Save a trained extractor with everything needed to rebuild it."""
    torch.save({
        "variant": variant, "users": list(users), "config": cfg.__dict__,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }, path)


def load_model(path, device: str = "auto") -> tuple[FeatureExtractor, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    from .preprocess import N_FEATURES
    model = FeatureExtractor(N_FEATURES, len(ckpt["users"]), cfg.hidden, cfg.conv_channels, cfg.embed_dim, **VARIANTS[ckpt["variant"]])
    model.load_state_dict(ckpt["state_dict"])
    model.to(pick_device(device)).eval()
    return model, ckpt
