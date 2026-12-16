"""Ciaramella et al. (ICMLA 2022): Balabit test sessions drawn as images, classified legal / illegal by a CNN.

    python papers/ciaramella_2022/session_images.py --model vgg16 --split paper

Follows the paper and the authors' script (github.com/vigimella/mouse-dynamics-plot-generation); the code here is new.

split=paper    augment every session image, then split the *augmented images* 80/20 at random (as the paper describes).
               Copies of one session land in both training and test.
split=session  split the 816 sessions 80/20 first, then augment each side. No session is on both sides.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn

from mouseauth.data import load_balabit
from mouseauth.metrics import auc, eer
from mouseauth.train import pick_device

SIZE = 110                                                       # Table III, "110x3"
SETTINGS = {"lenet": (64, 30), "alexnet": (64, 30), "standard_cnn": (32, 25), "vgg16": (32, 30),          # batch, epochs
            "vgg16_imagenet": (32, 30)}                          # same network, conv layers start from ImageNet weights
LR = 1e-4
PER_CLASS = 8000                                                 # augmented images per class
KINDS = ["shift_x", "shift_y", "flip", "rotate", "brightness", "zoom"]
PER_KIND = 9                                                     # images per kind and session -> pool of 54 per session
PAPER = {  # Table IV: accuracy, AUC
    "lenet": (0.6431, 0.6752), "alexnet": (0.7850, 0.8573), "standard_cnn": (0.8400, 0.9245), "vgg16": (0.9047, 0.9563),
    "vgg16_imagenet": (0.9047, 0.9563)}


# ---------------------------------------------------------------- images
def draw_session(events, as_text: bool = True, dpi: int | None = None) -> np.ndarray:
    """2x2 panel image (move, drag, press, release) as (H, W, 3) uint8.

    The authors' script passes coordinates to matplotlib as *text*, so every distinct value gets the next free
    position on the axis in order of appearance. That is why the click panels in the paper's Fig. 2 look like diagonal
    lines. as_text=True reproduces it; as_text=False draws real screen positions. dpi=None keeps matplotlib's 100;
    a lower dpi draws the same picture with fewer pixels.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    fig = Figure()
    FigureCanvasAgg(fig)
    axes = fig.add_gridspec(2, 2, hspace=0, wspace=0).subplots().ravel()
    for ax, state, colour in zip(axes, ["Move", "Drag", "Pressed", "Released"], "gbry"):
        part = events[events["state"] == state]
        x, y = part["x"].to_numpy(), part["y"].to_numpy()
        if as_text and len(part):
            x, y = _first_seen_rank(x), _first_seen_rank(y)
        if state in ("Move", "Drag"):
            ax.plot(x, y, c=colour)
        else:
            ax.scatter(x, y, c=colour, marker="x")
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=dpi or "figure")
    return np.asarray(Image.open(buf).convert("RGB"))


def _first_seen_rank(v: np.ndarray) -> np.ndarray:
    import pandas as pd
    return pd.factorize(v)[0]


def load_images(root, cache_dir, as_text=True):
    """Returns images (N, H, W, 3) uint8, labels (1 = legal), session ids, claimed users."""
    cache = Path(cache_dir) / f"session_images_{'text' if as_text else 'screen'}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["img"], d["legal"], d["session"], d["user"]
    sess = [s for s in load_balabit(root, include_test=True) if s.split == "test"]
    img = [draw_session(s.events, as_text) for s in sess]
    h, w = min(i.shape[0] for i in img), min(i.shape[1] for i in img)      # tight crops can differ by a pixel
    img = np.stack([i[:h, :w] for i in img])
    legal = np.array([1 - s.is_illegal for s in sess])
    session, user = np.array([s.session_id for s in sess]), np.array([s.user for s in sess])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, img=img, legal=legal, session=session, user=user)
    return img, legal, session, user


# ---------------------------------------------------------------- augmentation
def plan_augmentation(source: np.ndarray, legal: np.ndarray, per_class: int, rng):
    """Pick `per_class` images per class from the 54-per-session pool, spread evenly over sessions.

    Returns (source index, kind, two random parameters) for each augmented image. Parameter ranges are those of the
    authors' Keras call: shift_x +-200 px, shift_y +-50%, flip with probability 0.5, rotation +-90 degrees, brightness
    0.2-1.0, zoom 0.5-1.0 per axis.
    """
    src, kind = [], []
    for c in (0, 1):
        mine = source[legal[source] == c]
        pool = len(KINDS) * PER_KIND
        if per_class > pool * len(mine):
            raise ValueError(f"only {pool * len(mine)} augmented images possible for class {c}")
        order = np.concatenate([rng.permutation(mine) for _ in range(pool)])[:per_class]
        seen: dict = {}
        perms = {s: rng.permutation(pool) for s in mine}
        for s in order:
            k = seen.get(s, 0)
            seen[s] = k + 1
            src.append(s)
            kind.append(perms[s][k] // PER_KIND)
    src, kind = np.array(src), np.array(kind)
    u = rng.random((len(src), 2))
    p = np.zeros_like(u)
    sel = lambda name: kind == KINDS.index(name)
    p[sel("shift_x"), 0] = np.where(u[sel("shift_x"), 0] < 0.5, -200, 200)
    p[sel("shift_y"), 0] = u[sel("shift_y"), 0] - 0.5
    p[sel("flip"), 0] = u[sel("flip"), 0] < 0.5
    p[sel("rotate"), 0] = np.pi * (u[sel("rotate"), 0] - 0.5)
    # Keras rescales each saved image to the full 0-255 range, which undoes the darkening: an unchanged copy
    p[sel("brightness"), 0] = 0
    p[sel("zoom")] = 0.5 + 0.5 * u[sel("zoom")]
    return src, kind, p


def render(img: np.ndarray, src, kind, p, device="cpu", batch=128) -> torch.Tensor:
    """Apply the planned augmentations at full size, then resize to 110x110. Returns uint8 (N, 3, 110, 110)."""
    H, W = img.shape[1:3]
    out = torch.empty((len(src), 3, SIZE, SIZE), dtype=torch.uint8)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    ys, xs = (ys - (H - 1) / 2).to(device), (xs - (W - 1) / 2).to(device)
    K = {k: i for i, k in enumerate(KINDS)}
    for i in range(0, len(src), batch):
        j = slice(i, i + batch)
        x = torch.from_numpy(img[src[j]]).to(device).permute(0, 3, 1, 2).float()
        k, q = kind[j], p[j]
        n = len(k)
        a = np.tile(np.eye(2), (n, 1, 1))                         # output (y, x) -> input (y, x), about the centre
        t = np.zeros((n, 2))
        t[k == K["shift_x"], 1] = q[k == K["shift_x"], 0]
        t[k == K["shift_y"], 0] = q[k == K["shift_y"], 0] * H
        a[(k == K["flip"]) & (q[:, 0] == 1), 1, 1] = -1
        r = k == K["rotate"]
        c, s = np.cos(q[r, 0]), np.sin(q[r, 0])
        a[r] = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)
        z = k == K["zoom"]
        a[z, 0, 0], a[z, 1, 1] = q[z, 0], q[z, 1]
        A = torch.tensor(a, dtype=torch.float32, device=device)[:, :, :, None, None]
        T = torch.tensor(t, dtype=torch.float32, device=device)[:, :, None, None]
        yy = A[:, 0, 0] * ys + A[:, 0, 1] * xs + T[:, 0]
        xx = A[:, 1, 0] * ys + A[:, 1, 1] * xs + T[:, 1]
        grid = torch.stack([2 * xx / (W - 1), 2 * yy / (H - 1)], -1)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out[j] = F.interpolate(x, (SIZE, SIZE), mode="bilinear", align_corners=False).round().clamp(0, 255).byte().cpu()
    return out


def plain(img: np.ndarray) -> torch.Tensor:
    """The un-augmented images, resized."""
    n = len(img)
    return render(img, np.arange(n), np.full(n, KINDS.index("brightness")), np.zeros((n, 2)))


# ---------------------------------------------------------------- models (Section II)
def _conv(i, o, k, **kw):
    return [nn.Conv2d(i, o, k, **kw), nn.ReLU()]


class ImageNetNorm(nn.Module):
    """ImageNet mean / std, the input scale the pretrained layers expect."""

    def forward(self, x):
        mean, std = x.new_tensor([0.485, 0.456, 0.406]), x.new_tensor([0.229, 0.224, 0.225])
        return (x - mean[:, None, None]) / std[:, None, None]


def build_model(name: str, size: int = SIZE, channels: int = 3, pretrained: bool = True) -> nn.Module:
    if name == "vgg16_imagenet":
        model = build_model("vgg16", size, channels)
        if pretrained:
            from torchvision.models import VGG16_Weights, vgg16
            src = [m for m in vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features if isinstance(m, nn.Conv2d)]
            dst = [m for m in model[0] if isinstance(m, nn.Conv2d)]
            for d, s in zip(dst, src, strict=True):
                d.load_state_dict(s.state_dict())
        return nn.Sequential(nn.Sequential(ImageNetNorm(), *model[0]), model[1]).train()
    if name == "lenet":
        body = [*_conv(channels, 6, 5), nn.AvgPool2d(2), *_conv(6, 16, 5), nn.AvgPool2d(2)]
        hidden = [(120, 0), (84, 0)]
    elif name == "alexnet":
        body = [*_conv(channels, 96, 11, stride=4), nn.LocalResponseNorm(5), nn.MaxPool2d(3, 2),
                *_conv(96, 256, 5, padding=2), nn.LocalResponseNorm(5), nn.MaxPool2d(3, 2),
                *_conv(256, 384, 3, padding=1), *_conv(384, 384, 3, padding=1), *_conv(384, 256, 3, padding=1),
                nn.MaxPool2d(3, 2)]
        hidden = [(4096, 0.5), (4096, 0.5)]
    elif name == "standard_cnn":                                  # Table I
        body = [*_conv(channels, 32, 3), nn.MaxPool2d(2), *_conv(32, 64, 3), nn.MaxPool2d(2),
                *_conv(64, 128, 3), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.5)]
        hidden = [(512, 0.5), (256, 0.5)]
    elif name == "vgg16":
        body, i = [], channels
        for o, reps in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
            for _ in range(reps):
                body += _conv(i, o, 3, padding=1)
                i = o
            body.append(nn.MaxPool2d(2, 2))
        hidden = [(4096, 0), (4096, 0)]
    else:
        raise ValueError(name)
    features = nn.Sequential(*body, *([] if any(isinstance(m, nn.Flatten) for m in body) else [nn.Flatten()]))
    with torch.no_grad():
        n = features.eval()(torch.zeros(1, channels, size, size)).shape[1]
    head = []
    for h, drop in hidden:
        head += [nn.Linear(n, h), nn.ReLU()] + ([nn.Dropout(drop)] if drop else [])
        n = h
    model = nn.Sequential(features, nn.Sequential(*head, nn.Linear(n, 2)))
    for m in model.modules():                                     # Keras defaults: Glorot uniform, zero bias
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return model.train()


# ---------------------------------------------------------------- training
def _predict(model, X, device, batch=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch].to(device).float() / 255).float().cpu() for i in range(0, len(X), batch)])


def _scores(logits: torch.Tensor, y: np.ndarray) -> dict:
    prob = logits.softmax(1)[:, 1].numpy()
    pred = logits.argmax(1).numpy()
    P, R, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"loss": float(F.cross_entropy(logits, torch.from_numpy(y).long())), "accuracy": float((pred == y).mean()),
            "precision": float(P), "recall": float(R), "f1": float(f1), "auc": float(auc(y, prob)),
            "eer": float(eer(y, prob)[0]), "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def fit(name, Xtr, ytr, Xva, yva, device, seed, epochs=None, verbose=True):
    """Fixed number of epochs, last weights kept (the paper mentions no early stopping)."""
    torch.manual_seed(seed)
    batch, ep = SETTINGS[name]
    model = build_model(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if amp:                                                       # whole dataset fits on the GPU
        Xtr, Xva = Xtr.to(device), Xva.to(device)
    y = torch.from_numpy(ytr).long()
    hist = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    for e in range(epochs or ep):
        model.train()
        loss_sum = torch.zeros((), device=device)
        hit = torch.zeros((), device=device)
        for b in torch.randperm(len(Xtr)).split(batch):
            xb, yb = Xtr[b.to(Xtr.device)].to(device).float() / 255, y[b].to(device)
            with torch.autocast(device.type, enabled=amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(b)
            hit += (logits.argmax(1) == yb).sum()
        v = _predict(model, Xva, device)
        for k, val in [("train_acc", hit.item() / len(Xtr)), ("train_loss", loss_sum.item() / len(Xtr)),
                       ("val_acc", float((v.argmax(1).numpy() == yva).mean())),
                       ("val_loss", float(F.cross_entropy(v, torch.from_numpy(yva).long())))]:
            hist[k].append(val)
        if verbose:
            print(f"  epoch {e + 1:2d}  train {hist['train_acc'][-1]:.3f}  val {hist['val_acc'][-1]:.3f}", flush=True)
    hist["collapsed"] = min(hist["train_loss"]) > 0.69            # ln 2 = 0.693: never better than guessing
    return model, hist


def _stratified(idx, y, frac, rng):
    """Split idx into (rest, taken), taking `frac` of each class."""
    take = np.concatenate([rng.permutation(idx[y == c])[: round(frac * (y == c).sum())] for c in (0, 1)])
    return np.setdiff1d(idx, take), take


def make_split(img, legal, split, seed, per_class=PER_CLASS, device="cpu"):
    """Returns {"train"/"val"/"test": (X, y, source session index)}."""
    rng = np.random.default_rng(seed)
    everyone = np.arange(len(img))
    if split == "paper":
        src, kind, p = plan_augmentation(everyone, legal, per_class, rng)
        idx = np.arange(len(src))
        rest, test = _stratified(idx, legal[src], 0.2, rng)
        train, val = _stratified(rest, legal[src][rest], 0.2, rng)
        X = render(img, src, kind, p, device)
        return {n: (X[i], legal[src[i]], src[i]) for n, i in [("train", train), ("val", val), ("test", test)]}
    rest, test = _stratified(everyone, legal, 0.2, rng)
    train, val = _stratified(rest, legal[rest], 0.2, rng)
    out = {}
    for n, s, share in [("train", train, 0.64), ("val", val, 0.16), ("test", test, 0.2)]:     # same sizes as the paper
        src, kind, p = plan_augmentation(s, legal, round(per_class * share), rng)
        out[n] = (render(img, src, kind, p, device), legal[src], src)
    return out


def twin_share(parts) -> dict:
    """How much of the test set is already in training: same session, and exactly the same pixels."""
    key = lambda X: [x.numpy().tobytes() for x in X]
    train = set(key(parts["train"][0]))
    return {"same_session": float(np.isin(parts["test"][2], parts["train"][2]).mean()),
            "identical_image": float(np.mean([k in train for k in key(parts["test"][0])]))}


def run(root, name, split, seed, device="auto", epochs=None, per_class=PER_CLASS, cache="data/cache", verbose=True,
        as_text=True):
    device = pick_device(device)
    img, legal, _, _ = load_images(root, cache, as_text)
    parts = make_split(img, legal, split, seed, per_class, device if device.type == "cuda" else "cpu")
    t0 = time.time()
    model, hist = fit(name, *parts["train"][:2], *parts["val"][:2], device, seed, epochs, verbose)
    X, y, src = parts["test"]
    res = {"model": name, "split": split, "seed": seed, "params": sum(p.numel() for p in model.parameters()),
           "seconds": time.time() - t0, "overlap": twin_share(parts), "test": _scores(_predict(model, X, device), y),
           "history": hist}
    if split == "session":                                        # the un-augmented test sessions on their own
        s = np.unique(src)
        res["test_originals"] = _scores(_predict(model, plain(img[s]), device), legal[s])
    return res, model, parts


def grad_cam(model: nn.Module, x: torch.Tensor, target: int | None = None):
    """Grad-CAM heat map (110x110, 0-1) at the last conv layer for one uint8 image (3, 110, 110)."""
    model.eval()
    device = next(model.parameters()).device
    feats = model[0]
    last = max(i for i, m in enumerate(feats) if isinstance(m, nn.Conv2d)) + 1       # include its ReLU
    with torch.enable_grad():
        a = feats[: last + 1](x[None].to(device).float() / 255).detach().requires_grad_(True)
        logits = model[1](feats[last + 1:](a.clone()))
        cls = int(logits.argmax()) if target is None else target
        g, = torch.autograd.grad(logits[0, cls], a)
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, (SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach()
    return (cam / cam.max().clamp_min(1e-8)).cpu().numpy(), cls, float(logits.detach().softmax(1)[0, cls])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/balabit")
    p.add_argument("--model", default="all", help=f"{list(SETTINGS)}, comma list, or all")
    p.add_argument("--split", default="paper,session")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--epochs", type=int, default=None, help="default: Table III")
    p.add_argument("--per-class", type=int, default=PER_CLASS)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/ciaramella_2022")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(a.repeats):
        for name in (list(SETTINGS) if a.model == "all" else a.model.split(",")):
            for split in a.split.split(","):
                settings = {"epochs": a.epochs, "per_class": a.per_class}
                f = out / f"{name}_{split}_seed{seed}.json"
                if f.exists() and json.loads(f.read_text())["settings"] == settings:
                    print(f"{name} {split} seed {seed}: already done", flush=True)
                    continue
                res, model, _ = run(a.data, name, split, seed, a.device, a.epochs, a.per_class, verbose=not a.quiet)
                res["settings"] = settings
                if name.startswith("vgg16") and seed == 0:                 # kept for Grad-CAM
                    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, out / f"{name}_{split}.pt")
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(res))
                tmp.replace(f)
                t = res["test"]
                print(f"{name:13s} {split:8s} seed {seed}  acc {t['accuracy']:.4f}  AUC {t['auc']:.4f}  EER {t['eer']:.4f}  "
                      f"(paper acc {PAPER[name][0]:.4f}, AUC {PAPER[name][1]:.4f})  {res['seconds']:.0f}s  {res['overlap']}"
                      f"{'  NEVER LEARNED' if res['history']['collapsed'] else ''}",
                      flush=True)


if __name__ == "__main__":
    main()
