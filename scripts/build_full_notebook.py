"""Generate notebooks/balabit_full_implementation.ipynb: the whole method implemented and run inside the notebook.

Unlike balabit_reproduction.ipynb, this notebook imports nothing from the mouseauth package and loads no saved
models or result files. Every function is defined in a cell and every number is computed in the kernel.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Full implementation, run end to end: spatiotemporal mouse dynamics authentication on Balabit

**Paper:** X. Tao et al., *User identity authentication via spatiotemporal mouse dynamics modeling*,
Computer Networks 287 (2026) 112502.

This notebook contains **the entire implementation**. Every function is defined in a cell below, and **every number
is computed in this kernel**. Nothing is loaded from saved models or result files. The only input is the public
Balabit dataset (`data/balabit`, fetched by `scripts/download_data.sh`).

| Part | What runs | Paper reference |
|---|---|---|
| 1 | Load the raw Balabit data | §5.1.2 |
| 2 | Clean, extract features, cut 160-event windows | §5.1.3, §5.5 |
| 3 | sLSTM, MixConv, fused feature extractor | §4.1, §4.2, Eqs. 1–10 |
| 4 | Training loop | §5.3 |
| 5 | Metrics: FAR, FRR, EER, AUC | §5.2.2, Eqs. 11–14 |
| 6 | Per-user Isolation Forest authentication | §3.3, §4.3, Algorithm 1 |
| 7 | **Experiment 1:** proposed model, paper protocol | Table 3 |
| 8 | **Experiment 2:** LSTM baseline and ablation | Tables 3, 4 |
| 9 | Training curves and gradient norms | Figs. 9, 10 |
| 10 | **Experiment 3:** stricter evaluation protocols | (not in paper) |
| 11 | **Experiment 4:** why the numbers differ (shortcut, authenticator) | (not in paper) |
| 12 | Final comparison with the paper | |

**Run time:** with `QUICK = True` (1 repeat per experiment) about **30 minutes** on an Apple M5 Pro;
`QUICK = False` (3 repeats, like the report) about 1.5 hours. Parts 1–7 alone take about 5 minutes.
""")

code("""
# On Google Colab: fetch the dataset (Runtime > Change runtime type > T4 GPU first). Does nothing elsewhere.
import sys, subprocess
from pathlib import Path
if "google.colab" in sys.modules and not Path("data/balabit").exists():
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/balabit/Mouse-Dynamics-Challenge.git", "data/balabit"], check=True)
""")

code("""
import time, json, warnings
from datetime import datetime
from pathlib import Path
import os
if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, roc_auc_score
from IPython.display import display

# ---- experiment settings ----
QUICK   = True          # True: 1 repeat per experiment (~30 min). False: 3 repeats (~1.5 h)
SEEDS   = [0] if QUICK else [0, 1, 2]
WINDOW  = 160           # events per window (paper §5.5)
STRIDE  = 32            # window step: 32 = 80% overlap between consecutive windows
DATA    = Path("data/balabit")
DEVICE  = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

RUN_STARTED = time.time()
print(f"Run started {datetime.now():%Y-%m-%d %H:%M:%S} | torch {torch.__version__} | device {DEVICE} | seeds {SEEDS}")
""")

# ------------------------------------------------------------------ Part 1
md("""
## Part 1. Load the raw Balabit data (paper §5.1.2)

* `training_files/<user>/<session>`: sessions recorded by the legitimate owner (10 users)
* `test_files/<user>/<session>`: short sessions that *claim* to be that user
* `public_labels.csv`: for 816 test sessions, whether the session was really the owner (`is_illegal = 0`) or an impostor (`1`)
""")
code("""
COLUMNS = ["record_ts", "client_ts", "button", "state", "x", "y"]

def load_balabit(root, include_test=False):
    \"\"\"Return a list of dicts: user, session, split, events (DataFrame), is_illegal.\"\"\"
    root = Path(root)
    sessions = []
    for user_dir in sorted((root / "training_files").iterdir()):
        for f in sorted(user_dir.iterdir()):
            sessions.append(dict(user=user_dir.name, session=f.name, split="train",
                                 events=pd.read_csv(f, header=0, names=COLUMNS), is_illegal=-1))
    if include_test:
        labels = pd.read_csv(root / "public_labels.csv")
        label = dict(zip(labels.filename, labels.is_illegal))
        for user_dir in sorted((root / "test_files").iterdir()):
            for f in sorted(user_dir.iterdir()):
                if f.name in label:      # only labelled sessions can be scored
                    sessions.append(dict(user=user_dir.name, session=f.name, split="test",
                                         events=pd.read_csv(f, header=0, names=COLUMNS), is_illegal=int(label[f.name])))
    return sessions

t0 = time.time()
sessions = load_balabit(DATA, include_test=True)
train_sessions = [s for s in sessions if s["split"] == "train"]
test_sessions  = [s for s in sessions if s["split"] == "test"]
print(f"loaded in {time.time() - t0:.1f}s")
print(f"training: {len(train_sessions)} sessions, {sum(len(s['events']) for s in train_sessions):,} events, "
      f"{len({s['user'] for s in train_sessions})} users")
print(f"labelled test: {len(test_sessions)} sessions "
      f"({sum(s['is_illegal'] == 0 for s in test_sessions)} genuine, {sum(s['is_illegal'] == 1 for s in test_sessions)} impostor)")
display(train_sessions[0]["events"].head(6))
""")

# ------------------------------------------------------------------ Part 2
md("""
## Part 2. Preprocessing: cleaning, features, windows (paper §5.1.3, §5.5)

The paper says the data were "cleaned, transformed and formatted" and windowed by number of mouse actions,
with 160 actions per window. It does not list the features, so these are our choices:

* **cleaning:** drop invalid coordinates (Balabit writes 65535) and exact duplicate events
* **12 features per event:** dx, dy, dt, vx, vy (signed log scale) + one-hot event type (6) + right-button flag
* **windows:** 160 consecutive events from one session, never crossing sessions
""")
code("""
STATES = ["Move", "Drag", "Pressed", "Released", "Up", "Down"]
N_FEATURES = 5 + len(STATES) + 1      # = 12

def clean(df):
    df = df[(df.x < 10_000) & (df.y < 10_000)]                                 # invalid coordinates
    df = df.drop_duplicates(subset=["client_ts", "button", "state", "x", "y"])  # exact repeats
    return df.sort_values("client_ts", kind="stable").reset_index(drop=True)

def slog(v):                       # signed log: keeps the sign, compresses large values
    return np.sign(v) * np.log1p(np.abs(v))

def event_features(df):
    x, y, t = (df[c].to_numpy(float) for c in ("x", "y", "client_ts"))
    dx, dy = np.diff(x, prepend=x[:1]), np.diff(y, prepend=y[:1])
    dt = np.clip(np.diff(t, prepend=t[:1]), 0, 2.0)          # idle gaps capped at 2 s
    vx, vy = dx / np.maximum(dt, 1e-3), dy / np.maximum(dt, 1e-3)
    F = np.zeros((len(df), N_FEATURES), np.float32)
    F[:, 0], F[:, 1], F[:, 2] = slog(dx), slog(dy), np.log1p(dt * 1000)
    F[:, 3], F[:, 4] = slog(vx), slog(vy)
    for i, s in enumerate(STATES):
        F[:, 5 + i] = (df.state.to_numpy() == s)
    F[:, 11] = (df.button.to_numpy() == "Right")
    return F

def make_windows(F, window=WINDOW, stride=STRIDE, pad_short=False):
    if len(F) < window:
        if not pad_short or len(F) == 0:
            return np.empty((0, window, F.shape[1]), np.float32)
        return np.concatenate([np.zeros((window - len(F), F.shape[1]), np.float32), F])[None]
    return np.stack([F[s:s + window] for s in range(0, len(F) - window + 1, stride)])

def build_windows(sessions, pad_short=False):
    X, user, session, illegal = [], [], [], []
    for s in sessions:
        w = make_windows(event_features(clean(s["events"])), pad_short=pad_short)
        X.append(w); user += [s["user"]] * len(w); session += [s["session"]] * len(w); illegal += [s["is_illegal"]] * len(w)
    return dict(X=np.concatenate(X), user=np.array(user), session=np.array(session), is_illegal=np.array(illegal))

def subset(ws, mask):
    return {k: v[mask] for k, v in ws.items()}

t0 = time.time()
TRAIN = build_windows(train_sessions)
TEST  = build_windows(test_sessions, pad_short=True)
USERS = sorted(set(TRAIN["user"]))
print(f"built in {time.time() - t0:.1f}s")
print(f"training windows: {TRAIN['X'].shape}   official test windows: {TEST['X'].shape}")
display(pd.DataFrame(TRAIN["X"][0, :5], columns=["dx", "dy", "dt", "vx", "vy"] + [f"is_{s}" for s in STATES] + ["right"]))
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, s in zip(axes, [train_sessions[0], train_sessions[10], train_sessions[30]]):
    c = clean(s["events"]).iloc[2000:2000 + WINDOW]
    ax.plot(c.x, c.y, lw=0.8); ax.scatter(c.x.iloc[0], c.y.iloc[0], c="g", s=18); ax.scatter(c.x.iloc[-1], c.y.iloc[-1], c="r", s=18)
    ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{s['user']}: one {WINDOW}-event window", fontsize=9)
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ Part 3
md(r"""
## Part 3. The model (paper §4.1, §4.2)

**LSTM** (Eqs. 1–5): input, forget and output gates plus a cell state. PyTorch's `nn.LSTM` implements exactly these equations.

**sLSTM switching gate** (Eqs. 9–10), the paper's main contribution:

$$s_t = \sigma(W_s [h_{t-1}, x_t] + b_s), \qquad hs_t = (1 - s_t)\,x_t + s_t\,h_t$$

$x_t$ has 12 numbers and $h_t$ has 128, so the sum is undefined as written. We project $x_t$ to 128 with a linear layer
(our assumption). Setting `input_path=False` drops the $(1-s_t)\,x_t$ term; Part 11 tests this.

**MixConv** (Eqs. 6–7): depthwise convolutions with several kernel sizes in parallel (3, 5, 7, 9), 32 channels in total.

**Fusion** (Fig. 4): concatenate both branches → Linear → 128-number feature vector.
""")
code("""
class SwitchingLSTM(nn.Module):
    def __init__(self, in_dim, hidden=128, use_switch=True, input_path=True):
        super().__init__()
        self.use_switch, self.input_path = use_switch, input_path
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)                     # Eqs. 1-5
        if use_switch:
            self.switch = nn.Linear(hidden + in_dim, hidden)                      # W_s, b_s  (Eq. 9)
            if input_path:
                self.proj = nn.Linear(in_dim, hidden)                             # our fix: 12 -> 128
    def forward(self, x):                                                         # x: (batch, time, 12)
        h, _ = self.lstm(x)                                                       # h_t for every t
        if not self.use_switch:
            return h
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)       # h_{t-1}
        s = torch.sigmoid(self.switch(torch.cat([h_prev, x], dim=-1)))           # Eq. 9
        if not self.input_path:
            return s * h
        return (1 - s) * self.proj(x) + s * h                                     # Eq. 10

class MixConv1d(nn.Module):
    def __init__(self, in_dim, channels=32, kernels=(3, 5, 7, 9)):
        super().__init__()
        g = channels // len(kernels)
        self.pointwise = nn.Conv1d(in_dim, channels, 1)
        self.groups = [g] * len(kernels)
        self.branches = nn.ModuleList(nn.Conv1d(g, g, k, padding=k // 2, groups=g) for k in kernels)  # depthwise
        self.post = nn.Sequential(nn.BatchNorm1d(channels), nn.LeakyReLU())
    def forward(self, x):                                                         # (batch, time, 12) -> (batch, 32, time)
        z = self.pointwise(x.transpose(1, 2))
        z = torch.cat([conv(p) for conv, p in zip(self.branches, torch.split(z, self.groups, dim=1))], dim=1)  # Eq. 7
        return self.post(z)

class FeatureExtractor(nn.Module):
    def __init__(self, n_users, use_rnn=True, use_switch=True, use_mixconv=True, input_path=True, hidden=128, conv=32, embed=128):
        super().__init__()
        self.rnn = SwitchingLSTM(N_FEATURES, hidden, use_switch, input_path) if use_rnn else None
        self.mix = MixConv1d(N_FEATURES, conv) if use_mixconv else None
        self.fuse = nn.Sequential(nn.Linear((hidden if use_rnn else 0) + (conv if use_mixconv else 0), embed), nn.LeakyReLU())
        self.head = nn.Linear(embed, n_users)       # only used for training, dropped afterwards
    def embed(self, x):
        parts = []
        if self.rnn is not None: parts.append(self.rnn(x).mean(dim=1))   # average over the 160 events
        if self.mix is not None: parts.append(self.mix(x).mean(dim=2))
        return self.fuse(torch.cat(parts, dim=-1))
    def forward(self, x):
        return self.head(self.embed(x))

VARIANTS = {
    "full":        dict(use_rnn=True,  use_switch=True,  use_mixconv=True),                     # the paper's model
    "lstm":        dict(use_rnn=True,  use_switch=False, use_mixconv=False),                    # Table 3 baseline
    "no_mixconv":  dict(use_rnn=True,  use_switch=True,  use_mixconv=False),                    # Table 4 ablation
    "no_slstm":    dict(use_rnn=False, use_switch=False, use_mixconv=True),                     # Table 4 ablation
    "full_noskip": dict(use_rnn=True,  use_switch=True,  use_mixconv=True, input_path=False),   # our diagnostic
}
n_params = lambda m: sum(p.numel() for n, p in m.named_parameters() if not n.startswith("head."))
print(FeatureExtractor(10, **VARIANTS["full"]))
display(pd.DataFrame([(v, n_params(FeatureExtractor(10, **kw))) for v, kw in VARIANTS.items()], columns=["variant", "parameters"])
        .assign(paper=["114.4k", "76.7k", "-", "-", "-"]))
""")

# ------------------------------------------------------------------ Part 4
md("""
## Part 4. Training (paper §5.3)

AdamW, learning rate 0.002, batch 64, up to 100 epochs, early stopping with patience 5 (all from the paper).
The paper does not state the training objective. We train the network to recognise **which user** made each window
(cross-entropy), then drop the classifier head and keep the 128-number feature vector.
""")
code("""
def train_extractor(X, y, n_users, variant, seed, epochs=100, patience=5, lr=0.002, batch=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)); n_val = len(X) // 10                      # 10% for early stopping
    va, tr = idx[:n_val], idx[n_val:]
    model = FeatureExtractor(n_users, **VARIANTS[variant]).to(DEVICE)
    opt, loss_fn = torch.optim.AdamW(model.parameters(), lr=lr), nn.CrossEntropyLoss()
    train_dl = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr])), batch_size=batch, shuffle=True)
    Xv, yv = torch.from_numpy(X[va]).to(DEVICE), torch.from_numpy(y[va]).to(DEVICE)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "grad_norm")}
    best, best_state, bad = np.inf, None, 0
    for epoch in range(epochs):
        model.train(); tot = correct = n = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb); loss = loss_fn(out, yb)
            opt.zero_grad(); loss.backward()
            hist["grad_norm"].append(torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])).item())
            opt.step()
            tot += loss.item() * len(xb); correct += (out.argmax(1) == yb).sum().item(); n += len(xb)
        model.eval()
        with torch.no_grad():
            outs = torch.cat([model(Xv[i:i + 1024]) for i in range(0, len(Xv), 1024)])
            vl, vacc = loss_fn(outs, yv).item(), (outs.argmax(1) == yv).float().mean().item()
        for k, v in zip(("train_loss", "train_acc", "val_loss", "val_acc"), (tot / n, correct / n, vl, vacc)):
            hist[k].append(v)
        if vl < best - 1e-4:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), hist

@torch.no_grad()
def embed(model, X):
    return np.concatenate([model.embed(torch.from_numpy(X[i:i + 1024]).to(DEVICE)).cpu().numpy() for i in range(0, len(X), 1024)])
""")

# ------------------------------------------------------------------ Part 5
md(r"""
## Part 5. Metrics (paper §5.2.2, Eqs. 11–14)

* **FAR** (false acceptance rate): share of impostor trials accepted. **FRR** (false rejection rate): share of genuine trials rejected.
* **EER**: the error rate at the threshold where FAR = FRR (Eq. 13). Lower is better.
* **AUC**: area under the ROC curve, i.e. true acceptance rate against FAR across all thresholds (Eq. 14). Higher is better.
""")
code("""
def far_frr_eer(y_genuine, score):
    fpr, tpr, thr = roc_curve(y_genuine, score)     # sweep every threshold
    far, frr = fpr, 1 - tpr                         # Eq. 12
    i = np.argmin(np.abs(far - frr))                # where FAR = FRR
    return (far[i] + frr[i]) / 2                    # Eq. 13

def auc(y_genuine, score):
    return roc_auc_score(y_genuine, score)          # Eq. 14

# sanity check: a perfect scorer gives EER 0 and AUC 1; random scores give about 0.5 / 0.5
y = np.r_[np.ones(500), np.zeros(500)]
print("perfect:", far_frr_eer(y, y), auc(y, y), "| random:", round(far_frr_eer(y, np.random.rand(1000)), 2), round(auc(y, np.random.rand(1000)), 2))
""")

# ------------------------------------------------------------------ Part 6
md("""
## Part 6. Per-user authentication (paper §3.3, §4.3, Algorithm 1)

Each user gets an **Isolation Forest** fitted only on their own genuine feature vectors (Eq. 8: anomalies are isolated
in fewer random splits). A test window is scored by the claimed user's forest; a high score means "looks like this user".
AUC and EER are computed for each user and then averaged, as in the paper.

Part 11 also tries other per-user scorers on the same features: a one-class SVM, and the distance to the user's mean.
""")
code("""
def make_scorer(kind, F_user, scaler, seed):
    if kind == "iforest":
        f = IsolationForest(n_estimators=100, random_state=seed).fit(F_user); return f.score_samples
    if kind == "ocsvm":
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(scaler.transform(F_user))
        return lambda X: m.decision_function(scaler.transform(X))
    if kind == "centroid":
        mu = scaler.transform(F_user).mean(0)
        return lambda X: -np.linalg.norm(scaler.transform(X) - mu, axis=1)

def authenticate_pool(F_fit, fit_user, F_test, test_user, seed, kinds=("iforest",)):
    \"\"\"Each user's model scores every test window: genuine if the window is theirs, impostor otherwise.\"\"\"
    scaler = StandardScaler().fit(F_fit)
    out = {}
    for kind in kinds:
        rows = []
        for u in USERS:
            score = make_scorer(kind, F_fit[fit_user == u], scaler, seed)(F_test)
            y = (test_user == u).astype(int)
            rows.append((u, auc(y, score), far_frr_eer(y, score)))
        out[kind] = pd.DataFrame(rows, columns=["user", "auc", "eer"])
    return out
""")

# ------------------------------------------------------------------ Part 7
md("""
## Part 7. Experiment 1: the proposed model under the paper's protocol (Table 3)

**Paper protocol** (§5.1.3, Algorithm 1): each user's windows are split at random, 80% to train the extractor and 20% held
out. The held-out windows are embedded and split again 50/50 into Isolation Forest enrollment and test.

**Paper reports:** AUC 99.45%, EER 2.87%.
""")
code("""
def paper_split(seed):
    rng = np.random.default_rng(seed)
    ext = np.zeros(len(TRAIN["X"]), bool)
    for u in USERS:
        i = rng.permutation(np.nonzero(TRAIN["user"] == u)[0]); ext[i[: int(0.8 * len(i))]] = True
    held = subset(TRAIN, ~ext)
    fit = np.zeros(len(held["X"]), bool)
    for u in USERS:
        i = rng.permutation(np.nonzero(held["user"] == u)[0]); fit[i[: len(i) // 2]] = True
    return ext, held, fit

LABEL = {u: i for i, u in enumerate(USERS)}
RESULTS, HISTORIES, EMBEDDINGS = [], {}, {}

def run_paper(variant, seed, kinds=("iforest",)):
    t0 = time.time()
    ext, held, fit = paper_split(seed)
    tr = subset(TRAIN, ext)
    if variant == "raw":                                    # Table 4: iForest on raw windows, no network
        F = held["X"].reshape(len(held["X"]), -1); hist = None
    else:
        model, hist = train_extractor(tr["X"], np.array([LABEL[u] for u in tr["user"]]), len(USERS), variant, seed)
        F = embed(model, held["X"])
    res = authenticate_pool(F[fit], held["user"][fit], F[~fit], held["user"][~fit], seed, kinds)
    for kind, df in res.items():
        RESULTS.append(dict(protocol="paper", variant=variant, auth=kind, seed=seed, auc=100 * df.auc.mean(), eer=100 * df.eer.mean()))
    HISTORIES[(variant, seed)] = hist
    EMBEDDINGS[(variant, seed)] = (F, held, fit)
    print(f"  paper | {variant:11s} | seed {seed} | AUC {100 * res['iforest'].auc.mean():6.2f}  EER {100 * res['iforest'].eer.mean():6.2f}"
          f"  | {time.time() - t0:5.0f}s")
    return res

for seed in SEEDS:
    res_full = run_paper("full", seed, kinds=("iforest", "ocsvm", "centroid"))
display(res_full["iforest"].assign(auc=lambda d: 100 * d.auc, eer=lambda d: 100 * d.eer).set_index("user").T.round(2))
""")
code("""
F, held, fit = EMBEDDINGS[("full", SEEDS[0])]
scaler = StandardScaler().fit(F[fit])
fig, ax = plt.subplots(figsize=(5, 4.4))
for u in USERS:
    score = make_scorer("iforest", F[fit][held["user"][fit] == u], scaler, SEEDS[0])(F[~fit])
    fpr, tpr, _ = roc_curve(held["user"][~fit] == u, score)
    ax.plot(fpr, tpr, lw=1, label=u)
ax.plot([0, 1], [1, 0], "--", c="grey", lw=0.6); ax.plot([0, 1], [0, 1], ":", c="grey")
ax.set(xlabel="False acceptance rate", ylabel="True acceptance rate", title="ROC per user, proposed model")
ax.legend(fontsize=6, ncol=2, frameon=False); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ Part 8
md("""
## Part 8. Experiment 2: LSTM baseline and ablation (Tables 3 and 4)

Same protocol, different networks. **Paper reports:**

| Configuration | AUC % | EER % |
|---|---|---|
| iForest only (raw windows) | 53.22 | 48.93 |
| MixConv + iForest | 91.04 | 15.91 |
| sLSTM + iForest | 98.86 | 4.20 |
| LSTM (Table 3) | 97.61 | 5.21 |
| sLSTM + MixConv + iForest | 99.45 | 2.87 |
""")
code("""
for seed in SEEDS:
    for variant in ["raw", "no_slstm", "no_mixconv"]:
        run_paper(variant, seed)
    run_paper("lstm", seed, kinds=("iforest", "ocsvm", "centroid"))
""")

# ------------------------------------------------------------------ Part 9
md("## Part 9. Training curves (Fig. 10) and gradient norms (Fig. 9)")
code("""
s = SEEDS[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for v, c in [("full", "#3b6fb6"), ("lstm", "#d9822b")]:
    h = HISTORIES[(v, s)]
    axes[0].plot(h["train_loss"], c=c, label=f"{v} train"); axes[0].plot(h["val_loss"], c=c, ls="--", label=f"{v} val")
    axes[1].plot(h["train_acc"], c=c, label=f"{v} train"); axes[1].plot(h["val_acc"], c=c, ls="--", label=f"{v} val")
axes[0].set(title="Loss", xlabel="epoch"); axes[1].set(title="Accuracy (which user?)", xlabel="epoch")
axes[1].legend(fontsize=8, frameon=False); plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(11, 3))
for v, c in [("lstm", "#d9822b"), ("no_mixconv", "#8e6bbf")]:
    g = np.array(HISTORIES[(v, s)]["grad_norm"]); ax.plot(g, c=c, lw=0.5, label=f"{v} (max {g.max():.1f})")
ax.axhline(20, ls=":", c="grey"); ax.set(title="Gradient L2 norm per step (paper: LSTM spikes exceed 20)", xlabel="step")
ax.legend(frameon=False); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ Part 10
md("""
## Part 10. Experiment 3: stricter evaluation protocols (not in the paper)

The paper's random split lets windows from the **same recording session** appear in both training and test. With
overlapping windows they are near-copies, which flatters the scores. Two stricter protocols:

* **Session split:** every session is used for exactly one of extractor training, enrollment, or test.
* **Official test set:** train on `training_files`, test on Balabit's 816 labelled test sessions (real genuine/impostor labels).
  A session's score is the mean of its window scores.
""")
code("""
def run_session(variant, seed):
    t0 = time.time(); rng = np.random.default_rng(seed)
    ext, fit_s, test_s = set(), set(), set()
    for u in USERS:
        sess = rng.permutation(sorted(set(TRAIN["session"][TRAIN["user"] == u])))
        n_auth = max(2, round(0.4 * len(sess))); half = max(1, n_auth // 2)
        ext |= set(sess[n_auth:]); fit_s |= set(sess[:half]); test_s |= set(sess[half:n_auth])
    tr, fi, te = (subset(TRAIN, np.isin(TRAIN["session"], list(s))) for s in (ext, fit_s, test_s))
    model, _ = train_extractor(tr["X"], np.array([LABEL[u] for u in tr["user"]]), len(USERS), variant, seed)
    res = authenticate_pool(embed(model, fi["X"]), fi["user"], embed(model, te["X"]), te["user"], seed)["iforest"]
    RESULTS.append(dict(protocol="session", variant=variant, auth="iforest", seed=seed, auc=100 * res.auc.mean(), eer=100 * res.eer.mean()))
    print(f"  session  | {variant:11s} | seed {seed} | AUC {100 * res.auc.mean():6.2f}  EER {100 * res.eer.mean():6.2f}  | {time.time() - t0:5.0f}s")

def run_official(variant, seed):
    t0 = time.time(); rng = np.random.default_rng(seed)
    held = set()
    for u in USERS:                                   # one training session per user for enrollment
        sess = sorted(set(TRAIN["session"][TRAIN["user"] == u])); held.add(sess[rng.integers(len(sess))])
    hm = np.isin(TRAIN["session"], list(held))
    tr, fi = subset(TRAIN, ~hm), subset(TRAIN, hm)
    model, _ = train_extractor(tr["X"], np.array([LABEL[u] for u in tr["user"]]), len(USERS), variant, seed)
    F_fit, F_test = embed(model, fi["X"]), embed(model, TEST["X"])
    rows = []
    for u in USERS:
        forest = IsolationForest(n_estimators=100, random_state=seed).fit(F_fit[fi["user"] == u])
        m = TEST["user"] == u
        score, sess, illegal = forest.score_samples(F_test[m]), TEST["session"][m], TEST["is_illegal"][m]
        uniq = np.unique(sess)
        s_score = np.array([score[sess == s].mean() for s in uniq])            # one score per session
        s_y = np.array([illegal[sess == s][0] == 0 for s in uniq]).astype(int)  # 1 = genuine
        if 0 < s_y.sum() < len(s_y):
            rows.append((u, auc(s_y, s_score), far_frr_eer(s_y, s_score)))
    res = pd.DataFrame(rows, columns=["user", "auc", "eer"])
    RESULTS.append(dict(protocol="official", variant=variant, auth="iforest", seed=seed, auc=100 * res.auc.mean(), eer=100 * res.eer.mean()))
    print(f"  official | {variant:11s} | seed {seed} | AUC {100 * res.auc.mean():6.2f}  EER {100 * res.eer.mean():6.2f}  | {time.time() - t0:5.0f}s")

for seed in SEEDS:
    for variant in ["full", "lstm"]:
        run_session(variant, seed)
        run_official(variant, seed)
""")

# ------------------------------------------------------------------ Part 11
md("""
## Part 11. Experiment 4: why the proposed model underperforms

1. **The switching gate's input shortcut.** `full_noskip` removes the $(1 - s_t)\\,x_t$ term, so raw input statistics no
   longer leak into the feature vector.
2. **The per-user scorer.** Same feature vectors, scored by a one-class SVM or by the distance to the user's mean instead of an Isolation Forest.
""")
code("""
for seed in SEEDS:
    run_paper("full_noskip", seed, kinds=("iforest", "ocsvm", "centroid"))
    run_session("full_noskip", seed)
    run_official("full_noskip", seed)
""")

# ------------------------------------------------------------------ Part 12
md("""
## Part 12. Final comparison with the paper

Everything below was computed in this kernel run.
**Verdict rule:** *matches* = within 0.5 AUC points and 1.0 EER point of the paper; *close* = within 1.5 / 2.5; otherwise *differs*.
""")
code("""
R = pd.DataFrame(RESULTS)
mean = R.groupby(["protocol", "variant", "auth"])[["auc", "eer"]].agg(["mean", "std"]).round(2)

PAPER = [("Table 4: iForest only", "raw", 53.22, 48.93), ("Table 4: MixConv + iForest", "no_slstm", 91.04, 15.91),
         ("Table 4: sLSTM + iForest", "no_mixconv", 98.86, 4.20), ("Table 3: LSTM", "lstm", 97.61, 5.21),
         ("Proposed: sLSTM + MixConv + iForest", "full", 99.45, 2.87)]
def verdict(a, e, pa, pe):
    if abs(a - pa) <= 0.5 and abs(e - pe) <= 1.0: return "matches"
    if abs(a - pa) <= 1.5 and abs(e - pe) <= 2.5: return "close"
    return "differs (ours better)" if e < pe else "differs (ours worse)"
rows = []
for claim, v, pa, pe in PAPER:
    r = R[(R.protocol == "paper") & (R.variant == v) & (R.auth == "iforest")]
    rows.append((claim, pa, pe, round(r.auc.mean(), 2), round(r.eer.mean(), 2), verdict(r.auc.mean(), r.eer.mean(), pa, pe)))
cmp = pd.DataFrame(rows, columns=["claim", "paper AUC", "paper EER", "our AUC", "our EER", "verdict"])
colour = {"matches": "#e3f4e8", "close": "#fff4d6"}
display(cmp.style.apply(lambda r: [f"background-color:{colour.get(r.verdict, '#fde4e4')}"] * len(r), axis=1).format(precision=2))
""")
code("""
print("Same models under three protocols (Isolation Forest), EER %:")
display(R[R.auth == "iforest"].pivot_table(index="variant", columns="protocol", values="eer", aggfunc="mean")
        .reindex(index=["full", "full_noskip", "lstm"], columns=["paper", "session", "official"]).round(2))
print("Per-user scorer comparison (paper protocol), EER %:")
display(R[R.protocol == "paper"].pivot_table(index="variant", columns="auth", values="eer", aggfunc="mean")
        .reindex(index=["full", "full_noskip", "lstm"]).round(2))
print(f"\\nWhole notebook ran in {(time.time() - RUN_STARTED) / 60:.1f} minutes, finished {datetime.now():%Y-%m-%d %H:%M:%S}")
""")

md("""
### Reading the results

* **Reproduces:** the LSTM baseline (EER ≈ 5.2%), the ablation ranking (iForest ≪ MixConv < sLSTM), and the model size (≈114k parameters).
* **Does not reproduce:** the proposed model's 99.45% AUC / 2.87% EER. With our reading of the paper it lands around 98% / 6%.
* **Why:** removing the switching gate's input shortcut and using a different per-user scorer close most of the gap.
  LSTM + one-class SVM comes closest to the paper's headline.
* **Realistic performance:** under the session split and on the official test set, EER is several times higher than under the
  paper's random split. The paper's protocol is optimistic.

With `QUICK = True` each number comes from one run. The 3-repeat means are in `reports/reproduction_report.pdf`;
small differences between the two come from run-to-run variation.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path("notebooks/balabit_full_implementation.ipynb")
nbf.write(nb, out)
print("wrote", out)
