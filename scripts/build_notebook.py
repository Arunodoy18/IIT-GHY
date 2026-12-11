"""Generate notebooks/balabit_reproduction.ipynb (run it afterwards with nbconvert --execute)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Reproducing *User identity authentication via spatiotemporal mouse dynamics modeling* on Balabit

**Paper:** X. Tao et al., *Computer Networks* 287 (2026) 112502, doi:10.1016/j.comnet.2026.112502.
The paper releases no code, so everything here is our implementation from the paper's description.

**What this notebook shows, step by step, on the Balabit dataset:**

1. the raw data
2. preprocessing into 160-event windows
3. the sLSTM-MixConv model
4. training curves (paper Figs. 9–10)
5. per-user Isolation Forest authentication with ROC curves
6. our numbers next to the paper's (Tables 3–4), with a verdict for each claim
7. why some numbers differ: evaluation protocol, window overlap, switch-gate shortcut, authenticator

By default it **loads saved models** (`models/`), so it runs in about a minute. Set `RETRAIN = True` to
train the extractors from scratch (about 3 minutes each on an Apple M5 Pro).
The full 3-repeat experiment numbers in Section 6 come from `mouseauth run` (see README) and are read from `reports/data/summary.csv`.
""")

code("""
import os, sys, warnings
from pathlib import Path
if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display

from mouseauth.data import load_balabit
from mouseauth.preprocess import clean, event_features, STATES, N_FEATURES
from mouseauth.cli import _cached_windows
from mouseauth.protocols import split_paper
from mouseauth.models import FeatureExtractor, VARIANTS, count_params
from mouseauth.train import TrainConfig, train_extractor, embed, save_model, load_model, pick_device
from mouseauth.metrics import auc, eer
from mouseauth import report as R
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve

RETRAIN = False          # True = train the extractors again instead of loading models/
SEED, WINDOW, STRIDE = 0, 160, 32
pd.set_option("display.precision", 2)
print("torch", torch.__version__, "| device:", pick_device())
""")

md("""
## 1. The raw Balabit data

10 users. Each has 5–7 long remote-desktop sessions recorded by the legitimate owner (`training_files`).
Every row is one mouse event.
""")

code("""
sessions = load_balabit("data/balabit")
overview = pd.DataFrame([(s.user, s.session_id, len(s.events)) for s in sessions], columns=["user", "session", "events"])
display(overview.groupby("user").agg(sessions=("session", "count"), events=("events", "sum")).T)
print(f"{len(sessions)} sessions, {overview.events.sum():,} mouse events in total")
example = sessions[0]
print(f"\\nFirst rows of {example.user} / {example.session_id}:")
display(example.events.head(8))
""")

code("""
all_events = pd.concat([s.events[["button", "state"]] for s in sessions])
display(all_events.value_counts().rename("count").to_frame().T)
""")

md("""
## 2. Preprocessing: cleaning, 12 features per event, 160-event windows

The paper only says the data were "cleaned, transformed and formatted". Our choices (see `docs/gaps.md`, Gap 1):

* drop invalid coordinates (Balabit uses 65535) and exact duplicate events
* per event: **dx, dy, dt, vx, vy** (signed log scale) + one-hot event type (6) + right-button flag → **12 features**
* windows of **160 events** (the paper's best size); stride 32, so consecutive windows overlap by 80%
""")

code("""
raw = example.events
cleaned = clean(raw)
print(f"{example.session_id}: {len(raw):,} raw events -> {len(cleaned):,} after cleaning "
      f"({len(raw) - len(cleaned):,} invalid or duplicate rows removed)")
feats = event_features(cleaned)
names = ["dx", "dy", "dt", "vx", "vy"] + [f"is_{s}" for s in STATES] + ["right_btn"]
display(pd.DataFrame(feats[:6], columns=names))
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, s in zip(axes, [sessions[0], sessions[10], sessions[30]]):
    c = clean(s.events).iloc[2000:2160]
    ax.plot(c.x, c.y, lw=0.8, color="#3b6fb6")
    ax.scatter(c.x.iloc[0], c.y.iloc[0], color="green", s=20, zorder=3, label="start")
    ax.scatter(c.x.iloc[-1], c.y.iloc[-1], color="red", s=20, zorder=3, label="end")
    ax.invert_yaxis(); ax.set_title(f"{s.user}: one 160-event window", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.show()
""")

code("""
ws = _cached_windows(Path("data/balabit"), WINDOW, STRIDE, test=False)
print("windows:", ws.X.shape, "(windows, events per window, features)")
display(pd.Series(ws.user).value_counts().sort_index().rename("windows").to_frame().T)
""")

md("""
## 3. Train / test split (the paper's protocol)

Paper, Section 5.1.3 and Algorithm 1: each user's data is split at random 80% / 20%.
The 80% trains the feature extractor. The 20% is turned into features and split again into
**enrollment** (fits each user's Isolation Forest) and **test**.
A test window is a *genuine* trial for its owner and an *impostor* trial for the other 9 users.
""")

code("""
ext_mask, held, fit_mask = split_paper(ws, SEED)
users = sorted(set(ws.user))
split = pd.DataFrame({
    "extractor training (80%)": pd.Series(ws.user[ext_mask]).value_counts(),
    "iForest enrollment (10%)": pd.Series(held.user[fit_mask]).value_counts(),
    "test (10%)": pd.Series(held.user[~fit_mask]).value_counts(),
}).sort_index()
display(split.T)
""")

md("""
## 4. The model: sLSTM + MixConv → feature vector

* **sLSTM:** an LSTM (128 hidden units) plus the paper's *switching gate*, `hs_t = (1 − s_t)·x_t + s_t·h_t`
* **MixConv:** depthwise 1-D convolutions with kernels 3/5/7/9 (32 channels)
* the two outputs are concatenated → Linear → a **128-number feature vector** per window

It is trained to recognise which of the 10 users made a window; the classifier head is then dropped.
""")

code("""
model_demo = FeatureExtractor(N_FEATURES, len(users), **VARIANTS["full"])
print(model_demo)
params = pd.DataFrame([(R.VARIANT_LABEL[v], count_params(FeatureExtractor(N_FEATURES, 10, **VARIANTS[v]), exclude_head=True))
                       for v in ["full", "full_noskip", "no_mixconv", "lstm", "no_slstm"]], columns=["variant", "parameters"])
params["paper"] = ["114.4k", "-", "-", "76.7k", "-"]
display(params)
""")

md("## 5. Training (paper hyper-parameters: AdamW, lr 0.002, batch 64, ≤100 epochs, early stopping patience 5)")

code("""
models, histories = {}, {}
for v in ["full", "lstm", "full_noskip"]:
    path = Path(f"models/balabit_paper_{v}_seed{SEED}.pt")
    if RETRAIN or not path.exists():
        idx = {u: i for i, u in enumerate(users)}
        tr = ws.subset(ext_mask)
        m, h = train_extractor(tr.X, np.array([idx[u] for u in tr.user]), len(users), v, TrainConfig(), SEED, verbose=False)
        save_model(path, m, v, users, TrainConfig(), meta={"seed": SEED, "window": WINDOW, "stride": STRIDE})
        histories[v] = h.__dict__
    else:
        m, _ = load_model(path)
        import json; histories[v] = json.loads(Path(f"models/balabit_paper_{v}_seed{SEED}_history.json").read_text())
    models[v] = m
    print(f"{R.VARIANT_LABEL[v]:40s} epochs {len(histories[v]['val_loss']):3d}   best val accuracy {max(histories[v]['val_acc']):.3f}")
""")

code("""
fig = R.fig_training_curves(("full", "lstm")); plt.show()   # paper Fig. 10
fig = R.fig_grad_norms(("lstm", "no_mixconv")); plt.show()  # paper Fig. 9
""")

md("""
## 6. Authentication: one Isolation Forest per user

Each user's Isolation Forest is fitted only on that user's enrollment features. It then scores every test window:
a high score means "looks like this user". We sweep the threshold to get the ROC curve; **EER** is the point where
false accepts = false rejects. As in the paper, AUC and EER are averaged over the 10 users.
""")

code("""
def authenticate(model):
    F = embed(model, held.X)
    F_fit, F_test, owner = F[fit_mask], F[~fit_mask], held.user[~fit_mask]
    rows, curves = [], {}
    for u in users:
        forest = IsolationForest(n_estimators=100, random_state=SEED).fit(F_fit[held.user[fit_mask] == u])
        score = forest.score_samples(F_test)
        y = (owner == u).astype(int)
        e, _ = eer(y, score)
        rows.append((u, auc(y, score) * 100, e * 100, y.sum(), len(y) - y.sum()))
        curves[u] = roc_curve(y, score)[:2]
    return pd.DataFrame(rows, columns=["user", "AUC %", "EER %", "genuine trials", "impostor trials"]), curves

per_user, curves = authenticate(models["full"])
display(per_user.set_index("user").T)
print(f"Full model, seed {SEED}: mean AUC {per_user['AUC %'].mean():.2f}%   mean EER {per_user['EER %'].mean():.2f}%   (paper: 99.45% / 2.87%)")
""")

code("""
fig, ax = plt.subplots(figsize=(5, 4.5))
for u, (fpr, tpr) in curves.items():
    ax.plot(fpr, tpr, lw=1, label=u)
ax.plot([0, 1], [0, 1], ls=":", color="grey")
ax.plot([0, 1], [1, 0], ls="--", color="grey", lw=0.6); ax.text(0.52, 0.5, "EER line", fontsize=7, color="grey")
ax.set(xlabel="False acceptance rate", ylabel="True acceptance rate", title="ROC per user, full model (paper protocol)")
ax.legend(fontsize=6, ncol=2, frameon=False); plt.tight_layout(); plt.show()
""")

code("""
live = pd.DataFrame([(R.VARIANT_LABEL[v], *authenticate(models[v])[0][["AUC %", "EER %"]].mean()) for v in models],
                    columns=["model (seed 0, this notebook)", "AUC %", "EER %"])
display(live)
""")

md("""
## 7. Our results next to the paper's (3 repeats each, Balabit, paper protocol)

Numbers below are the mean of 3 Monte Carlo repeats from `mouseauth run` (the seed-0 run above is one of them).

**Verdict rule:** *matches* = within 0.5 AUC points and 1.0 EER point; *close* = within 1.5 / 2.5; otherwise *differs*.
""")

code("""
summary = R.load_summary()
cmp = R.comparison_table(summary)
display(cmp.style.format(precision=2).apply(
    lambda r: ["background-color:#e3f4e8" if r.verdict == "matches" else "background-color:#fff4d6" if r.verdict == "close"
               else "background-color:#fde4e4"] * len(r), axis=1))
fig = R.fig_ablation(summary); plt.show()
""")

md("""
## 8. Why our numbers differ from the paper's

### 8a. Window overlap inflates the paper protocol
With a random split, overlapping windows put near-copies of each test window into training.
""")
code("fig = R.fig_overlap(); plt.show()")

md("""
### 8b. Stricter evaluation protocols
The same models, evaluated three ways. *Session split* never puts one session on both sides;
the *official* Balabit test set has 816 labelled sessions (411 genuine, 405 impostor), which the paper did not use.
""")
code("""
fig = R.fig_protocols(summary); plt.show()
display(summary[(summary.authenticator == "iforest") & summary.variant.isin(["full", "lstm", "full_noskip"])]
        .pivot(index="variant", columns="mode", values="eer_mean")[["paper", "session", "official"]]
        .rename_axis(columns="EER % by protocol"))
""")

md("""
### 8c. The switch gate's input shortcut hurts
The paper's Eq. 10 mixes the raw input `x_t` into the output. `x_t` has 12 numbers and `h_t` has 128, so we had
to project `x_t` (a detail the paper does not give). Removing that term (`full_noskip`) improves the full model
in every protocol.

### 8d. The authenticator matters
Same features, different per-user models. A one-class SVM on the plain LSTM comes closest to the paper's numbers.
""")
code("""
fig = R.fig_authenticators(summary, "paper"); plt.show()
best = summary[summary["mode"] == "paper"].sort_values("eer_mean").head(5)
display(best[["variant", "authenticator", "auc_mean", "auc_std", "eer_mean", "eer_std"]])
""")

md("""
## 9. Summary

| Claim in the paper | Result |
|---|---|
| sLSTM-MixConv + iForest: 99.45% AUC / 2.87% EER on Balabit | **Not reproduced:** 98.19 / 6.15 with our reading of the paper |
| Plain LSTM baseline: 97.61 / 5.21 | **Reproduced** (EER 5.23) |
| Ablation order: iForest ≪ MixConv < sLSTM < full | **Mostly reproduced** (full ≈ sLSTM) |
| sLSTM beats LSTM | **Not reproduced** as written; reproduced after removing the input shortcut |
| Best result we reached | Plain LSTM + one-class SVM: **99.36 / 3.20**, close to the paper's headline |
| Under stricter evaluation | EER rises to about 11–13% (session split) and 15–19% (official test set) |

Not yet covered: window-size sweep (Figs. 11–12), FLOPs and timing (Table 3), clustering plot (Fig. 7),
the other baselines in Table 3 (2D-CNN, GBM, RF, FCN, ECA-TCN, AcLSTM-CNN).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path("notebooks/balabit_reproduction.ipynb")
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
