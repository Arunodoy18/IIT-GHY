"""Paper-vs-ours comparison helpers and figures, shared by the notebook and the PDF report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "reports" / "data"

# Numbers reported in Tao et al., Computer Networks 287 (2026) 112502, Balabit dataset.
PAPER_TABLE3 = pd.DataFrame([
    # model,        AUC,   EER,   params(k), FLOPs(M), time(s)
    ("Ours (sLSTM-MixConv + iForest)", 99.45, 2.87, 114.4, 26.90, 11.98),
    ("2D-CNN", 96.00, 10.00, None, None, None),
    ("GBM", 96.47, 7.46, None, None, None),
    ("RF", 92.20, 18.10, None, None, None),
    ("FCN", 81.59, 21.84, 192.4, 55.29, 11.20),
    ("ECA-TCN", 97.83, 6.04, 20.2, 13.46, 10.78),
    ("AcLSTM-CNN", 98.79, 4.00, 293.8, 88.69, 13.47),
    ("LSTM", 97.61, 5.21, 76.7, 21.97, 10.56),
], columns=["model", "auc", "eer", "params_k", "flops_m", "time_s"])

PAPER_TABLE4 = pd.DataFrame([
    # configuration,                our variant,   AUC,   EER
    ("iForest only", "raw", 53.22, 48.93),
    ("MixConv + iForest (no sLSTM)", "no_slstm", 91.04, 15.91),
    ("sLSTM + iForest (no MixConv)", "no_mixconv", 98.86, 4.20),
    ("sLSTM + MixConv + iForest (full)", "full", 99.45, 2.87),
], columns=["configuration", "variant", "auc", "eer"])

VARIANT_LABEL = {
    "full": "Full model (sLSTM + MixConv)",
    "full_noskip": "Full model, switch shortcut removed",
    "full_embed": "Full model, input embedded before sLSTM (Fix B)",
    "lstm": "Plain LSTM",
    "no_mixconv": "sLSTM only",
    "no_slstm": "MixConv only",
    "raw": "iForest on raw windows",
}

# Match rule used everywhere (stated in the report).
MATCH_AUC, MATCH_EER = 0.5, 1.0     # within these (percentage points): "matches"
CLOSE_AUC, CLOSE_EER = 1.5, 2.5     # within these: "close"


def verdict(auc_ours, eer_ours, auc_paper, eer_paper) -> str:
    da, de = abs(auc_ours - auc_paper), abs(eer_ours - eer_paper)
    if da <= MATCH_AUC and de <= MATCH_EER:
        return "matches"
    if da <= CLOSE_AUC and de <= CLOSE_EER:
        return "close"
    better = eer_ours < eer_paper
    return "differs (ours better)" if better else "differs (ours worse)"


def load_summary() -> pd.DataFrame:
    return pd.read_csv(DATA / "summary.csv")


def ours(summary, mode="paper", variant="full", auth="iforest") -> pd.Series:
    r = summary[(summary["mode"] == mode) & (summary["variant"] == variant) & (summary["authenticator"] == auth)]
    if r.empty:
        raise KeyError((mode, variant, auth))
    return r.iloc[0]


def comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every claim from the paper that we can check, next to our number and a verdict."""
    rows = []
    for _, p in PAPER_TABLE4.iterrows():
        o = ours(summary, "paper", p["variant"])
        rows.append((f"Table 4: {p['configuration']}", p["auc"], p["eer"], o["auc_mean"], o["eer_mean"],
                     o["auc_std"], o["eer_std"]))
    o = ours(summary, "paper", "lstm")
    rows.insert(3, ("Table 3: LSTM baseline", 97.61, 5.21, o["auc_mean"], o["eer_mean"], o["auc_std"], o["eer_std"]))
    df = pd.DataFrame(rows, columns=["claim", "paper_auc", "paper_eer", "our_auc", "our_eer", "our_auc_std", "our_eer_std"])
    df["verdict"] = [verdict(r.our_auc, r.our_eer, r.paper_auc, r.paper_eer) for r in df.itertuples()]
    return df


def load_history(name: str) -> dict:
    return json.loads((DATA / "histories" / f"{name}.json").read_text())


# ---------------------------------------------------------------- figures

COLORS = {"full": "#3b6fb6", "lstm": "#d9822b", "full_noskip": "#2f9e72", "no_mixconv": "#8e6bbf",
          "no_slstm": "#c4505b", "raw": "#7a7a7a", "paper": "#b0b0b0"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def fig_training_curves(variants=("full", "lstm")):
    """Paper Fig. 10: training loss and accuracy per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for v in variants:
        h = load_history(f"paper_{v}_seed0")
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=COLORS[v], label=f"{VARIANT_LABEL[v]} (train)")
        axes[0].plot(ep, h["val_loss"], color=COLORS[v], ls="--", label=f"{VARIANT_LABEL[v]} (val)")
        axes[1].plot(ep, h["train_acc"], color=COLORS[v], label=f"{VARIANT_LABEL[v]} (train)")
        axes[1].plot(ep, h["val_acc"], color=COLORS[v], ls="--", label=f"{VARIANT_LABEL[v]} (val)")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
    axes[1].set(title="Accuracy (which of the 10 users?)", xlabel="epoch", ylabel="accuracy")
    for ax in axes:
        _style(ax)
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def fig_grad_norms(variants=("lstm", "no_mixconv")):
    """Paper Fig. 9: L2 norm of the gradient at every training step."""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for v in variants:
        g = np.array(load_history(f"paper_{v}_seed0")["grad_norm"])
        ax.plot(g, color=COLORS[v], lw=0.6, alpha=0.85, label=f"{VARIANT_LABEL[v]} (max {g.max():.1f})")
    ax.axhline(20, color="#555", ls=":", lw=1)
    ax.text(5, 20.5, "paper: LSTM spikes exceed 20", fontsize=7, color="#555")
    ax.set(xlabel="training step", ylabel="gradient L2 norm", title="Gradient norms during training")
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_ablation(summary):
    """Paper Table 4 as a chart: EER, paper vs ours."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(PAPER_TABLE4))
    ours_eer = [ours(summary, "paper", v)["eer_mean"] for v in PAPER_TABLE4["variant"]]
    ours_std = [ours(summary, "paper", v)["eer_std"] for v in PAPER_TABLE4["variant"]]
    ax.bar(x - 0.2, PAPER_TABLE4["eer"], 0.4, color=COLORS["paper"], label="Paper")
    ax.bar(x + 0.2, ours_eer, 0.4, yerr=ours_std, color=COLORS["full"], label="Ours (mean ± std, 3 runs)")
    for i, (p, o) in enumerate(zip(PAPER_TABLE4["eer"], ours_eer)):
        ax.text(i - 0.2, p + 0.8, f"{p:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.2, o + 0.8, f"{o:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, ["iForest only", "MixConv only", "sLSTM only", "Full"], fontsize=8)
    ax.set(ylabel="EER (%)  lower is better", title="Ablation (paper Table 4), Balabit, paper protocol")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_protocols(summary, variants=("full", "lstm", "full_noskip")):
    """How EER changes from the paper's split to session split to the official test set."""
    modes = ["paper", "session", "official"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(modes))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        vals = [ours(summary, m, v)["eer_mean"] for m in modes]
        errs = [ours(summary, m, v)["eer_std"] for m in modes]
        ax.bar(x + (i - (len(variants) - 1) / 2) * w, vals, w, yerr=errs, color=COLORS[v], label=VARIANT_LABEL[v])
    ax.axhline(2.87, color="#555", ls=":", lw=1)
    ax.text(2.45, 3.3, "paper's reported EER (2.87%)", fontsize=7, color="#555", ha="right")
    ax.set_xticks(x, ["Paper split\n(random windows)", "Session split\n(no shared sessions)", "Official test set\n(816 labelled sessions)"], fontsize=8)
    ax.set(ylabel="EER (%)  lower is better", title="Same models, three evaluation protocols (iForest)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_overlap():
    df = pd.read_csv(DATA / "overlap.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    labels = [f"stride {s}\n({o}% overlap)" for s, o in zip(df["stride"], df["overlap_pct"])]
    ax.bar(labels, df["eer"], color=[COLORS["paper"], COLORS["full"]], width=0.5)
    for i, e in enumerate(df["eer"]):
        ax.text(i, e + 0.3, f"EER {e:.2f}%\nAUC {df['auc'][i]:.2f}%", ha="center", fontsize=8)
    ax.set(ylabel="EER (%)", title="Window overlap, full model, paper split", ylim=(0, max(df["eer"]) * 1.35))
    _style(ax)
    fig.tight_layout()
    return fig


def fig_authenticators(summary, mode="paper"):
    auths = ["iforest", "ocsvm", "centroid", "iforest_pca"]
    names = {"iforest": "Isolation Forest\n(paper)", "ocsvm": "One-class SVM", "centroid": "Distance to\nuser mean",
             "iforest_pca": "PCA + iForest"}
    variants = ["full", "lstm", "full_noskip"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(auths))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        vals = [ours(summary, mode, v, a)["eer_mean"] for a in auths]
        ax.bar(x + (i - 1) * w, vals, w, color=COLORS[v], label=VARIANT_LABEL[v])
    ax.axhline(2.87, color="#555", ls=":", lw=1)
    ax.set_xticks(x, [names[a] for a in auths], fontsize=8)
    ax.set(ylabel="EER (%)", title=f"Authenticator comparison ({mode} protocol)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
