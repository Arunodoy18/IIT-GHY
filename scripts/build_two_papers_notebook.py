"""Generate notebooks/colab_two_papers.ipynb: Ciaramella 2022 and Szilagyi 2024 on a Google Colab GPU."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Two mouse-dynamics papers, reproduced

| | Paper | Data | Method |
|---|---|---|---|
| **A** | Ciaramella et al., *Continuous and Silent User Authentication Through Mouse Dynamics and Explainable Deep Learning*, ICMLA 2022 | Balabit, 816 labelled sessions | Draw each session as an image, classify legal / illegal with a CNN, explain with Grad-CAM |
| **B** | Szilágyi et al., *Elevating Security: Mouse Dynamics in Behavior Biometrics for User Identity Authentication*, LINDI 2024 | DFL, 21 users | Cut the mouse log into actions, 23 features each, one LSTM per user |

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**, and allow Google Drive when asked.
If Colab disconnects, do the same again: finished models are reused. Details and assumptions: `docs/two_papers.md`.
""")
code("""
#@title Settings and GPU check
SAVE_TO_DRIVE = True   #@param {type:"boolean"}
IMAGE_REPEATS = 1      #@param {type:"integer"}
LSTM_FOLDS = 1         #@param {type:"integer"}

import subprocess
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")
""")
code("""
#@title Connect Drive, get the code and both datasets (DFL is about 890 MB)
import os, shutil, sys
from pathlib import Path

REPO = Path("/content/IIT-GHY")
OUT = REPO / "results/two_papers"
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/IIT-GHY-results/two_papers")
if not REPO.exists():
    !git clone --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
!pip install -q -e .
!bash scripts/download_data.sh balabit
OUT.mkdir(parents=True, exist_ok=True)
Path("data/cache").mkdir(parents=True, exist_ok=True)
saved = OUT / "actions_dfl.npz"
if saved.exists():                      # already extracted in an earlier session
    shutil.copy(saved, "data/cache/actions_dfl.npz")
else:
    !bash scripts/download_data.sh dfl
print("results folder:", OUT)
""")
md("""
## Paper A. Sessions as images
One session becomes a 2×2 picture: movement (green), dragging (blue), clicks (red), releases (yellow).
""")
code("""
import matplotlib.pyplot as plt
import numpy as np
from mouseauth import session_images as SI

img, legal, session, user = SI.load_images("data/balabit", "data/cache")
print(img.shape, "legal:", legal.sum(), "illegal:", (legal == 0).sum())
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for a, i in zip(ax, [*np.flatnonzero(legal == 1)[:2], *np.flatnonzero(legal == 0)[:2]]):
    a.imshow(img[i]); a.set_title(f"{user[i]}, {'legal' if legal[i] else 'illegal'}"); a.axis("off")
plt.show()
""")
md("""
Four CNNs with the paper's settings (Table III), each trained twice:

* **paper**: augment 816 images to 16,000, then split at random, as the paper describes. Copies of one session land on both sides.
* **session**: split the sessions first, then augment. The test sessions are new to the model.
""")
code("""
!python -m mouseauth.session_images --model all --split paper,session --repeats {IMAGE_REPEATS} --device cuda --quiet --out "{OUT}/images"
""")
code("""
import json
import pandas as pd
from IPython.display import display

runs = [json.loads(f.read_text()) for f in sorted((OUT / "images").glob("*_seed*.json"))]
rows = []
for m in SI.SETTINGS:
    row = {"model": m, "paper accuracy": SI.PAPER[m][0], "paper AUC": SI.PAPER[m][1]}
    for split in ["paper", "session"]:
        t = [r["test"] for r in runs if r["model"] == m and r["split"] == split]
        if t:
            row[f"ours, {split} split: accuracy"] = np.mean([x["accuracy"] for x in t])
            row[f"ours, {split} split: AUC"] = np.mean([x["auc"] for x in t])
    rows.append(row)
display(pd.DataFrame(rows).round(4))
o = [r["overlap"] for r in runs if r["split"] == "paper"]
if o:
    print(f"paper split: {100*o[0]['same_session']:.0f}% of test images come from a session that is also in training; "
          f"{100*o[0]['identical_image']:.0f}% are pixel-for-pixel copies of a training image")
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for a, split in zip(ax, ["paper", "session"]):
    for r in runs:
        if r["model"] == "vgg16" and r["split"] == split and r["seed"] == 0:
            a.plot(r["history"]["train_acc"], "r:", label="train"); a.plot(r["history"]["val_acc"], "b.-", label="validation")
            a.legend()
    a.set_title(f"VGG-16, {split} split (paper Fig. 5)"); a.set_xlabel("epoch")
ax[0].set_ylabel("accuracy"); plt.show()
""")
md("### Grad-CAM (paper Figs. 6, 7)\nBright areas pushed VGG-16 towards its answer.")
code("""
import torch
w = OUT / "images/vgg16_paper.pt"
if w.exists():
    model = SI.build_model("vgg16"); model.load_state_dict({k: v.float() for k, v in torch.load(w, map_location="cpu").items()})
    X = SI.plain(img)
    pick = [*np.flatnonzero(legal == 1)[:2], *np.flatnonzero(legal == 0)[:2]]
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.5))
    for c, i in enumerate(pick):
        cam, cls, p = SI.grad_cam(model, X[i])
        pic = X[i].permute(1, 2, 0).numpy()
        ax[0, c].imshow(pic); ax[0, c].set_title(f"true: {['illegal', 'legal'][legal[i]]}")
        ax[1, c].imshow(pic); ax[1, c].imshow(cam, alpha=0.5, cmap="viridis"); ax[1, c].set_title(f"said {['illegal', 'legal'][cls]} ({p:.0%})")
    for a in ax.ravel(): a.axis("off")
    plt.show()
""")
md("""
## Paper B. Mouse actions and an LSTM
Each log is cut into moves, clicks and drags; each action gets 23 features. For every user, an LSTM reads *n* actions in a
row and decides "this user or not". The test block is 20% of each user's data in one piece, as in the paper.
""")
code("""
!python -m mouseauth.action_lstm --dataset dfl --steps 10,20,5,2,1 --folds {LSTM_FOLDS} --split paper --device cuda --out "{OUT}/actions"
if not saved.exists():
    shutil.copy("data/cache/actions_dfl.npz", saved)
""")
md("""
### Why might the paper's numbers be so high?
One thing to rule out: if overlapping sequences are split at random, test sequences share actions with training ones. This is
**not** what the paper says it did. It shows how far such an overlap could raise the scores.
""")
code("""
!python -m mouseauth.action_lstm --dataset dfl --steps 10 --folds 1 --split random --device cuda --out "{OUT}/actions"
""")
code("""
from mouseauth import action_lstm as AL
s = AL.summarise(OUT / "actions")
paper = pd.DataFrame([{"split": "reported in the paper", "steps": n, "precision": v[0], "recall": v[1], "f1": v[2], "auc": v[3], "accuracy": v[4]}
                      for n, v in AL.PAPER.items()])
display(pd.concat([paper, s]).sort_values(["steps", "split"]).round(4).reset_index(drop=True))
acts = AL.load_actions("data/dfl", "dfl")
print(f"actions extracted: {sum(map(len, acts.values())):,} (paper: 508,546)")
""")
code("""
#@title Download the result files as a zip
from google.colab import files
tmp = Path("/content/two_papers"); shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns("*.pt", "*.npz"))
files.download(shutil.make_archive("/content/two_papers_results", "zip", tmp))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.validate(nb)
out = Path("notebooks/colab_two_papers.ipynb")
nbf.write(nb, out)
print("wrote", out)
