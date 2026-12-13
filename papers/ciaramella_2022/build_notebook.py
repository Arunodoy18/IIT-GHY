"""Generate papers/ciaramella_2022/colab.ipynb (run from the repository root)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Mouse sessions as images, reproduced
Ciaramella et al., *Continuous and Silent User Authentication Through Mouse Dynamics and Explainable Deep Learning*, ICMLA 2022. Dataset: Balabit.

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**, and allow Google Drive when asked.
If Colab disconnects, do the same again: finished models are reused. Assumptions and results: `papers/ciaramella_2022/README.md`.
""")
code("""
#@title Settings and GPU check
SAVE_TO_DRIVE = True   #@param {type:"boolean"}
REPEATS = 1            #@param {type:"integer"}

import subprocess
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")
""")
code("""
#@title Connect Drive, get the code and the data
import os, shutil, sys
from pathlib import Path

REPO = Path("/content/IIT-GHY")
OUT = REPO / "results/ciaramella_2022"
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/IIT-GHY-results/ciaramella_2022")
    old = OUT.parent / "two_papers/images"          # where the first combined run saved this paper
    if old.exists() and not OUT.exists():
        shutil.move(old, OUT)
if REPO.exists():
    !git -C {REPO} pull -q
else:
    !git clone --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
sys.path[:0] = [str(REPO / "src"), str(REPO / "papers/ciaramella_2022")]
!pip install -q -e .
OUT.mkdir(parents=True, exist_ok=True)
Path("data/cache").mkdir(parents=True, exist_ok=True)
!bash scripts/download_data.sh balabit
print("results folder:", OUT)
""")
md("""
## Sessions as images
One session becomes a 2×2 picture: movement (green), dragging (blue), clicks (red), releases (yellow).
""")
code("""
import matplotlib.pyplot as plt
import numpy as np
import session_images as SI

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

The paper does not say whether VGG-16 starts from random or ImageNet weights, so both are run (`vgg16`, `vgg16_imagenet`).
""")
code("""
!python papers/ciaramella_2022/session_images.py --model all --split paper,session --repeats {REPEATS} --device cuda --quiet --out "{OUT}"
""")
code("""
import json
import pandas as pd
from IPython.display import display

runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*_seed*.json"))]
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
        if r["model"] == "vgg16_imagenet" and r["split"] == split and r["seed"] == 0:
            a.plot(r["history"]["train_acc"], "r:", label="train"); a.plot(r["history"]["val_acc"], "b.-", label="validation")
            a.legend()
    a.set_title(f"VGG-16 (ImageNet start), {split} split (paper Fig. 5)"); a.set_xlabel("epoch")
ax[0].set_ylabel("accuracy"); plt.show()
""")
md("### Grad-CAM (paper Figs. 6, 7)\nBright areas pushed VGG-16 towards its answer.")
code("""
import torch
w = OUT / "vgg16_imagenet_paper.pt"
if w.exists():
    model = SI.build_model("vgg16_imagenet", pretrained=False); model.load_state_dict({k: v.float() for k, v in torch.load(w, map_location="cpu").items()})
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
code("""
#@title Download the result files as a zip
from google.colab import files
tmp = Path("/content/ciaramella_2022"); shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns("*.pt", "*.npz"))
files.download(shutil.make_archive("/content/ciaramella_2022_results", "zip", tmp))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.validate(nb)
out = Path("papers/ciaramella_2022/colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
