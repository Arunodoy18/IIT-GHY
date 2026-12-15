"""Generate papers/szilagyi_2024/colab.ipynb (run from the repository root)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Mouse actions and an LSTM, reproduced
Szilágyi et al., *Elevating Security: Mouse Dynamics in Behavior Biometrics for User Identity Authentication*, LINDI 2024. Dataset: DFL, 21 users.

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**, and allow Google Drive when asked.
If Colab disconnects, do the same again: finished models are reused. Assumptions and results: `papers/szilagyi_2024/README.md`.
""")
code("""
#@title Settings and GPU check
SAVE_TO_DRIVE = True   #@param {type:"boolean"}
FOLDS = 5              #@param {type:"integer"}

import subprocess
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")
""")
code("""
#@title Connect Drive, get the code and the data
import os, shutil, sys
from pathlib import Path

REPO = Path("/content/IIT-GHY")
OUT = REPO / "results/szilagyi_2024"
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/IIT-GHY-results/szilagyi_2024")
    old = OUT.parent / "two_papers/actions"          # where the first combined run saved this paper
    if old.exists() and not OUT.exists():
        shutil.move(old, OUT)
if REPO.exists():
    !git -C {REPO} pull -q
else:
    !git clone --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
sys.path[:0] = [str(REPO / "src"), str(REPO / "papers/szilagyi_2024")]
!pip install -q -e .
OUT.mkdir(parents=True, exist_ok=True)
Path("data/cache").mkdir(parents=True, exist_ok=True)
for f in (REPO / "papers/szilagyi_2024/results").glob("dfl_*.json"):   # models finished in earlier sessions, from GitHub
    if not (OUT / f.name).exists():
        shutil.copy(f, OUT / f.name)
saved = OUT / "actions_dfl.npz"
first = OUT.parent / "two_papers/actions_dfl.npz"
if first.exists() and not saved.exists():
    shutil.copy(first, saved)
if saved.exists():                      # already extracted in an earlier session
    shutil.copy(saved, "data/cache/actions_dfl.npz")
else:
    !bash scripts/download_data.sh dfl
print("results folder:", OUT)
""")
md("""
## Mouse actions and an LSTM
Each log is cut into moves, clicks and drags; each action gets 23 features. For every user, an LSTM reads *n* actions in a
row and decides "this user or not". The test block is 20% of each user's data in one piece, as in the paper.
""")
code("""
!python papers/szilagyi_2024/action_lstm.py --dataset dfl --steps 10,20,5,2,1 --folds {FOLDS} --split paper --device cuda --out "{OUT}"
if not saved.exists():
    shutil.copy("data/cache/actions_dfl.npz", saved)
""")
md("""
### Why might the paper's numbers be so high?
One thing to rule out: if overlapping sequences are split at random, test sequences share actions with training ones. This is
**not** what the paper says it did. It shows how far such an overlap could raise the scores.
""")
code("""
!python papers/szilagyi_2024/action_lstm.py --dataset dfl --steps 10 --folds 1 --split random --device cuda --out "{OUT}"
""")
code("""
import pandas as pd
from IPython.display import display
import action_lstm as AL
s = AL.summarise(OUT)
paper = pd.DataFrame([{"split": "reported in the paper", "steps": n, "precision": v[0], "recall": v[1], "f1": v[2], "auc": v[3], "accuracy": v[4]}
                      for n, v in AL.PAPER.items()])
display(pd.concat([paper, s]).sort_values(["steps", "split"]).round(4).reset_index(drop=True))
acts = AL.load_actions("data/dfl", "dfl")
print(f"actions extracted: {sum(map(len, acts.values())):,} (paper: 508,546)")
""")
code("""
#@title Download the result files as a zip
from google.colab import files
tmp = Path("/content/szilagyi_2024"); shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns("*.pt", "*.npz"))
files.download(shutil.make_archive("/content/szilagyi_2024_results", "zip", tmp))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.validate(nb)
out = Path("papers/szilagyi_2024/colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
