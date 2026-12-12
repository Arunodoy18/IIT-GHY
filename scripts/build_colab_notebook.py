"""Generate notebooks/colab_experiments.ipynb: the remaining training runs, on a Google Colab GPU.

    .venv/bin/python scripts/build_colab_notebook.py
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Remaining experiments on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/notebooks/colab_experiments.ipynb)

Trains on Google's GPU, so nothing runs on your own computer.

1. **Runtime → Change runtime type → T4 GPU → Save**
2. **Runtime → Run all**, and allow Google Drive access when asked (results are saved there)

If Colab disconnects, do the same two steps again. Finished runs are reused, so only the interrupted one restarts.

| Experiment | Question | Models trained |
|---|---|---|
| 1 | Does Fix B (`full_embed`) hold up on new sessions and on Balabit's official test set? | 6 |
| 2 | Does early stopping on whole unseen sessions help Fix A (`full_noskip`)? | 3 |
| 3 | Do dropout and stronger weight decay reduce overfitting? | 12 |
""")

code("""
#@title 1. Settings and GPU check
SAVE_TO_DRIVE = True   #@param {type:"boolean"}
REPEATS = 3            #@param {type:"integer"}

import subprocess
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")
""")

code("""
#@title 2. Get the code and the Balabit data
import os
from pathlib import Path

REPO = Path("/content/IIT-GHY")
if not REPO.exists():
    !git clone --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
!pip install -q -e .
!bash scripts/download_data.sh balabit

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/IIT-GHY-results")
else:
    OUT = REPO / "results"          # lost when the Colab session ends
OUT.mkdir(parents=True, exist_ok=True)
print("results folder:", OUT)
""")

md("""
## Experiment 1. Finish Fix B
Paper mode is already done (98.85 AUC / 4.63 EER). These are the two stricter protocols. The settings match every
earlier result: window 160, stride 32.
""")
code("""
!mouseauth run --mode session --variant full_embed --auth all --repeats {REPEATS} --stride 32 --device cuda --quiet --resume --out "{OUT}/fixB"
!mouseauth run --mode official --variant full_embed --auth all --repeats {REPEATS} --stride 32 --device cuda --quiet --resume --out "{OUT}/fixB"
""")

md("""
## Experiment 2. Validate on whole unseen sessions
Earlier session-mode runs picked validation windows at random, and those overlap training windows. Here about 20% of each
user's training sessions (at least one) are held out for early stopping. The model therefore trains on less data.
""")
code("""
!mouseauth run --mode session --variant full_noskip --val session --auth all --repeats {REPEATS} --stride 32 --device cuda --quiet --resume --out "{OUT}/session_val"
""")

md("""
## Experiment 3. Overfitting controls
Trains four settings per repeat (dropout 0 or 0.3, weight decay 0.01 or 0.1) and keeps the one with the lowest
**validation** loss. Only that one is scored on the test sessions, so the test data cannot influence the choice.
""")
code("""
!mouseauth run --mode session --variant full_noskip --tune --auth all --repeats {REPEATS} --stride 32 --device cuda --quiet --resume --out "{OUT}/session_tuned"
""")

md("""
## Results
Compare rows using the **Isolation Forest** column, the paper's scorer. Cells are AUC / EER (%) with the standard deviation
over repeats. The "earlier" rows were trained on an Apple GPU, so differences smaller than the standard deviations are noise.
""")
code("""
import json
import pandas as pd
from IPython.display import display

def load(folder, mode, variant):
    f = OUT / folder / f"result_balabit_{mode}_{variant}.json"
    return json.loads(f.read_text()) if f.exists() else None

def cell(a):
    return f"{100*a['auc_mean']:.2f} ± {100*a['auc_std']:.2f} / {100*a['eer_mean']:.2f} ± {100*a['eer_std']:.2f}"

old = pd.read_csv(REPO / "reports/data/summary.csv")
def old_cell(mode, variant, auth):
    r = old[(old["mode"] == mode) & (old["variant"] == variant) & (old["authenticator"] == auth)].iloc[0]
    return f"{r.auc_mean:.2f} ± {r.auc_std:.2f} / {r.eer_mean:.2f} ± {r.eer_std:.2f}"

AUTHS = {"iforest": "Isolation Forest", "ocsvm": "One-class SVM", "centroid": "Centroid"}
rows = []
for mode in ["session", "official"]:
    for variant, name in [("full", "Original full"), ("full_noskip", "Fix A")]:
        rows.append({"mode": mode, "model": f"{name} (earlier)", **{n: old_cell(mode, variant, a) for a, n in AUTHS.items()}})
    new = [("fixB", "full_embed", "Fix B")]
    if mode == "session":
        new += [("session_val", "full_noskip", "Fix A, session validation"), ("session_tuned", "full_noskip", "Fix A, tuned")]
    for folder, variant, name in new:
        r = load(folder, mode, variant)
        rows.append({"mode": mode, "model": name, **{n: cell(r["by_auth"][a]) if r else "not finished" for a, n in AUTHS.items()}})
display(pd.DataFrame(rows))

r = load("session_tuned", "session", "full_noskip")
if r:
    for i, run in enumerate(r["runs"]):
        best = min(run["tuning"], key=lambda t: t["val_loss"])
        print(f"repeat {i + 1}: validation chose dropout {best['dropout']}, weight decay {best['weight_decay']}")
""")

code("""
#@title Download all results as a zip
import shutil
from google.colab import files
files.download(shutil.make_archive("/content/colab_results", "zip", OUT))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path("notebooks/colab_experiments.ipynb")
nbf.write(nb, out)
print("wrote", out)
