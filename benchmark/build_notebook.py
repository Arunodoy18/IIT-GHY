"""Generate benchmark/colab.ipynb (run from the repository root)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Four papers, one protocol
Tao 2026 (sLSTM-MixConv), Ciaramella 2022 (session images + CNN), Szilágyi 2024 (action LSTM) and
Durmaz 2023 (speed-coloured images + ResNet-50), each run on Balabit and DFL.
Every user's events, in time order: first 70% training, next 20% validation, last 10% test. Scored by AUC and EER.

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**, and allow Google Drive when asked.
If Colab disconnects, do the same again: finished steps are reused. Protocol and results: `benchmark/README.md`.
""")
code("""
#@title Settings and GPU check
SAVE_TO_DRIVE = True                          #@param {type:"boolean"}
DATASETS = "balabit,dfl"                      #@param {type:"string"}
METHODS = "szilagyi,tao,ciaramella,durmaz"    #@param {type:"string"}

import subprocess
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU. Use Runtime > Change runtime type > T4 GPU, then Run all again.")
""")
code("""
#@title Connect Drive, get the code and the data
import os, shutil
from pathlib import Path

REPO = Path("/content/IIT-GHY")
OUT = REPO / "results/benchmark"
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/IIT-GHY-results/benchmark")
CACHE = OUT / "samples"                       # prepared samples, kept so a new session skips that step
if REPO.exists():
    !git -C {REPO} pull -q
else:
    !git clone --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
!pip install -q -e .
CACHE.mkdir(parents=True, exist_ok=True)
need = [d for d in DATASETS.split(",") if not all((CACHE / f"bench_{d}_{m}.npz").exists() for m in METHODS.split(","))]
for d in need:
    !bash scripts/download_data.sh {d}
print("results folder:", OUT)
""")
md("""
## Run
For each dataset: cut every user's events 70/20/10, build each method's samples, then train and score each method.
Szilágyi trains one model per user, Tao one shared model plus one Isolation Forest per user, Ciaramella and Durmaz one CNN per user.
""")
code("""
!python -m benchmark.run --dataset {DATASETS} --method {METHODS} --device cuda --cache "{CACHE}" --out "{OUT}"
""")
code("""
#@title Comparison table (AUC and EER: mean over users)
import pandas as pd
from IPython.display import display
from benchmark.run import summarise
display(summarise(OUT).round(4))
per_user = pd.read_csv(OUT / "per_user.csv")
display(per_user.pivot_table(index="user", columns=["dataset", "method"], values=["AUC", "EER"]).round(3))
""")
code("""
#@title Download the result files as a zip
from google.colab import files
tmp = Path("/content/benchmark_results"); shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(OUT, tmp, ignore=shutil.ignore_patterns("samples", "*.npz", "*.tmp"))
files.download(shutil.make_archive("/content/benchmark_results", "zip", tmp))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.validate(nb)
out = Path("benchmark/colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
