"""Generate benchmark/kaggle.ipynb (run from the repository root)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Benchmark on Kaggle
Same code, protocol (70/20/10 per user in time order) and scoring as `benchmark/colab.ipynb`.

Settings: **Accelerator GPU T4 x2** (one is used), **Internet on**. Then **Save Version → Save & Run All**.
Run one dataset per version. To continue an unfinished run, add its output as an input: finished users are reused.
""")
code("""
DATASETS = "balabit"          # then "dfl"
METHODS = "durmaz"

import os, shutil, subprocess
from pathlib import Path
if subprocess.run(["nvidia-smi", "-L"]).returncode != 0:
    raise SystemExit("No GPU: choose GPU T4 x2 under Settings > Accelerator.")
""")
code("""
REPO, OUT = Path("/tmp/IIT-GHY"), Path("/kaggle/working/benchmark")
CACHE = Path("/tmp/samples")
if not REPO.exists():
    !git clone -q --depth 1 https://github.com/Arunodoy18/IIT-GHY.git {REPO}
os.chdir(REPO)
!pip install -q -e .
OUT.mkdir(parents=True, exist_ok=True)
for old in Path("/kaggle/input").rglob("partial"):           # users finished in an earlier version
    shutil.copytree(old.parent, OUT, dirs_exist_ok=True)
for d in DATASETS.split(","):
    !bash scripts/download_data.sh {d}
""")
code("""
# checks the real network end to end in in a separate folder
!python -m benchmark.run --dataset {DATASETS.split(",")[0]} --method {METHODS} --users 3 --quick --device cuda --cache /tmp/quick --out /tmp/quick_out
""")
code("""
!python -m benchmark.run --dataset {DATASETS} --method {METHODS} --device cuda --cache {CACHE} --out {OUT}
""")
code("""
import pandas as pd
from IPython.display import display
from benchmark.run import summarise
display(summarise(OUT).round(4))
per_user = pd.read_csv(OUT / "per_user.csv")
display(per_user.pivot_table(index="user", columns=["dataset", "method"], values=["AUC", "EER"]).round(3))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.validate(nb)
out = Path("benchmark/kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)
