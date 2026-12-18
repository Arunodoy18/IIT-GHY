# IIT-GHY: continuous authentication from mouse dynamics

A reproduction (and an honest re-evaluation) of:

> X. Tao, Y. Huang, J. Liu, T. Wang, W. Zhao, C. Wang, J. Fu.
> **User identity authentication via spatiotemporal mouse dynamics modeling.**
> *Computer Networks* 287 (2026) 112502. doi:10.1016/j.comnet.2026.112502

The system keeps checking, after login, that the person moving the mouse is still the account owner.
A shared **sLSTM-MixConv** network turns each window of 160 mouse events into a feature vector,
and a personal **Isolation Forest** per user flags windows that do not look like that user.

## Roadmap
- **Phase 1: reproduction** (this repo now). Balabit (3 evaluation modes) and SapiMouse (2 modes), the baselines and ablations.
- **Phase 2: live demo.** A macOS mouse logger that enrolls you and scores your sessions in real time.

## For reviewers
- **`reports/reproduction_report.pdf`**: 5-page comparison with the paper (what reproduces, what doesn't, why)
- **`notebooks/balabit_reproduction.ipynb`**: step-by-step walkthrough with outputs, runs in about 1 minute using `models/`
- **`docs/gaps.md`**: every detail the paper leaves out and the choice we made

Rebuild them with `scripts/collect_results.py`, `scripts/build_report.py`, `scripts/build_notebook.py`
(then `jupyter nbconvert --to notebook --execute --inplace notebooks/balabit_reproduction.ipynb`).

## Run on Google Colab (no load on your own machine)
Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**.
- [Remaining experiments](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/notebooks/colab_experiments.ipynb): Fix B, session-level validation and overfitting controls. Saves to Google Drive and resumes after a disconnect.
- Two further papers, each in its own folder: [`papers/ciaramella_2022`](papers/ciaramella_2022) (sessions as images) and [`papers/szilagyi_2024`](papers/szilagyi_2024) (action LSTM).
- A fourth, Durmaz & Keskinöz 2023 (speed-coloured pictures + ResNet-50), is in [`papers/durmaz_2023`](papers/durmaz_2023), run under the common protocol only.
- The methods compared under one protocol (70/20/10 in time order, AUC and EER, Balabit and DFL): [`benchmark/`](benchmark), notebook [`benchmark/colab.ipynb`](benchmark/colab.ipynb).
- [Full implementation](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/notebooks/balabit_full_implementation.ipynb): the whole method, trained live.

## Setup
```bash
brew install uv                       # once
uv venv --python 3.11 && uv pip install -e ".[dev]" nbformat nbconvert ipykernel
bash scripts/download_data.sh         # Balabit -> data/balabit, SapiMouse raw logs -> data/sapimouse
.venv/bin/pytest -q                   # quick checks
```

## Run
```bash
# the paper's protocol, full model, 3 Monte Carlo repeats
.venv/bin/mouseauth run --mode paper --variant full --repeats 3

# everything: 3 modes × 5 variants, overlapping windows (stride 32)
.venv/bin/mouseauth run --mode all --variant all --repeats 3 --stride 32 --quiet

# SapiMouse (modes: paper, session)
.venv/bin/mouseauth run --dataset sapimouse --mode all --variant full --repeats 3 --stride 32
```
Results go to `results/` (one JSON per mode/variant plus training histories).

| `--mode` | Meaning |
|---|---|
| `paper` | Random 80/20 window split per user, as in the paper |
| `session` | Whole sessions are kept on one side of every split (no leakage between near-identical windows) |
| `official` | Train on Balabit `training_files`, test on the 816 labelled sessions in `public_labels.csv` |

On **SapiMouse** a random 60% of users train the extractor and the other 40% (never seen by it) are
authenticated, as in the paper. `paper` splits each test user's windows 50/50 at random;
`session` fits the iForest on the 3-minute session and tests on the 1-minute one.

| `--variant` | Meaning (paper Table 3 / Table 4) |
|---|---|
| `full` | sLSTM + MixConv + iForest (the proposed method) |
| `lstm` | Plain LSTM (no switching gate) |
| `no_mixconv` | sLSTM only |
| `no_slstm` | MixConv only |
| `raw` | iForest on raw windows, no network |

## Layout
```
src/mouseauth/
  data.py        Balabit and SapiMouse loaders
  preprocess.py  cleaning, 12 per-event features, 160-event windows
  models.py      SwitchingLSTM (sLSTM), MixConv1d, FeatureExtractor
  train.py       extractor training (AdamW, lr 2e-3, batch 64, early stop 5)
  protocols.py   the three evaluation modes + per-user iForest
  metrics.py     AUC, EER
  cli.py         `mouseauth run`
docs/gaps.md        what the paper leaves out and what we decided
docs/references.md  the paper's 32 references, by relevance
```

## Paper's reported numbers (targets)
| Dataset | AUC | EER |
|---|---|---|
| Balabit | 99.45% | 2.87% |
| SapiMouse | 99.10% | 3.14% |
