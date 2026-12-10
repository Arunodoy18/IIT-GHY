# Results

All numbers: mean ± std over 3 Monte Carlo repeats (seeds 0–2), window = 160 events,
stride = 32 (80% overlap), per-user Isolation Forest, AUC/EER averaged over users.
Reproduce with:

```bash
.venv/bin/mouseauth run --mode all --variant all --repeats 3 --stride 32 --quiet --out results/full
```

## Balabit: 3 modes × 5 variants

| Mode | Variant | AUC (%) | EER (%) | Params |
|---|---|---|---|---|
| paper | full (sLSTM + MixConv) | 98.19 ± 0.17 | 6.15 ± 0.30 | 113,728 |
| paper | lstm | **98.62 ± 0.16** | **5.23 ± 0.31** | 89,216 |
| paper | no_mixconv (sLSTM only) | 98.28 ± 0.51 | 5.98 ± 0.98 | 108,928 |
| paper | no_slstm (MixConv only) | 92.81 ± 0.50 | 13.92 ± 0.61 | 4,928 |
| paper | raw (iForest only) | 59.65 ± 1.79 | 42.22 ± 1.33 | 0 |
| session | full | 92.81 ± 0.76 | 13.62 ± 0.44 | 113,728 |
| session | lstm | **93.97 ± 0.89** | **12.22 ± 1.23** | 89,216 |
| session | no_mixconv | 93.54 ± 0.82 | 13.07 ± 0.40 | 108,928 |
| session | no_slstm | 88.59 ± 0.90 | 18.47 ± 0.68 | 4,928 |
| session | raw | 58.80 ± 1.74 | 42.98 ± 1.52 | 0 |
| official | full | 86.58 ± 2.88 | 18.93 ± 2.89 | 113,728 |
| official | lstm | **88.60 ± 2.83** | **16.71 ± 3.13** | 89,216 |
| official | no_mixconv | 84.46 ± 3.36 | 20.84 ± 2.87 | 108,928 |
| official | no_slstm | 79.00 ± 3.30 | 25.55 ± 2.69 | 4,928 |
| official | raw | 71.38 ± 0.30 | 29.51 ± 0.55 | 0 |

Official mode scores whole test sessions (mean of window scores). Window-level, full model:
AUC 83.4%, EER 22.2% (mean of 3 repeats).

**Paper reports (Balabit):** full 99.45 / 2.87, LSTM 97.61 / 5.21.

## SapiMouse (first run, 1 repeat, full model)

| Mode | AUC (%) | EER (%) |
|---|---|---|
| paper (60% users train extractor, random 50/50 split for the rest) | 89.48 | 17.36 |
| session (fit on 3-min, test on 1-min session) | 85.21 | 21.23 |

**Paper reports (SapiMouse):** 99.10 / 3.14.

## Findings so far

1. **Window overlap matters a lot.** Paper mode, full model, 1 run: non-overlapping windows give 94.31 / 12.63;
   stride 32 gives 98.03 / 6.21. With a random window split, overlapping windows put near-copies of test
   windows in training.
2. **Evaluation protocol matters more than architecture.** EER for the full model goes 6.2% (paper split)
   → 13.6% (session split) → 18.9% (Balabit's official labelled test set).
3. **The ablation ranking matches the paper's Table 4.** iForest alone is little better than chance; the
   recurrent branch carries most of the performance; MixConv alone is weak.
4. **The paper's two additions do not help in our implementation.** A plain LSTM is best in all three modes.
   The full model is the best *classifier* during training (val acc 97.9% vs 97.2% for LSTM), so the loss
   happens at the hand-off to the Isolation Forest. Experiments to test why are listed below.
5. **Gradient spikes occur in both LSTM and sLSTM** (max norms 20–53 vs 22–31), so the switch gate only
   partly reproduces the paper's Fig. 9.

## Diagnostics: why does plain LSTM beat the full model?

Balabit, 3 repeats, stride 32. `full_noskip` = full model with the switch gate's `(1 − s)·x_t` shortcut removed
(`hs_t = s_t · h_t`). Each trained network is scored by four authenticators. Cells: AUC / EER (%).

| Mode | Variant | iforest | iforest_pca | ocsvm | centroid |
|---|---|---|---|---|---|
| paper | full | 98.19 / 6.15 | 95.92 / 8.98 | 98.05 / 5.34 | 96.07 / 8.50 |
| paper | lstm | 98.62 / 5.23 | 98.18 / 5.96 | **99.36 / 3.20** | 98.37 / 4.97 |
| paper | full_noskip | 98.94 / 4.56 | 97.68 / 6.68 | 99.04 / 3.56 | 98.08 / 5.42 |
| session | full | 92.81 / 13.62 | 88.39 / 17.67 | 92.69 / 13.38 | 91.43 / 14.72 |
| session | lstm | 93.97 / 12.22 | 90.60 / 15.44 | 94.91 / 10.74 | **95.02 / 10.58** |
| session | full_noskip | 94.12 / 11.80 | 89.01 / 17.29 | 94.23 / 11.41 | 93.79 / 11.72 |

1. **The switch gate's input shortcut is what hurts.** Removing it takes the full model from 6.15 → 4.56 EER
   (paper) and 13.62 → 11.80 (session); with the paper's iForest it then beats plain LSTM in paper mode (4.56 vs 5.23)
   and roughly ties it in session mode (11.80 ± 0.44 vs 12.22 ± 1.23, within noise).
   Our reading of Eq. 10 (Gap 2: project x_t to 128 dims and mix it into the output) feeds per-window input
   statistics into the embedding, which vary within a user.
2. **PCA whitening hurts every model.** Whitening scales low-variance (mostly noise) directions up to the
   same size as the informative ones. The "too many dimensions" idea is not supported in this form.
3. **The authenticator matters as much as the network.** A one-class SVM on the plain LSTM gives
   **99.36 / 3.20** in paper mode, close to the paper's 99.45 / 2.87, and the best numbers in session mode come
   from LSTM + centroid / OCSVM. With strong authenticators, MixConv and the switch gate add nothing over LSTM.

## Next experiments
- Re-check Gap 2: alternative placements of the switch (e.g. shortcut on the LSTM *input* side, or switch
  applied inside the recurrence).
- Official mode and SapiMouse with `lstm` / `full_noskip` + `ocsvm`.
- 3 repeats + baselines on SapiMouse.
