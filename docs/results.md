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

## Diagnostics on the official test set and SapiMouse

3 repeats, stride 32. Cells: AUC / EER (%). Official = session-level scores on Balabit's 816 labelled
test sessions. SapiMouse users scored here were never seen by the extractor.

| Setting | Variant | iforest | iforest_pca | ocsvm | centroid |
|---|---|---|---|---|---|
| Balabit official | full | 86.58 / 18.93 | 89.33 / 16.88 | 88.26 / 18.73 | 89.51 / 17.31 |
| Balabit official | lstm | 88.60 / 16.71 | 88.96 / 15.66 | 90.60 / 16.45 | **92.16 / 14.82** |
| Balabit official | full_noskip | 87.13 / 17.27 | 88.04 / 18.43 | 87.87 / 19.17 | 89.22 / 16.91 |
| SapiMouse paper | full | 89.88 / 17.11 | 81.65 / 25.24 | 88.65 / 18.34 | 84.66 / 22.20 |
| SapiMouse paper | lstm | 91.63 / 15.27 | 84.81 / 22.31 | 91.32 / 15.57 | 90.02 / 17.02 |
| SapiMouse paper | full_noskip | 92.12 / 14.63 | 86.10 / 21.04 | **92.32 / 14.21** | 90.30 / 16.53 |
| SapiMouse session | full | 85.11 / 21.52 | 76.47 / 29.65 | 82.32 / 24.22 | 80.72 / 25.59 |
| SapiMouse session | lstm | 86.78 / 19.93 | 78.82 / 27.69 | 85.38 / 21.59 | 86.05 / 20.88 |
| SapiMouse session | full_noskip | **87.48 / 19.35** | 80.07 / 26.48 | 86.36 / 20.38 | 86.23 / 20.72 |

Official mode, window-level (single 160-event decision): best is lstm + centroid, 88.16 / 17.78.
Official-mode standard deviations are large (±1.5–3 points), so differences there under ~2 points are noise.

**Paper reports (SapiMouse):** 99.10 / 3.14.

### What holds across all five settings
1. **Removing the shortcut always helps the full model** (iForest EER): Balabit paper 6.15 → 4.56,
   session 13.62 → 11.80, official 18.93 → 17.27, SapiMouse paper 17.11 → 14.63, session 21.52 → 19.35.
2. **full_noskip vs plain LSTM is mixed:** ahead on SapiMouse and Balabit paper mode, behind on the
   official set. Neither is clearly better.
3. **The best authenticator depends on whether the users were seen in training.** Balabit (extractor trained
   on the same 10 people): centroid / OCSVM win. SapiMouse (unseen users): the paper's iForest is as good or
   better. For Phase 2 (a new user enrolling) the SapiMouse result is the relevant one.
4. **PCA whitening hurts on SapiMouse** (6–8 EER points) and is neutral on the official set.
5. **SapiMouse is far from the paper's 3.14% EER:** best 14.21% (random split) and 19.35% (cross-session).

## Fix B: embed the input before the sLSTM

`full_embed` passes the 12 input features through `Linear(12 → 128)` and runs the whole sLSTM on the result, so x_t and h_t
have the same size and Eq. 10 holds as written, with an identity shortcut. Balabit, paper mode, 3 repeats, stride 32.
Cells: AUC / EER (%).

| Variant | Params | iforest | iforest_pca | ocsvm | centroid |
|---|---|---|---|---|---|
| full (x_t projected on the shortcut) | 113,728 | 98.19 / 6.15 | 95.92 / 8.98 | 98.05 / 5.34 | 96.07 / 8.50 |
| full_noskip (Fix A, no shortcut) | 112,064 | 98.94 / 4.56 | 97.68 / 6.68 | 99.04 / 3.56 | 98.08 / 5.42 |
| full_embed (Fix B) | 187,968 | 98.85 / 4.63 | 97.11 / 7.08 | 98.89 / 3.59 | 97.59 / 5.70 |

1. **Fix B is level with Fix A** and keeps Eq. 10 intact. So the loss in `full` comes from how x_t was resized, not
   from having a shortcut at all.
2. **Fix B is probably not the authors' exact design.** It has 188k parameters; the paper reports 114.4k, which `full` and
   `full_noskip` match. Some of its gain may come from the extra size.
3. **On the stricter protocols the two fixes cannot be separated** (iForest, AUC / EER; Fix B run on a Colab T4):

| Mode | full | full_noskip (Fix A) | full_embed (Fix B) |
|---|---|---|---|
| session | 92.81 / 13.62 | 94.12 ± 0.69 / 11.80 ± 0.44 | 93.58 ± 0.85 / 12.26 ± 0.92 |
| official | 86.58 / 18.93 | 87.13 ± 2.54 / 17.27 ± 2.11 | 86.85 ± 3.96 / 18.14 ± 3.89 |

### Selected model: full_noskip (Fix A)
Rule: the paper's iForest scorer, 3-seed means, consistent across all three modes, and the smaller model when results are within
noise. Fix A has the lowest mean EER of the three sLSTM-MixConv versions in every mode, at a size (112k) close to the paper's.
The variants were compared on test results, so its advantage may be slightly optimistic; on the official set it is within noise.

## Overfitting check

Accuracy at the early-stopping epoch, mean of 3 seeds:

| Mode | Variant | Train | Validation |
|---|---|---|---|
| paper | full | 98.7 | 97.9 |
| paper | full_embed | 98.9 | 98.5 |
| session | full | 98.9 | 98.6 |
| official | full | 92.8 | 80.9 |
| official | lstm | 95.9 | 84.6 |

Paper and session modes validate on randomly chosen windows, which overlap training windows by up to 80%, so they cannot reveal
overfitting to sessions. Official mode validates on unseen sessions and shows a gap of about 12 points.
The one-class SVM was picked by its test score, so treat its results as exploratory; the main comparison uses the paper's iForest.

### Do standard overfitting controls help? No, in this setup
`full_noskip`, session mode, 3 seeds, iForest. Settings were chosen on validation sessions only, before scoring on test sessions.

| Training | Best epoch (per seed) | AUC | EER |
|---|---|---|---|
| Early stopping on random windows (used everywhere else) | 21, 27, 20 | 94.12 ± 0.69 | **11.80 ± 0.44** |
| Early stopping on whole held-out sessions | 3, 5, 1 | 90.30 ± 0.43 | 16.42 ± 0.99 |
| Same, plus tuned dropout (0 / 0.3) and weight decay (0.01 / 0.1) | 3, 5, 1 | 90.12 ± 0.87 | 16.47 ± 1.31 |

- Early stopping on unseen sessions ends training after 1-5 epochs and leaves the extractor undertrained. Those runs also
  train on fewer sessions, so the two effects are not separated here.
- Validation never chose dropout. It chose weight decay 0.01 twice and 0.1 once, with no gain on test.
- The session-mode test result of 11.80 is still valid: its test sessions are never used for training or validation.
- The classifier's loss on unseen sessions is therefore a poor guide to authentication quality. A validation *EER* would be
  a better stopping signal.

## Next experiments
- Session mode: early stopping on validation EER instead of classification loss.
- Re-check Gap 2: alternative placements of the switch (e.g. inside the recurrence).
- Phase 2 live demo, using full_noskip or lstm + iForest.
