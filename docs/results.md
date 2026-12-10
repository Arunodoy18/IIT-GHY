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

## Next experiments
- Standardize embeddings before the iForest.
- Swap the authenticator (one-class SVM, distance to user centroid).
- Switch gate without the shortcut projection of x_t.
- 3 repeats + baselines on SapiMouse.
