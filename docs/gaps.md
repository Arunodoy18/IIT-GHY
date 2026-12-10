# Gaps in the paper and the decisions we made

The paper (Tao et al., *Computer Networks* 287, 2026, doi:10.1016/j.comnet.2026.112502)
releases no code ("data will be made available on request"). Wherever it is silent,
we made the choice below. Each one is a single place in the code, so it can be changed.

| # | Gap | What the paper says | Our decision | Code |
|---|-----|---------------------|--------------|------|
| 1 | Input features | "timestamp, button type, mouse state, X and Y"; data "cleaned, transformed and formatted" | Per event: dx, dy, dt (client timestamp, capped at 2 s), vx, vy (signed log1p), one-hot state (6), right-button flag → **12 features**. Cleaning: drop coords ≥ 10 000 (Balabit uses 65535 as invalid), drop exact duplicates. | `preprocess.py` |
| 2 | sLSTM dimension mismatch | `hs_t = (1−s_t)·x_t + s_t·h_t`, but x_t is ~12-dim and h_t is 128-dim | Linear projection of x_t to 128 on the shortcut path. The LSTM itself reads the raw 12 features, which keeps the total size close to the paper's 114.4k parameters. | `models.SwitchingLSTM` |
| 2b | Which state is recurrent | Not stated whether h_t or hs_t feeds the next step | Standard LSTM recurrence on h_t; the switch is applied at the output (lets the LSTM run as one fused kernel). | `models.SwitchingLSTM` |
| 3 | Extractor training objective | Algorithm 1 only says `out ← Linear(concat(sLSTM, MixConv))`; Fig. 10 shows training *accuracy* | Train with a user-classification head (cross-entropy), then drop the head. 128-dim embedding. Temporal mean pooling on sLSTM, global average pooling on MixConv. | `models.FeatureExtractor`, `train.py` |
| 3b | MixConv details | 32 output channels, "multi-scale kernels" | Pointwise conv 12→32, four groups of 8 with depthwise kernels 3/5/7/9, BatchNorm, LeakyReLU. | `models.MixConv1d` |
| 4 | Evaluation protocol | Random 80/20 per-user split (Balabit) | Three modes: **paper** (as written), **session** (no session on both sides), **official** (Balabit's labelled test set). | `protocols.py` |
| 4b | Second split in Algorithm 1 | `feature_train, feature_test ← train_test_split(feature)`, ratio not given | 50/50 per user. | `protocols.run_paper` |
| 4c | Window overlap | Not stated | Non-overlapping (stride = 160) by default; `--stride` to change. | `preprocess.make_windows` |
| 5 | "11.98 s authentication time" | Whole authentication phase, excluding training (Table 3 note) | We report compute per window separately from data-collection time. One decision needs 160 events, which takes about 10–60 s of real use in Balabit (median 2.8 events/s over a session). | — |

## SapiMouse specifics
- The SapiMouse GitHub repo only ships preprocessed |dx|,|dy| blocks of 128. We use the **raw logs** from the
  authors' page (`sapimouse.zip`) so both datasets go through the same 12-feature pipeline.
- Timestamps are milliseconds there (seconds in Balabit); the loader converts them.
- Paper: "60% of the users ... for the feature extraction model, the remaining 40% ... for identity
  authentication". The within-user fit/test split is not given: `paper` mode uses a random 50/50 window split,
  `session` mode fits on the 3-min session and tests on the 1-min session.

## Things we kept exactly as the paper says
- Window size 160 events; sLSTM 128 hidden; MixConv 32 channels; LeakyReLU.
- AdamW, lr 0.002, batch 64, up to 100 epochs, early stopping patience 5.
- One Isolation Forest per user, trained on that user's genuine features only.
- Metrics: AUC and EER, averaged over users and over Monte Carlo repetitions.

## Things the paper does not specify that we left at library defaults
- Isolation Forest: 100 trees, `max_samples="auto"`, contamination unused (we threshold scores).
- Early-stopping validation: 10% of the extractor's training windows (paper/session modes) or the held-out
  session per user (official mode).
