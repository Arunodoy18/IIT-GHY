# How to present the reproduction to your mentor

## The one-line message
> "I implemented the paper end to end on Balabit. The baseline and the ablation pattern reproduce, but the headline
> 2.87% EER does not: I get 6.15% with the architecture as described, and 4.56% after removing the input shortcut in the
> switching gate, a detail the paper doesn't fully specify. I also show how much the numbers depend on the evaluation protocol."

Lead with this. Don't say "everything matches": the table on page 1 of the report shows it doesn't, and a mentor
trusts a student who says so up front.

## What to bring
1. **`reports/reproduction_report.pdf`**: 5 pages. Send it before the meeting or print it.
2. **`notebooks/balabit_reproduction.ipynb`**: open it in VS Code or Jupyter during the meeting. It already contains
   every output, so it works even without re-running. To show it live, run all cells (about 1 minute).
3. **The GitHub repo**: so he can check that the code is real and rerun it.

## Suggested order (15–20 minutes)

| # | Show | Say |
|---|---|---|
| 1 | Report page 1, summary box | The one-line message above |
| 2 | Notebook §1–2: raw data, a mouse trajectory | "This is the real Balabit data: 10 users, 2.2M mouse events. I cut it into 160-event windows, as in the paper." |
| 3 | Notebook §4: printed model, parameter table | "Same architecture: 113,728 parameters against the paper's 114.4k." |
| 4 | Notebook §5: training curves | "Trained with the paper's hyper-parameters. The full model reaches about 98% accuracy at telling the users apart." |
| 5 | Notebook §6: per-user ROC, live AUC/EER | "Authentication with one Isolation Forest per user, exactly as in the paper." |
| 6 | Report §2 table (green / yellow / red) | Go row by row: what matches, what's close, what differs |
| 7 | Report §3 | Why it differs: the shortcut, the authenticator, overlap and protocol |
| 8 | Report §5 | What's still to do, and ask which items he wants next |

## Status of each claim

| Paper claim | Status | One sentence |
|---|---|---|
| Model size ≈ 114.4k params | ✅ matches | 113,728 |
| LSTM baseline 97.61 / 5.21 | ✅ close | 98.62 / 5.23: EER identical |
| sLSTM-only 98.86 / 4.20 | 🟡 close | 98.28 / 5.98 |
| Component ranking (Table 4) | ✅ same order | iForest ≪ MixConv < sLSTM ≤ full |
| Full model 99.45 / 2.87 | ❌ not reproduced | 98.19 / 6.15 |
| sLSTM beats LSTM | ❌ not as written | Holds after removing the gate's input shortcut |
| sLSTM removes gradient spikes | 🟡 partly | Both show spikes; sLSTM's are smaller |
| **Our selected model: full, no shortcut (Fix A)** | 🟡 close | **98.94 / 4.56** with the paper's iForest; best of our sLSTM-MixConv versions in all three modes |
| Full model, input embedded first (Fix B) | 🟡 close | 98.85 / 4.63 with the paper's iForest; 188k params, paper has 114.4k |
| Best result we found | — | LSTM + one-class SVM: 99.36 / 3.20 |

## Questions he may ask, and honest answers

**"Why didn't you get 2.87%?"**
The paper leaves out at least five details: the input features, how the 12-dim input and 128-dim state are combined
in the switch gate, the training objective, window overlap, and the second split ratio. All are listed in
`docs/gaps.md`. The switch-gate detail alone moves EER from 6.15 to 4.56 (no shortcut) or 4.63 (input embedded first,
which keeps their equation as written).

**"Is the model overfitting?"**
On new sessions, partly. With whole sessions held out, training accuracy is about 93% and validation about 81%. The paper's
random split hides this, because overlapping windows land on both sides. I tried stopping on unseen sessions, dropout and
stronger weight decay. None helped: EER rose from 11.80 to about 16.4, because training stopped after 1-5 epochs.

**"Maybe your implementation is wrong?"**
Three checks say the pipeline itself is sound. The parameter count matches the paper's to within 0.6%. The LSTM
baseline matches the paper's EER exactly. And the ablation ranking is the same. If the pipeline were broken, those
wouldn't line up.

**"What is the session split / official test set?"**
The paper splits windows at random, so a test window can overlap a training window from the same recording. The
session split keeps whole recordings apart. The official set is Balabit's own labelled test data, which the paper
didn't use. These show how the method would do in practice.

**"Did you contact the authors?"**
Not yet. The paper says data is "available on request". You could offer to email them for the exact switch-gate
formulation and window stride. That's a good next step to suggest yourself.

**"What about the other baselines (FCN, TCN, AcLSTM-CNN …)?"**
Not implemented yet. They're listed under "not yet covered". Ask which ones he wants.

## Words to use and avoid
- Say **"reproduces"**, **"close to"**, **"does not reproduce"**, **"under our reading of the paper"**.
- Avoid **"matches exactly"** and **"same as the paper"** unless the table row is green.
- If you don't know an answer, say "I'll check and come back to you". Everything is in the repo, so you can.
