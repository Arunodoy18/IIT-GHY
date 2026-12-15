# Szilágyi et al. 2024: mouse actions and an LSTM
*Elevating Security: Mouse Dynamics in Behavior Biometrics for User Identity Authentication.* doi:10.1109/LINDI63813.2024.10820440

DFL dataset (21 users) → moves, clicks, drags → 23 features → 3×LSTM(128), average pooling, 2×Dense(64) → one binary model per user.
Paper: 10 actions give AUC 0.9997 and F1 0.964; 20 actions give AUC 1.0000 and F1 0.995.

| Not stated | Our choice |
|---|---|
| Minimum action length ("very short moves" dropped) | 4 events |
| Feature scaling | Signed log, then standardised on training data |
| Step between sequences | 1 action, never crossing a split boundary |
| Batch size, learning rate | 2048, 0.001 |
| Epochs | Up to 100 as in the paper. Loss is checked 4 times per epoch; training stops after 10 checks without improvement |
| Angle formula `arctan(dy/dx)` is undefined for vertical moves | `arctan2` |
| Folds | The paper averages 5. The notebook runs all 5 (`FOLDS`); fold 0 alone takes about 1.5 hours of GPU time |

**Point to raise:** the paper keeps the epoch with the lowest loss on the **test** data. We report that rule (`by_test`) and the
honest one, choosing on validation data (`by_val`), from the same training run. Validation takes 10% of the training data.

**What we could not match:** the paper counts 508,546 actions; we extract 1,765,076 from the same 21 users. Dropping short moves
does not explain it: 5 events leave 1,704,271, 10 leave 1,422,112, and only a cutoff between 50 and 75 events would reach the
paper's number. The paper also disagrees with itself: the text says 23 features, Fig. 1 shows 19, and the 115,963 test sequences
in Fig. 3 would be 23% of 508,546, not 20%.

## Protocol
The paper's: for each user, 20% of every person's actions, in one consecutive block, is the test set and the rest trains the model.
The block slides through the data in 5 folds. The user's actions are positive, the other 20 users' are negative.
`--split random` is an extra check, not the paper's protocol: it splits overlapping sequences at random.

## Results
The mentor's metrics are **AUC and EER**. The paper reports AUC but no EER, so our EER has no paper number to compare with.
One model per user and fold, 21 users, epoch chosen on validation data (`by_val`). Per-model files and `summary.csv` are in
[`results/`](results/).

### 10 actions, all 5 folds (the paper's full protocol; 105 models)
The paper calls 10 actions enough. Mean over 21 users × 5 folds, median in brackets.

| | AUC | EER | F1 |
|---|---|---|---|
| **Ours** | **0.977 (0.992)** | **5.8% (4.6%)** | 0.691 (0.726) |
| Paper (Tables III, IV) | 0.9997 | not reported | 0.964 |

| Test block (fold) | AUC | EER |
|---|---|---|
| 0 (first 20% of each user's data) | 0.932 | 9.9% |
| 1 | 0.994 | 3.3% |
| 2 | 0.989 | 4.8% |
| 3 | 0.983 | 5.7% |
| 4 | 0.987 | 5.2% |

- Choosing the epoch on test data, the paper's rule, gives AUC 0.978 and EER 5.5%: almost no change.
- Users differ a lot: AUC standard deviation 0.082 across models, against 0.0003 in the paper. User5 averages AUC 0.83 (0.19 in
  fold 0, where their mouse data looks different from the rest of their recording), User12 0.94, User3 0.96; most users are above
  0.98.

### Random split (fold 0 only; not the paper's protocol)
Splitting overlapping 10-action sequences at random, so test sequences share actions with training ones, gives AUC 0.9999,
EER 0.3% and F1 0.977, with a spread between users as small as the paper's (AUC standard deviation 0.0002). This matches the
paper's numbers almost exactly. The paper says it avoided overlap and we cannot see its code, so this is strong evidence rather
than proof that its test data overlapped with its training data.

### Other sequence lengths (fold 0 only so far)
| Actions | AUC, ours | AUC, paper | EER, ours |
|---|---|---|---|
| 1 | 0.917 | 0.784 | 13.3% |
| 2 | 0.927 | 0.858 | 11.3% |
| 5 | 0.932 | 0.958 | 10.1% |
| 20 | 0.937 | 1.0000 | 9.4% |

20 actions also has folds 1 and 2 finished (AUC 0.995 and 0.992, EER 3.0% and 4.0%). The remaining folds for 1, 2, 5 and 20
actions are waiting for Colab GPU time.

## Files
- `action_lstm.py`: segmentation, 23 features, model, training. Run `python papers/szilagyi_2024/action_lstm.py --help`
- [`colab.ipynb`](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/papers/szilagyi_2024/colab.ipynb): the full experiment on a Colab GPU (made by `build_notebook.py`)
- `test_action_lstm.py`: tests
