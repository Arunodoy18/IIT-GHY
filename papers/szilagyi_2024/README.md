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
| Folds | The paper averages 5. The notebook starts with 1 to save GPU time (`FOLDS`) |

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
One model per user, 21 users, first of the paper's 5 test blocks (fold 0), one run. Epoch chosen on validation data (`by_val`).
Mean over users, with the median in brackets. Per-user files and `summary.csv` are in [`results/`](results/).

| Actions | AUC, ours | AUC, paper | F1, ours | F1, paper | EER, ours |
|---|---|---|---|---|---|
| 1 | 0.917 (0.954) | 0.784 | 0.350 (0.363) | 0.045 | 13.3% |
| 2 | 0.927 (0.976) | 0.858 | 0.462 (0.434) | 0.149 | 11.3% |
| 5 | 0.932 (0.982) | 0.958 | 0.565 (0.621) | 0.532 | 10.1% |
| 10 | 0.932 (0.989) | 0.9997 | 0.628 (0.683) | 0.964 | 9.9% |
| 20 | 0.937 (0.991) | 1.0000 | 0.672 (0.692) | 0.995 | 9.4% |
| **10, random split** | **0.9999 (1.000)** | 0.9997 | **0.977 (0.980)** | 0.964 | 0.3% |

Choosing the epoch on test data (the paper's rule, `by_test`) changes AUC by at most 0.01 and does not close the F1 gap.

**What this shows**
- With the split the paper describes, we beat it at 1 and 2 actions and fall well short at 10 and 20. Our scores rise only a
  little with more actions; the paper's jump to an almost perfect score does not appear.
- Splitting overlapping sequences at random, so test sequences share actions with training ones, reproduces the paper's
  10-action numbers almost exactly: AUC 0.9999 against 0.9997, F1 0.977 against 0.964, and a spread between users as small as the
  paper's (AUC standard deviation 0.0002 against 0.0003; ours under the proper split is 0.18). The paper says it avoided overlap,
  and without its code we cannot check, so this is strong evidence rather than proof.
- A few users pull our mean down. User5 scores AUC 0.19 at 10 actions: in the test block (the first 20% of their data) a typical
  action has about 55 mouse points, against 11 or 12 in the rest, as if the device changed. Users 3, 12 and 18 score 0.83 to 0.88.
  Under the random split every one of them scores 0.999 or more.
- Still to run for a full match of the protocol: the other 4 test blocks (`FOLDS = 5`).

## Files
- `action_lstm.py`: segmentation, 23 features, model, training. Run `python papers/szilagyi_2024/action_lstm.py --help`
- [`colab.ipynb`](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/papers/szilagyi_2024/colab.ipynb): the full experiment on a Colab GPU (made by `build_notebook.py`)
- `test_action_lstm.py`: tests
