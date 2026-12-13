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
Running.

## Files
- `action_lstm.py`: segmentation, 23 features, model, training. Run `python papers/szilagyi_2024/action_lstm.py --help`
- [`colab.ipynb`](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/papers/szilagyi_2024/colab.ipynb): the full experiment on a Colab GPU (made by `build_notebook.py`)
- `test_action_lstm.py`: tests
