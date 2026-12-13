# Two further papers

Training runs on Google Colab: `notebooks/colab_two_papers.ipynb`. **Results: not run yet.**

## A. Ciaramella et al., ICMLA 2022 (`mouseauth/session_images.py`)
*Continuous and Silent User Authentication Through Mouse Dynamics and Explainable Deep Learning.* doi:10.1109/ICMLA55696.2022.00274

Balabit's 816 labelled test sessions → one image each → augmented to 16,000 → LeNet, AlexNet, Standard-CNN, VGG-16 → Grad-CAM.
Paper's best: VGG-16, accuracy 0.9047, AUC 0.9563.

| Not stated, or inconsistent | Our choice |
|---|---|
| Input size: Table I is 250×250×1, Table III is 110×3 | 110×110×3 (Table III). Our Standard-CNN at 250×250×1 has exactly Table I's 55,340,802 parameters |
| Which 16,000 of the 44,064 images the authors' script creates | 8,000 per class, spread evenly over sessions |
| Optimizer, loss, initialisation | Adam, cross-entropy, Keras default initialisation, no pretrained weights |
| Dropout rate | 0.5 |
| Final model | Weights after the last epoch |

**Points to raise**
1. **The images do not show screen positions.** The authors' script passes coordinates to matplotlib as text, so values are placed
   in order of first appearance. That produces the diagonal click patterns in their Fig. 2. We reproduce this.
2. **Augmentation comes before the split**, so copies of one session are in both training and test. We also run a strict split
   by session.
3. **Some augmented images are unchanged copies.** Half the flips do nothing, and in our reading of Keras the brightness change
   is undone when the image is saved.
4. **The task is not per-user authentication.** "Legal" means the session belongs to the account it was recorded under, but the
   network is never told which account that is, nor shown that user's genuine sessions.

## B. Szilágyi et al., LINDI 2024 (`mouseauth/action_lstm.py`)
*Elevating Security: Mouse Dynamics in Behavior Biometrics for User Identity Authentication.* doi:10.1109/LINDI63813.2024.10820440

DFL dataset (21 users) → moves, clicks, drags → 23 features → 3×LSTM(128), average pooling, 2×Dense(64) → one binary model per user.
Paper: 10 actions give AUC 0.9997 and F1 0.964; 20 actions give AUC 1.0000 and F1 0.995.

| Not stated | Our choice |
|---|---|
| Minimum action length ("very short moves" dropped) | 4 events |
| Feature scaling | Signed log, then standardised on training data |
| Step between sequences | 1 action, never crossing a split boundary |
| Batch size, learning rate | 2048, 0.001 |
| Epochs | Up to 100 as in the paper, stopping after 10 without improvement |
| Angle formula `arctan(dy/dx)` is undefined for vertical moves | `arctan2` |
| Folds | The paper averages 5. The notebook starts with 1 to save GPU time (`LSTM_FOLDS`) |

**Point to raise:** the paper keeps the epoch with the lowest loss on the **test** data. We report that rule (`by_test`) and the
honest one, choosing on validation data (`by_val`), from the same training run. Validation takes 10% of the training data.
