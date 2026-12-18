# Durmaz & Keskinöz 2023: speed-coloured mouse pictures and a ResNet-50
*On the Improvements of Mouse Dynamics Based Continuous User Authentication.* IEEE IRI 2023.

Balabit (10 users) → every 100 mouse events drawn as one picture, with speed shown as line colour → one ImageNet
ResNet-50 per user: "this user" or "someone else".
Paper: average FAR 0.449%, FRR 0.340%. It reports neither AUC nor EER.

## The picture (the paper's Table II)
| Event | Drawn as |
|---|---|
| Move | Red line. Faster = darker: `255 × speed / 1000`, speed capped at 1,000 px/s |
| Drag | Yellow line |
| Left pressed / released | Blue circle / green × |
| Right pressed / released | Black dot / black × |
| Scroll up / down | Cyan triangle pointing up / down |
| Stay | Translucent light red square |

Coordinates are scaled by the largest x and y of the recording.

## As in the paper
- 100 events per picture, speed colours, the symbols above.
- Augmentation turns the movement itself by up to ±60° and draws it again; the picture as a whole is not turned.
- ResNet-50 from ImageNet weights, no frozen layers, last layer replaced by 2 outputs.
- Adam (0.9, 0.999, eps 1e-7), learning rate 1e-4, weight decay 2e-4, batch 128, at most 100 epochs, early stopping.

## Our choices and differences
| Point | Paper | Here |
|---|---|---|
| Split | 80/10/10 of the pictures; does not say if random or in time order | 70/20/10 per user in time order, cut before any picture is drawn |
| Augmented pictures | 18,000 per class and user | 4,000 per class and user (free Colab GPU time); training part only |
| Early stopping | On validation accuracy, patience not given | Lowest validation loss, patience 5 (the rule used for all methods in the benchmark) |
| Picture size | Not given | 224×224 |
| "Stay" | Not defined | A pause of 1 second or more |
| Line width, symbol size | Not given | 2 px lines, 10 px symbols |
| Metrics | FAR, FRR | AUC, EER |
| Datasets | Balabit | Balabit and DFL |

Only the common 70/20/10 protocol is run, not the paper's own 80/10/10 split, so our numbers are not a like-for-like
check of the paper's FAR and FRR.

## Files
- `mouse_maps.py`: events to pictures, augmentation, model
- `test_mouse_maps.py`: tests
- [`../../benchmark/methods/durmaz.py`](../../benchmark/methods/durmaz.py): training and scoring under the common protocol
- Run it with [`../../benchmark/colab.ipynb`](../../benchmark/colab.ipynb), `METHODS = "durmaz"`

## Results
Common 70/20/10 protocol, one seed, run on a Kaggle T4. Comparison with the other papers:
[`../../benchmark/`](../../benchmark).

**Balabit, mean over 10 users: AUC 0.937, EER 13.4%** (median AUC 0.946, EER 13.7%; 2,229 test pictures).

| User | AUC | EER |
|---|---|---|
| user7 | 0.946 | 14.3% |
| user9 | 0.987 | 5.6% |
| user12 | 0.965 | 9.7% |
| user15 | 0.967 | 9.4% |
| user16 | 0.935 | 14.6% |
| user20 | 0.952 | 13.1% |
| user21 | 0.911 | 16.0% |
| user23 | 0.946 | 11.7% |
| user29 | 0.893 | 19.2% |
| user35 | 0.867 | 20.4% |

**DFL, mean over 21 users: AUC 0.814, EER 25.5%** (median AUC 0.826, EER 25.4%; 10,438 test pictures). The paper does not
use DFL.

| User | AUC | EER |
|---|---|---|
| User1 | 0.743 | 32.8% |
| User2 | 0.866 | 22.4% |
| User3 | 0.826 | 25.4% |
| User4 | 0.939 | 12.6% |
| User5 | 0.709 | 36.8% |
| User6 | 0.881 | 19.2% |
| User7 | 0.647 | 38.9% |
| User8 | 0.897 | 18.4% |
| User9 | 0.808 | 28.4% |
| User10 | 0.925 | 13.9% |
| User11 | 0.977 | 6.4% |
| User12 | 0.710 | 36.2% |
| User13 | 0.747 | 32.6% |
| User14 | 0.640 | 42.2% |
| User15 | 0.696 | 35.6% |
| User16 | 0.696 | 36.4% |
| User17 | 0.845 | 24.3% |
| User18 | 0.966 | 7.6% |
| User19 | 0.782 | 31.4% |
| User20 | 0.933 | 12.6% |
| User21 | 0.851 | 22.2% |

On Balabit the paper reports FAR 0.449% and FRR 0.340% with its own 80/10/10 split and 18,000 training pictures per class. Our
error is much higher. The split, the number of pictures and the undefined details listed above all differ, so this run
does not show which of them causes the gap.
