# Ciaramella et al. 2022: mouse sessions as images
*Continuous and Silent User Authentication Through Mouse Dynamics and Explainable Deep Learning.* doi:10.1109/ICMLA55696.2022.00274

Balabit's 816 labelled test sessions → one image each → augmented to 16,000 → LeNet, AlexNet, Standard-CNN, VGG-16 → Grad-CAM.
Paper's best: VGG-16, accuracy 0.9047, AUC 0.9563.

| Not stated, or inconsistent | Our choice |
|---|---|
| Input size: Table I is 250×250×1, Table III is 110×3 | 110×110×3 (Table III). Our Standard-CNN at 250×250×1 has exactly Table I's 55,340,802 parameters |
| Which 16,000 of the 44,064 images the authors' script creates | 8,000 per class, spread evenly over sessions |
| Optimizer, loss, initialisation | Adam, cross-entropy, Keras default initialisation. VGG-16 is run twice: from random weights (`vgg16`) and from ImageNet weights (`vgg16_imagenet`) |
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

## Protocol
| | Paper's protocol (`paper`) | Stricter check we added (`session`) |
|---|---|---|
| Order | Augment 816 images to 16,000, then split | Split the 816 sessions, then augment |
| Split | 64% train, 16% validation, 20% test, at random | Same shares, by session |
| Overlap | Every test image's session is also in training | None |

Settings from Table III: learning rate 0.0001; batch 64 / 64 / 32 / 32 and 30 / 30 / 25 / 30 epochs for LeNet / AlexNet / Standard-CNN / VGG-16.

## Results (one run each, accuracy / AUC)
| Model | Paper reports | Ours, paper's protocol | Ours, new sessions |
|---|---|---|---|
| LeNet | 0.643 / 0.675 | 0.751 / 0.832 | 0.589 / 0.622 |
| AlexNet | 0.785 / 0.857 | 0.777 / 0.869 | 0.547 / 0.546 |
| Standard-CNN | 0.840 / 0.925 | 0.781 / 0.879 | 0.603 / 0.650 |
| VGG-16, random start | 0.905 / 0.956 | did not train (0.500) | did not train (0.500) |
| **VGG-16, ImageNet start** | **0.905 / 0.956** | **0.876 / 0.955** | **0.623 / 0.666** |

VGG-16 is the best model under both protocols, as in the paper. The paper does not say how it was initialised; ours learned only from
ImageNet weights. In the paper's protocol every test image comes from a session also used in training, and 39.5% are identical to a
training image. The new-sessions test has about 163 sessions, so its numbers can move by several points.

## Files
- `session_images.py`: images, augmentation, models, training, Grad-CAM. Run `python papers/ciaramella_2022/session_images.py --help`
- [`colab.ipynb`](https://colab.research.google.com/github/Arunodoy18/IIT-GHY/blob/main/papers/ciaramella_2022/colab.ipynb): the full experiment on a Colab GPU (made by `build_notebook.py`)
- `test_session_images.py`: tests
