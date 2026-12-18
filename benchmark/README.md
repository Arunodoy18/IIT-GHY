# Four papers, one protocol

Each paper used its own data, task and split, so their published numbers cannot be compared. Here every method gets the
**same data, the same split and the same scoring**.

| | Tao et al. 2026 | Ciaramella et al. 2022 | Szilágyi et al. 2024 | Durmaz & Keskinöz 2023 |
|---|---|---|---|---|
| Idea | sLSTM-MixConv embeddings + Isolation Forest per user | stretch of activity drawn as a picture + CNN | mouse actions (23 features) + LSTM | activity drawn as a picture, speed as colour + CNN |
| Sample | 160 events (stride 32) | picture of 1,000 events (stride 500) | 10 actions in a row | picture of 100 events |
| Model | one shared extractor, one iForest per user | one VGG-16 (ImageNet start) per user | one LSTM per user | one ResNet-50 (ImageNet start) per user |
| Code reused | `src/mouseauth` | `papers/ciaramella_2022` | `papers/szilagyi_2024` | `papers/durmaz_2023` |

## The protocol

1. **Data.** Balabit: the 10 users' training sessions. DFL: all 21 users.
2. **Time order.** For each user, all recordings are put in time order and joined into one stream of events.
   - DFL file names are recording times, so this is the real order.
   - Balabit gives no dates (every session's clock starts at 0), so the sorted session names stand in for time order.
3. **Split.** For each user, the first 70% of events is **training**, the next 20% **validation**, the last 10% **test**.
   The cut is made on the raw events, before any method builds samples. All methods therefore see exactly the same
   stretches of activity. No window, picture or action sequence crosses a cut, so nothing in the test part was seen in
   training.
4. **Training.** Each method learns only from the training part. The validation part is used only to choose when to
   stop (the epoch with the lowest validation loss). Nothing is tuned on the test part.
5. **Scoring.** For each user, the method scores every test sample of every user. Genuine samples are the user's own;
   impostor samples are everyone else's. AUC and EER are computed per user, then averaged over users. Medians are also
   reported.

Cleaning is the same for all methods: invalid coordinates removed, exact repeated events removed (`mouseauth.preprocess.clean`).

## How each method was fitted to the protocol

- **Tao.** As in our reproduction: windows of 160 events, stride 32, `full_noskip` model, AdamW lr 0.002, batch 64,
  patience 5. The extractor learns to tell the users apart on the training part. Each user's Isolation Forest is fitted on
  that user's training embeddings. At most 6,000 / 1,500 / 1,500 windows per user and part, evenly spread in time. This
  cap only matters for the large DFL users.
- **Ciaramella.** The paper classifies whole Balabit test sessions as legal or illegal, a different task. Here the same
  picture (2×2 panels: move, drag, press, release; coordinates plotted as text, as in the authors' script) is drawn for
  every 1,000 events. Each user gets a CNN for "this user or someone else", trained with the paper's augmentation, 2,000
  pictures per class, Adam lr 1e-4, batch 32. Pictures are drawn at 30% of matplotlib's pixels; they are shrunk to
  110×110 for the network anyway. VGG-16 with ImageNet start was the paper's best network in our reproduction. At most
  600 / 150 / 150 pictures per user and part.
- **Szilágyi.** As in our reproduction: sequences of 10 actions, 3×LSTM(128), Adam lr 1e-3, batch 2048, 4 checks per
  epoch, patience 10. The paper picked the epoch on test loss; here it is picked on validation loss only.
- **Durmaz.** One picture per 100 events with the paper's symbols and speed colours, ResNet-50 with the paper's Adam
  settings and batch 128, patience 5. Only training pictures are augmented (movement turned by up to ±60°), to 4,000
  per class and user; the paper uses 18,000. At most 3,000 / 250 / 500 pictures per user and part. Choices the paper
  leaves open are listed in [`papers/durmaz_2023`](../papers/durmaz_2023).

A sample covers a different amount of activity in each method (column "events per sample" in the results). Methods that
look at more events per decision have an easier task.

## Run it

Colab: open [`colab.ipynb`](colab.ipynb), choose a T4 GPU, Run all. Results go to Drive `IIT-GHY-results/benchmark/`.

Kaggle: import [`kaggle.ipynb`](kaggle.ipynb), choose GPU T4 x2 and Internet on, then Save & Run All, one dataset at a time.

Locally:

```bash
python -m benchmark.run --dataset balabit,dfl --method szilagyi,tao,ciaramella,durmaz --device cuda
python -m benchmark.run --dataset balabit --users 3 --quick --device cpu     # checks that everything runs (seconds)
```

Outputs, in `results/benchmark/`:
- `<dataset>_<method>.json`: per-user AUC and EER, plus every test score.
- `summary.csv`: the table below.
- `per_user.csv`: one row per user, method and dataset.

Code: [`protocol.py`](protocol.py) holds the split and the scoring. [`methods/`](methods) has one file per paper.
[`run.py`](run.py) is the runner, and [`test_benchmark.py`](test_benchmark.py) holds the tests.

## Results

AUC and EER, mean over users (one seed). Same split, same test data and same scoring for every row of a dataset.

**Balabit** (10 users)

| Method | AUC | EER | AUC median | EER median | Test samples | Events per sample |
|---|---|---|---|---|---|---|
| Tao 2026 (sLSTM-MixConv + iForest) | **0.964** | **8.8%** | 0.972 | 9.0% | 6,933 | 160 |
| Durmaz 2023 (speed-coloured image + ResNet-50) | 0.937 | 13.4% | 0.946 | 13.7% | 2,229 | 100 |
| Ciaramella 2022 (session image + VGG-16) | 0.916 | 15.9% | 0.906 | 16.6% | 432 | 1,000 |
| Szilágyi 2024 (action LSTM) | 0.900 | 16.4% | 0.920 | 16.5% | 7,075 | 297 |

**DFL** (21 users)

| Method | AUC | EER | AUC median | EER median | Test samples | Events per sample |
|---|---|---|---|---|---|---|
| Szilágyi 2024 (action LSTM) | **0.980** | **6.5%** | 0.982 | 6.5% | 106,833 | 1,376 |
| Tao 2026 (sLSTM-MixConv + iForest) | 0.972 | 7.5% | 0.981 | **6.1%** | 31,424 | 160 |
| Durmaz 2023 (speed-coloured image + ResNet-50) | 0.814 | 25.5% | 0.826 | 25.4% | 10,438 | 100 |
| Ciaramella 2022 (session image + VGG-16) | 0.789 | 27.5% | 0.766 | 29.3% | 3,020 | 1,000 |

Per-user AUC and EER for every method: [`results/per_user.csv`](results/per_user.csv); the two tables above: [`results/summary.csv`](results/summary.csv).

What this shows:

- **On Balabit, Tao's method is clearly best** (EER 8.8%). Durmaz is second (13.4%) although it decides from the fewest
  events (100). Ciaramella's pictures cover 1,000 events each and still score lower than both.
- **On DFL, Szilágyi's and Tao's methods are close.** Szilágyi is slightly ahead on the means; Tao has the lower median
  EER (6.1% against 6.5%), so for the typical user they are level. Tao decides from 160 events, Szilágyi from about
  1,376 (10 DFL actions). DFL has far more data per user (on
  average 7.2 million events per user against Balabit's 0.23 million), and the per-user action LSTM gains the most
  from it.
- **Both picture methods are weak on DFL** (Durmaz EER 25.5%, Ciaramella 27.5%), although Durmaz is second on Balabit.
  Durmaz's pictures show speed and Ciaramella's do not, so missing speed alone does not explain it. One untested
  possibility is the cap on pictures per user: for the largest DFL users, both see only a small part of the training data.
- Under this protocol no method reaches its paper's own numbers (Tao: EER 2.87% on Balabit; Szilágyi: AUC 0.9997 on
  DFL). In our earlier reproductions, scores that high only appeared when training and test windows were drawn at
  random from the same recordings. Here the test part is the last 10% of each user's activity, never seen in training.

## Each paper's own protocol next to the common one

The first two columns use each paper's own data, split and task, as reproduced in its folder; the last uses the common
70/20/10 protocol on the same dataset. AUC / EER; "–" = not reported.

| Method (dataset) | Paper reports | Ours, paper's protocol | Ours, 70/20/10 in time order |
|---|---|---|---|
| Tao 2026 (Balabit) | 0.9945 / 2.87% | 0.9894 / 4.56% (3 seeds) | 0.964 / 8.8% |
| Ciaramella 2022, VGG-16 (Balabit) | 0.956 / – | 0.955 / 12.0% | 0.916 / 15.9% |
| Szilágyi 2024, 10 actions (DFL) | 0.9997 / – | 0.977 / 5.8% (5 folds); 0.9999 / 0.3% with random split | 0.980 / 6.5% |

- With its own protocol, every method gets close to its paper: Ciaramella matches (0.955 against 0.956), Tao is 0.5
  points of AUC below, and Szilágyi matches only when overlapping sequences are split at random.
- Ciaramella's paper task is different (legal or illegal Balabit test session), so its two left columns are not the
  same task as the right one.
- Details: [`docs/results.md`](../docs/results.md) (Tao), [`papers/ciaramella_2022`](../papers/ciaramella_2022),
  [`papers/szilagyi_2024`](../papers/szilagyi_2024).
