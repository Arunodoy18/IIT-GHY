# Papers reproduced in this repository
| Paper | Dataset | Where |
|---|---|---|
| Tao et al. 2026, sLSTM-MixConv | Balabit | Repository root: `src/`, `reports/`, `docs/results.md` |
| Ciaramella et al. 2022, sessions as images | Balabit | [`ciaramella_2022/`](ciaramella_2022) |
| Szilágyi et al. 2024, action LSTM | DFL | [`szilagyi_2024/`](szilagyi_2024) |

Each folder has its own code, notebook, protocol and results. Those follow each paper's own data, task and protocol, so
their scores should not be compared with each other.

To compare the three methods, see [`../benchmark/`](../benchmark). It runs all three on Balabit and DFL with one protocol:
each user's events in time order, 70% training, 20% validation, 10% test, scored by AUC and EER.
