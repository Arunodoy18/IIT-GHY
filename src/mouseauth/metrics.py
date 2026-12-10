"""AUC and EER (paper Eqs. 11-14). Convention: label 1 = genuine, higher score = more genuine."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y_genuine: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y_genuine, score))


def eer(y_genuine: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Return (EER, threshold) at the point where FAR == FRR."""
    fpr, tpr, thr = roc_curve(y_genuine, score)
    frr = 1 - tpr                       # genuine rejected
    i = int(np.nanargmin(np.abs(fpr - frr)))
    return float((fpr[i] + frr[i]) / 2), float(thr[i])
