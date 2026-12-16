"""Classification metrics, computed from the confusion matrix.

Written out by hand (NumPy only) so each number can be explained; tests check them
against scikit-learn.

Balanced accuracy and macro-F1 are the main metrics because the classes are unequal
(Ovate 172, Cordate 99, Lanceolate 81 images): plain accuracy would reward a model
that favours Ovate.
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int = 3) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[t, p] += 1
    return cm


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    """Recall of class i = correct predictions of i / all samples of i (NaN if no samples)."""
    support = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, np.diag(cm) / support, np.nan)


def balanced_accuracy(cm: np.ndarray) -> float:
    """Mean recall over the classes present in y_true. A constant guess scores 1/K."""
    return float(np.nanmean(per_class_recall(cm)))


def macro_f1(cm: np.ndarray) -> float:
    """Unweighted mean of per-class F1 = 2PR / (P + R). A class never predicted and never
    present is skipped; a class with no correct prediction scores 0."""
    tp = np.diag(cm).astype(float)
    pred = cm.sum(axis=0)
    true = cm.sum(axis=1)
    f1 = []
    for k in range(len(cm)):
        if true[k] == 0 and pred[k] == 0:
            continue
        f1.append(2 * tp[k] / (true[k] + pred[k]))  # same as 2PR/(P+R)
    return float(np.mean(f1))


def accuracy(cm: np.ndarray) -> float:
    return float(np.trace(cm) / cm.sum())
