"""Shared metrics and threshold rule (same definitions as M2 and M3)."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

RECALL_TARGET = 0.85
PRECISION_TARGET = 0.50


def scores_at_threshold(y_true, proba, threshold):
    """Metrics for one decision threshold. AP and ROC-AUC do not depend on the threshold."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "average_precision": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
    }


def choose_threshold(y_true, proba,
                     recall_target=RECALL_TARGET, precision_target=PRECISION_TARGET):
    """Highest-F2 threshold among those meeting both targets; otherwise highest F2 overall.

    Returns (threshold, targets_met). Must be called on out-of-fold scores,
    never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # last PR point has no threshold
    denominator = 4 * precision + recall
    f2 = np.divide(5 * precision * recall, denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    eligible = (recall >= recall_target) & (precision >= precision_target)
    if eligible.any():
        best = np.flatnonzero(eligible)[np.argmax(f2[eligible])]
        return float(thresholds[best]), True
    return float(thresholds[np.argmax(f2)]), False
