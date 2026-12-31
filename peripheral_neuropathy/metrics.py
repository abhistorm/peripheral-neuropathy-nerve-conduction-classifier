"""Classification metrics implemented from scratch (NumPy only)."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class_prf(y_true: np.ndarray, y_pred: np.ndarray,
                  n_classes: int) -> list[dict[str, float]]:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    rows = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        rows.append({"precision": float(precision), "recall": float(recall),
                     "f1": float(f1), "support": int(cm[c, :].sum())})
    return rows


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(np.mean([r["f1"] for r in per_class_prf(y_true, y_pred, n_classes)]))


def log_loss(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-15) -> float:
    probs = np.clip(probs, eps, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))


def binary_roc_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic, ties handled by midranks."""
    y_binary = np.asarray(y_binary)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y_binary == 1))
    n_neg = int(np.sum(y_binary == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # midrank, 1-based
        i = j + 1
    rank_sum_pos = ranks[y_binary == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ovr_roc_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict:
    per_class = [binary_roc_auc((y_true == c).astype(int), probs[:, c])
                 for c in range(n_classes)]
    return {"per_class": [float(a) for a in per_class],
            "macro": float(np.nanmean(per_class))}


def roc_curve_points(y_binary: np.ndarray, scores: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) points sweeping every distinct score as a threshold."""
    y_binary = np.asarray(y_binary)
    scores = np.asarray(scores, dtype=float)
    thresholds = np.concatenate([[np.inf], np.unique(scores)[::-1]])
    n_pos = max(int(np.sum(y_binary == 1)), 1)
    n_neg = max(int(np.sum(y_binary == 0)), 1)
    fpr, tpr = [], []
    for thr in thresholds:
        pred = scores >= thr
        tpr.append(np.sum(pred & (y_binary == 1)) / n_pos)
        fpr.append(np.sum(pred & (y_binary == 0)) / n_neg)
    return np.array(fpr), np.array(tpr)


def evaluate(y_true: np.ndarray, probs: np.ndarray, n_classes: int,
             class_names: list[str]) -> dict:
    """Full metric bundle used for every model / condition in the report."""
    y_pred = np.argmax(probs, axis=1)
    prf = per_class_prf(y_true, y_pred, n_classes)
    auc = ovr_roc_auc(y_true, probs, n_classes)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "log_loss": log_loss(y_true, probs),
        "ovr_roc_auc_macro": auc["macro"],
        "ovr_roc_auc_per_class": {
            class_names[c]: auc["per_class"][c] for c in range(n_classes)},
        "per_class": {class_names[c]: prf[c] for c in range(n_classes)},
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, n_classes).tolist(),
        "n_samples": int(len(y_true)),
    }
