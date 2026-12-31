"""Transparent rule-based baseline with thresholds fixed a priori.

The rules mirror how nerve conduction results are taught: marked slowing
points to demyelination, amplitude loss with preserved velocity points to
axonal loss, and both together point to a mixed picture.  Thresholds were
chosen from those qualitative principles before any model was trained and are
never fitted to the data, which is what makes this an honest baseline.
"""

from __future__ import annotations

import numpy as np

# A priori thresholds on ratios to per-nerve reference values.
SLOW_CV_RATIO = 0.78        # mean velocity below 78% of reference = marked slowing
BORDERLINE_CV_RATIO = 0.88  # mild slowing
LOW_AMP_RATIO = 0.50        # geometric-mean amplitude below half of reference
BORDERLINE_AMP_RATIO = 0.70
HIGH_DISPERSION = 1.30      # proximal/distal duration ratio


def predict_one(cv_ratio: float, amp_ratio: float, dispersion: float) -> int:
    """Class index: 0 normal, 1 demyelinating, 2 axonal, 3 mixed."""
    slow = cv_ratio < SLOW_CV_RATIO
    mild_slow = cv_ratio < BORDERLINE_CV_RATIO
    low_amp = amp_ratio < LOW_AMP_RATIO
    borderline_amp = amp_ratio < BORDERLINE_AMP_RATIO
    dispersed = dispersion > HIGH_DISPERSION

    if slow and low_amp:
        return 3
    if slow:
        return 1
    if low_amp:
        return 2
    if mild_slow and borderline_amp:
        return 3
    if mild_slow and dispersed:
        return 1
    if borderline_amp and not mild_slow:
        return 2
    if mild_slow:
        return 1
    return 0


def predict(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(feature_names)}
    cv = X[:, idx["agg_mean_cv_ratio"]]
    amp = X[:, idx["agg_geomean_amp_ratio"]]
    disp = X[:, idx["agg_mean_dispersion_index"]]
    return np.array([predict_one(c, a, d) for c, a, d in zip(cv, amp, disp)])


def predict_proba(X: np.ndarray, feature_names: list[str],
                  n_classes: int = 4, confidence: float = 0.7) -> np.ndarray:
    """One-hot-ish probabilities so log-loss/AUC are defined for the rules.

    The fixed confidence is deliberately crude: it is part of the baseline's
    honesty, not a calibrated probability.
    """
    preds = predict(X, feature_names)
    probs = np.full((len(X), n_classes),
                    (1.0 - confidence) / (n_classes - 1))
    probs[np.arange(len(X)), preds] = confidence
    return probs
