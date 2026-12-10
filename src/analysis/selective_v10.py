"""
v10 selective classification ("confident predictions only"): pure
functions, no I/O. EXPLORATORY (EVALUATION_PROTOCOL.md section 9,
Deviation 12); used by src/analysis/run_v10.py.

    confidence(p)                  |P(SAD) - 0.5|
    cutoff(train_conf, c)          (1 - c) quantile of outer-train inner
                                   out-of-fold confidence (0.0 when c == 1)
    answered(test_conf, t)         test_conf >= t
    answered_metrics(y, p, mask, threshold)
                                   metrics of the answered respondents only
    pooled_mask(p_all, c)          the top-c share of all rows by confidence
    resampled_metrics(...)         the same metrics on participant resamples

Nothing here reads a label to decide who is answered: answered() and
pooled_mask() see model outputs only, cutoff() sees training-respondent
confidences only (Deviation 12, R20 and R21).

Metric definitions (point estimate and bootstrap share one code path, so
they always agree): SAD is the positive class; accuracy over the answered
respondents; recall per class (NaN when the class is absent among them);
balanced accuracy = mean of the defined recalls (as scikit-learn);
macro-F1 over both classes with zero_division 0 (as scikit-learn with
labels=[HAPPY, SAD]); majority_rate = share of the larger class among the
answered respondents. An empty answered set gives NaN metrics, never an
error.
"""

from __future__ import annotations

import math

import numpy as np

METRICS = (
    "n_answered",
    "coverage",
    "n_happy",
    "n_sad",
    "majority_rate",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "recall_sad",
    "recall_happy",
)
RATE_METRICS = METRICS[1:2] + METRICS[4:]


def _check_coverage(c: float) -> float:
    c = float(c)
    if not 0.0 < c <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {c}")
    return c


def confidence(p) -> np.ndarray:
    """|P(SAD) - 0.5|: 0 = a coin flip, 0.5 = certain."""
    return np.abs(np.asarray(p, dtype=float) - 0.5)


def cutoff(train_conf, c: float) -> float:
    """The (1 - c) quantile of the training respondents' confidence; a test
    respondent at or above it is answered. c == 1 answers everyone (0.0)."""
    c = _check_coverage(c)
    if c == 1.0:
        return 0.0
    train_conf = np.asarray(train_conf, dtype=float)
    if train_conf.size == 0 or not np.isfinite(train_conf).all():
        raise ValueError("cutoff needs finite training confidences")
    return float(np.quantile(train_conf, 1.0 - c))


def answered(test_conf, t: float) -> np.ndarray:
    """Boolean mask: confidence >= cut-off."""
    return np.asarray(test_conf, dtype=float) >= float(t)


def pooled_mask(p_all, c: float) -> np.ndarray:
    """The round(c * n) rows with the highest confidence. Ties are broken by
    row order (stable sort), so callers pass rows sorted by participant_id
    and ties go to the lower participant_id. Uses test outputs to set the
    cut-off: descriptive only (D-c, D-d)."""
    c = _check_coverage(c)
    conf = confidence(p_all)
    n_keep = int(round(c * len(conf)))
    mask = np.zeros(len(conf), dtype=bool)
    mask[np.argsort(-conf, kind="stable")[:n_keep]] = True
    return mask


def _div(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _f1(tp, fp, fn):
    den = 2.0 * np.asarray(tp, dtype=float) + fp + fn
    out = np.zeros(den.shape)
    np.divide(2.0 * np.asarray(tp, dtype=float), den, out=out, where=den > 0)
    return out


def _from_counts(tp, tn, fp, fn, n_total) -> dict:
    """Metrics from confusion counts of the answered respondents (arrays
    broadcast, one value per resample)."""
    tp, tn, fp, fn = (np.asarray(v, dtype=float) for v in (tp, tn, fp, fn))
    n_sad, n_happy = tp + fn, tn + fp
    n_ans = n_sad + n_happy
    recall_sad = _div(tp, n_sad)
    recall_happy = _div(tn, n_happy)
    with np.errstate(invalid="ignore"):
        recalls = np.stack([recall_sad, recall_happy])
        n_defined = np.sum(~np.isnan(recalls), axis=0)
        balanced = _div(np.nansum(recalls, axis=0), n_defined)
    macro = (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2.0
    macro = np.where(n_ans > 0, macro, np.nan)
    return {
        "n_answered": n_ans,
        "coverage": _div(n_ans, n_total),
        "n_happy": n_happy,
        "n_sad": n_sad,
        "majority_rate": _div(np.maximum(n_sad, n_happy), n_ans),
        "accuracy": _div(tp + tn, n_ans),
        "balanced_accuracy": balanced,
        "macro_f1": macro,
        "recall_sad": recall_sad,
        "recall_happy": recall_happy,
    }


def _counts(y_sad, pred_sad, mask, weight=None):
    """(tp, tn, fp, fn) of the answered rows; weight (n_resamples, n) counts
    how often each row was drawn."""
    y, p, m = (np.asarray(v, dtype=bool) for v in (y_sad, pred_sad, mask))
    cells = (m & y & p, m & ~y & ~p, m & ~y & p, m & y & ~p)
    if weight is None:
        return tuple(int(c.sum()) for c in cells)
    return tuple(weight @ c.astype(float) for c in cells)


def answered_metrics(y_true, p, mask, threshold: float) -> dict:
    """Metrics of the answered respondents (mask) only. y_true: True / 1 =
    SAD; p: P(SAD); SAD when p >= threshold. coverage = n_answered / all
    rows."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(p, dtype=float) >= float(threshold)
    mask = np.asarray(mask, dtype=bool)
    if not (len(y) == len(pred) == len(mask)):
        raise ValueError("y_true, p and mask must have the same length")
    values = _from_counts(*_counts(y, pred, mask), len(y))
    out = {}
    for key in METRICS:
        v = float(values[key])
        out[key] = int(v) if key.startswith("n_") else v
    return out


def resample_weights(n: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n) draw counts of a participant bootstrap: row r says
    how often each of the n respondents (in a fixed order) is in resample r.
    The same seed gives the same resamples for every row and coverage."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    weights = np.zeros((n_resamples, n))
    np.add.at(weights, (np.arange(n_resamples)[:, None], idx), 1.0)
    return weights


def resampled_metrics(y_true, p, mask, threshold: float, weights) -> dict:
    """answered_metrics on every resample (weights from resample_weights).
    Resampling is over all respondents; the answered set of a resample is
    the drawn respondents whose mask is True."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(p, dtype=float) >= float(threshold)
    n_total = np.asarray(weights).sum(axis=1)
    return _from_counts(*_counts(y, pred, mask, weights), n_total)


def percentile_ci(values, level: float) -> tuple:
    """Percentile interval of the finite values (NaN, NaN when none)."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return float(lo), float(hi)
