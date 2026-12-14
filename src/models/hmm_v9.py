"""
Label-free pieces of the v9 two-level CNN-HMM -- EXPLORATORY, post hoc
(EVALUATION_PROTOCOL.md section 9, Deviation 11). Nothing here reads a label.

  cell_stats / residualize  per-cell z-scoring of frames (F1): a frame says
                            how a respondent differs from the training
                            respondents on the same task cell.
  SharedHMM                 ONE GaussianHMM on all training sequences (F3),
                            reusing HMMClassifier's scaler + PCA, restart
                            rule and left-right model; features() reads each
                            sequence out as a fixed-length vector:
                              occupancy_s<k>      mean posterior of state k
                              stay_s<k>           expected k->k moves / (T-1)
                              move_s<k>_s<k+1>    expected k->k+1 moves / (T-1)
                              mean_s<k>_pc<j>     posterior-weighted mean PCA
                                                  frame of state k
                            (4 + 4 + 3 + 4 x 16 = 75 values with 4 states and
                            16 components).
  forward_backward          log-space posteriors gamma and xi.
  respondent_means          crop vectors -> one row per respondent.
  content_share             descriptive D1: between-cell variance share.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from src.models.hmm import HMMClassifier
from src.utils.config import config


def hmm_config(cfg=config):
    """HMMConfig with v9's fixed setting (no grid)."""
    h = cfg.hmm_v9
    return replace(
        cfg.hmm,
        n_states=h.n_states,
        covariance_type=h.covariance_type,
        n_iter=h.n_iter,
        tol=h.tol,
        min_covar=h.min_covar,
        n_restarts=h.n_restarts,
        topology=h.topology,
        pca_components=h.pca_components,
        standardize=True,
    )


# ---------------------------------------------------------------- residual frames


def _frame_cells(seq: np.ndarray, cells) -> np.ndarray:
    """Per-frame cell names: cells is one name (all frames) or one per frame."""
    if isinstance(cells, str):
        return np.full(len(seq), cells, dtype=object)
    cells = np.asarray(cells, dtype=object)
    if len(cells) != len(seq):
        raise ValueError(f"{len(cells)} cell names for a {len(seq)}-frame sequence")
    return cells


def cell_stats(seqs: list, cells: list, sd_floor: float | None = None) -> dict:
    """{cell: (mean (F,), sd (F,))} over every frame of that cell in seqs."""
    floor = config.hmm_v9.sd_floor if sd_floor is None else sd_floor
    if len(seqs) != len(cells):
        raise ValueError("one cells entry per sequence")
    pooled: dict = {}
    for seq, names in zip(seqs, cells):
        seq = np.asarray(seq, dtype=float)
        for name in pd.unique(_frame_cells(seq, names)):
            pooled.setdefault(name, []).append(seq[_frame_cells(seq, names) == name])
    out = {}
    for name, parts in pooled.items():
        frames = np.concatenate(parts)
        out[name] = (frames.mean(axis=0), np.maximum(frames.std(axis=0), floor))
    return out


def residualize(seqs: list, cells: list, stats: dict) -> list:
    """Copies of seqs with every frame z-scored by its cell's stats."""
    out = []
    for seq, names in zip(seqs, cells):
        seq = np.asarray(seq, dtype=float)
        per_frame = _frame_cells(seq, names)
        missing = set(per_frame) - set(stats)
        if missing:
            raise ValueError(f"no training statistics for cells {sorted(missing)}")
        mean = np.stack([stats[c][0] for c in per_frame])
        sd = np.stack([stats[c][1] for c in per_frame])
        out.append((seq - mean) / sd)
    return out


def content_share(seqs: list, cells: list) -> float:
    """Between-cell share of the total variance of standardized frames."""
    frames = np.concatenate([np.asarray(s, dtype=float) for s in seqs])
    names = np.concatenate(
        [_frame_cells(np.asarray(s), c) for s, c in zip(seqs, cells)]
    )
    z = StandardScaler().fit_transform(frames)
    total = float((z**2).sum())
    between = 0.0
    for name in pd.unique(names):
        part = z[names == name]
        between += len(part) * float((part.mean(axis=0) ** 2).sum())
    return between / total if total > 0 else float("nan")


# ---------------------------------------------------------------- forward-backward


def _log(a: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(a)


def forward_backward(log_start, log_trans, log_b) -> tuple:
    """(gamma (T, K), xi (T-1, K, K), log-likelihood) in log space.

    log_b holds the per-frame emission log-likelihoods (T, K).
    """
    log_b = np.asarray(log_b, dtype=float)
    T, K = log_b.shape
    alpha = np.empty((T, K))
    beta = np.zeros((T, K))
    alpha[0] = log_start + log_b[0]
    for t in range(1, T):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + log_trans, axis=0) + log_b[t]
    for t in range(T - 2, -1, -1):
        beta[t] = logsumexp(log_trans + (log_b[t + 1] + beta[t + 1])[None, :], axis=1)
    loglik = float(logsumexp(alpha[-1]))
    gamma = np.exp(alpha + beta - loglik)
    if T > 1:
        xi = np.exp(
            alpha[:-1, :, None]
            + log_trans[None, :, :]
            + (log_b[1:] + beta[1:])[:, None, :]
            - loglik
        )
    else:
        xi = np.zeros((0, K, K))
    return gamma, xi, loglik


# ---------------------------------------------------------------- shared HMM


def feature_names(n_states: int, n_components: int) -> list:
    k = range(n_states)
    return (
        [f"occupancy_s{i}" for i in k]
        + [f"stay_s{i}" for i in k]
        + [f"move_s{i}_s{i + 1}" for i in range(n_states - 1)]
        + [f"mean_s{i}_pc{j}" for i in k for j in range(n_components)]
    )


class SharedHMM(HMMClassifier):
    """One label-free GaussianHMM over all training sequences.

    fit() takes NO labels. The scaler, PCA, model construction (left-right
    banded start/transition) and best-of-n_restarts rule are HMMClassifier's.
    """

    def __init__(self, cfg=None, seed: int | None = None, n_jobs: int = 1):
        super().__init__(cfg or hmm_config(), seed, n_jobs=n_jobs)
        self.model = None

    def fit(self, sequences: list) -> "SharedHMM":  # noqa: D401 - no labels
        if not sequences:
            raise ValueError("SharedHMM needs at least one training sequence")
        self._fit_frames(sequences)
        reduced = self._transform(sequences)
        self.model = self._fit_class("ALL", reduced)
        if self.model.n_components != self.cfg.n_states:
            raise ValueError(
                f"sequences too short for {self.cfg.n_states} states "
                f"(fit used {self.model.n_components})"
            )
        return self

    @property
    def n_components(self) -> int:
        return int(self.pca.n_components_)

    @property
    def columns(self) -> list:
        return feature_names(self.cfg.n_states, self.n_components)

    def features(self, sequences: list) -> np.ndarray:
        """(n, len(columns)) readout of each sequence."""
        if self.model is None:
            raise RuntimeError("SharedHMM is not fitted")
        K = self.cfg.n_states
        log_start = _log(self.model.startprob_)
        log_trans = _log(self.model.transmat_)
        rows = []
        for z in self._transform(sequences):
            log_b = self.model._compute_log_likelihood(z)
            gamma, xi, _ = forward_backward(log_start, log_trans, log_b)
            steps = max(len(z) - 1, 1)
            stay = [xi[:, k, k].sum() / steps for k in range(K)]
            move = [xi[:, k, k + 1].sum() / steps for k in range(K - 1)]
            weight = gamma.sum(axis=0)
            means = (gamma.T @ z) / np.maximum(weight, 1e-12)[:, None]
            rows.append(np.concatenate([gamma.mean(axis=0), stay, move, means.ravel()]))
        return np.vstack(rows)

    def predict(self, sequences):  # pragma: no cover - not a classifier
        raise NotImplementedError("SharedHMM has no labels; use features()")

    def predict_proba(self, sequences):  # pragma: no cover
        raise NotImplementedError("SharedHMM has no labels; use features()")

    def decision_scores(self, sequences):  # pragma: no cover
        raise NotImplementedError("SharedHMM has no labels; use features()")


def respondent_means(features: np.ndarray, pids, columns) -> pd.DataFrame:
    """Mean crop vector per respondent (index participant_id, sorted)."""
    frame = pd.DataFrame(np.asarray(features), columns=list(columns))
    frame.index = pd.Index([str(p) for p in pids], name="participant_id")
    return frame.groupby(level=0).mean()
