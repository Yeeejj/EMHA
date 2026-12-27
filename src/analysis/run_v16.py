"""
v16 -- fixed equal-weight ensemble of every pre-registered linear model on
fixed features. EXPLORATORY, post hoc, pre-registered (EVALUATION_PROTOCOL.md
section 9, Deviation 19; DOCS/plans/v16_plan.txt). Never part of the primary
claim; the primary model stays CNN-HMM v1 (run_hybrid.py). v1-v15 outputs are
only read.

Components (V16Config.components, chosen by the rule in the plan's section 2,
not by their scores):
  lr_handcrafted/all              results/baselines/primary/predictions.csv
  lr_embeddings/concat            results/baselines/primary/predictions.csv
  ridge_v5/all_v5                 results/signal_v5/primary/predictions.csv
  lr_v7/v7_all                    results/drawing_v7/primary/predictions.csv
  ridge_v12/convnext_tiny_concat  results/score_v12/primary/predictions.csv
Rows:
  ens_v16/all_linear  HEADLINE (the only test): prob_sad = sum of
                      V16Config.weights x each component's out-of-fold
                      P(SAD) on the primary set, read unchanged; SAD when
                      prob_sad >= AggregateConfig.threshold
  the five components  descriptive, on the same respondents
  ens_v15/v5_v7_v12    REFERENCE (descriptive paired comparison), read
                       from results/ensemble_v15/primary/predictions.csv
Nothing is fit for the ensemble. ridge_v5 (and the baselines, when run with
--predict-middle) predict middle-band respondents too; only primary-set rows
are used. Preflight checks that every component covers the primary set with
the same folds and labels, and refits fold 0 of each to confirm the stored
predictions reproduce. A permutation draw refits each component exactly as
its own permutation draw (baselines: outer-train labels shuffled as in
src/analysis/permutation.py; v5 and v12: training (score, label) pairs
shuffled; v7: training labels shuffled; all with permutation_seed(seed, draw,
fold)) and averages the null P(SAD) with the same weights; test labels stay
true.

    python -m src.analysis.run_v16 --step snapshot
    python -m src.analysis.run_v16 --step preflight
    python -m src.analysis.run_v16 --step fit
    python -m src.analysis.run_v16 --step evaluate
    python -m src.analysis.run_v16 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v16 --step report
    python -m src.analysis.run_v16 --step compare

Outputs (v16 paths only): results/ensemble_v16/primary/ (run_config.json,
predictions.csv, metrics.csv, per_fold.csv, confusion.csv, paired.csv,
permutation/, permutation.csv); results/final/EXPLORATORY_v16.txt,
fig_v16_rows.png; <output_root>/logs/v16_<step>_<UTC>.log;
<output_root>/v16_checksums_before.txt.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts import hash_tree
from src.analysis import permutation as perm_h1
from src.analysis import run_v7 as v7
from src.analysis import run_v12 as v12
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import labels_csv_path
from src.training import evaluator
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training import run_cnn
from src.training.run_baselines import PRED_COLUMNS, _prob_sad, _rows, fit_lr
from src.training.splits import assert_no_leakage, fold_ids
from src.utils.config import config
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic

STEPS = (
    "snapshot",
    "preflight",
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
SAD, HAPPY = "SAD", "HAPPY"
EXECUTION_KEYS = ("permutation_chunk",)
REPORT_HEADER = (
    "EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 19). Not part of the "
    "primary claim; the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). "
    "One pre-declared headline (ens_v16/all_linear); every other row is descriptive."
)
LIMITATIONS = (
    "v16 is post hoc (Deviation 19), decided after the v1-v15 results were "
    "known; it is the sixteenth look at the same respondents, built after the "
    "project's own status note said no further versions without new data. "
    "Its components were chosen by a stated rule, but by someone who knew "
    "every component's score, and three of them are v15; its p is therefore "
    "optimistic about new data. Its design (components, weights, threshold) "
    "was fixed and pushed before any v16 code or number existed, and nothing "
    "in it is fit. A gain over v15 or the components is descriptive. The "
    "label is a concurrent self-report, not a diagnosis."
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    e = cfg.ensemble_v16
    return cfg.paths.results_dir / e.output_subdir / e.analysis


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.ensemble_v16.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.ensemble_v16.log_subdir
        / f"v16_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    e = cfg.ensemble_v16
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / e.report_name),
        rel(final_dir(cfg) / e.figure_rows),
    ]


def reference_path(cfg=config) -> Path:
    return cfg.paths.results_dir / cfg.ensemble_v16.reference[2]


def reference_key(cfg=config) -> tuple:
    return tuple(cfg.ensemble_v16.reference[:2])


def reference_rows(ids: list, cfg=config) -> pd.DataFrame:
    """The v15 row on the same respondents (empty on a synthetic root that
    lacks it)."""
    path = reference_path(cfg)
    if not path.is_file():
        if is_synthetic_root(cfg.paths.data_root):
            return pd.DataFrame(columns=list(PRED_COLUMNS))
        raise FileNotFoundError(f"reference {path} not found; run v15 first")
    frame = pd.read_csv(path, dtype={"participant_id": str})
    m, f = reference_key(cfg)
    part = frame[(frame["model"] == m) & (frame["feature_set"] == f)]
    part = part[part["analysis"] == cfg.ensemble_v16.analysis]
    if sorted(part["participant_id"]) != sorted(ids):
        raise ValueError(f"reference {m}/{f} covers other respondents")
    return part[list(PRED_COLUMNS)]


def headline_key(cfg=config) -> tuple:
    return (cfg.ensemble_v16.model, cfg.ensemble_v16.feature_set)


def v16_rows(cfg=config) -> list:
    return [headline_key(cfg)] + [tuple(c) for c in cfg.ensemble_v16.components]


# ---------------------------------------------------------------- components


BASELINE_KEYS = (("lr_handcrafted", "all"), ("lr_embeddings", "concat"))


def _baseline_keys(cfg=config) -> set:
    """The protocol's pre-declared LR rows (PermutationConfig.lr_models)."""
    keys = {tuple(k) for k in cfg.permutation.lr_models}
    if keys != set(BASELINE_KEYS):
        raise ValueError(f"PermutationConfig.lr_models {sorted(keys)} changed")
    return keys


def baselines_path(cfg=config) -> Path:
    name = cfg.ensemble_v16.analysis
    return (
        cfg.paths.results_dir / cfg.baselines.output_subdir / name / "predictions.csv"
    )


def _v5_key(cfg=config) -> tuple:
    return tuple(cfg.signal_v5.headline)


def _v7_key(cfg=config) -> tuple:
    return tuple(cfg.drawing_v7.headline)


def _v12_key(cfg=config) -> tuple:
    return tuple(cfg.score_v12.headline)


def component_path(key: tuple, cfg=config) -> Path:
    if key in _baseline_keys(cfg):
        return baselines_path(cfg)
    if key == _v5_key(cfg):
        return v5.output_dir(cfg) / "predictions.csv"
    if key == _v7_key(cfg):
        return v7.output_dir(cfg) / "predictions.csv"
    if key == _v12_key(cfg):
        return v12.output_dir(cfg) / "predictions.csv"
    raise ValueError(f"no runner for component {key}")


class _Baseline:
    """lr_handcrafted/all or lr_embeddings/concat refit, as run_baselines.run
    and the primary permutation test (permutation._lr_probs) do it: trained
    on the fold's primary-set outer-train respondents, labels shuffled with
    run_cnn.shuffled_labels in a draw."""

    def __init__(self, key: tuple, ctx, cfg=config):
        self.cfg = cfg
        self.ctx = ctx
        self.X, self.use_pca = perm_h1._lr_features(*key, ctx.primary, cfg)
        # the file's row order, as permutation._context reads it, so a draw
        # shuffles exactly as the primary permutation test does
        self.raw_labels = pd.read_csv(
            labels_csv_path(cfg), dtype={"participant_id": str}
        )
        self.plan = {}
        for fold in range(cfg.cv.n_splits):
            train, test = fold_ids(ctx.folds, fold, ctx.primary)
            assert_no_leakage(train, test)
            self.plan[fold] = (list(train), list(test))

    def _y(self, ids: list) -> np.ndarray:
        labels = self.ctx.labels[self.cfg.labeling.label_column]
        return labels.loc[ids].map(self.cfg.data.label_to_index).to_numpy()

    def prob(self, fold: int, perm: int | None = None) -> tuple:
        train, test = self.plan[fold]
        if perm is None:
            y = self._y(train)
        else:
            shuffled = run_cnn.shuffled_labels(
                self.raw_labels,
                train,
                permutation_seed(self.cfg.training.seed, perm, fold),
            )
            y = perm_h1._label_index(shuffled, train, self.cfg)
        pipe = fit_lr(
            self.X.loc[train],
            y,
            self.cfg,
            pca=self.use_pca,
            seed=self.cfg.training.seed + fold,
        )
        return test, _prob_sad(pipe, self.X.loc[test])


class _V5:
    """ridge_v5/all_v5 refit, as run_signal_v5.step_fit / draw do it; only
    the primary-set test respondents are returned."""

    def __init__(self, ctx, cfg=config):
        self.cfg = cfg
        self.ctx = ctx
        self.folds = v5.headline_folds(ctx, cfg)
        primary = set(ctx.primary)
        self.keep = [
            np.array([p in primary for p in rf.test_ids], dtype=bool)
            for rf in self.folds
        ]

    def prob(self, fold: int, perm: int | None = None) -> tuple:
        rf = self.folds[fold]
        if perm is None:
            score = self.ctx.column(v5.SCORE_COLUMN, rf.train_ids).astype(float)
            sad = self.ctx.is_sad(rf.train_ids, self.cfg)
        else:
            score, sad = v5.shuffled_targets(rf, self.ctx, perm, fold, self.cfg)
        prob = v5.fit_ridge(rf, score, sad, self.cfg)["prob"]
        keep = self.keep[fold]
        return [p for p, k in zip(rf.test_ids, keep) if k], np.asarray(prob)[keep]


class _V7:
    """lr_v7/v7_all refit, as run_v7.step_fit / null_draw do it."""

    def __init__(self, ctx, cfg=config):
        self.cfg = cfg
        self.X = v7.feature_table(cfg.drawing_v7.headline[1], ctx, cfg)
        self.plan = {f: (tr, te, ytr) for f, tr, te, ytr, _ in v7._plan(ctx, cfg)}

    def prob(self, fold: int, perm: int | None = None) -> tuple:
        train, test, y = self.plan[fold]
        y_fit = y
        if perm is not None:
            rng = np.random.default_rng(
                permutation_seed(self.cfg.training.seed, perm, fold)
            )
            y_fit = y[rng.permutation(len(y))]
        pipe = v7.lr_fit(self.X, train, y_fit, fold, self.cfg, y_true=y)
        return list(test), v7.prob_sad(pipe, self.X.loc[test])


class _V12:
    """ridge_v12/<prefix>_concat refit, as run_v12.step_fit / null_draw do it."""

    def __init__(self, ctx, cfg=config):
        self.cfg = cfg
        prefix = cfg.score_v12.headline[1].removesuffix("_concat")
        X = v12.embedding_matrix(prefix, ctx.full, cfg)
        self.plan = {}
        for fold in range(cfg.cv.n_splits):
            train, test = v12.fold_sets(fold, ctx)
            self.plan[fold] = (
                X.loc[train].to_numpy(dtype=float),
                X.loc[test].to_numpy(dtype=float),
                v12.scores(ctx, train, cfg),
                list(test),
            )

    def prob(self, fold: int, perm: int | None = None) -> tuple:
        Xtr, Xte, y, test = self.plan[fold]
        if perm is not None:
            rng = np.random.default_rng(
                permutation_seed(self.cfg.training.seed, perm, fold)
            )
            y = y[rng.permutation(len(y))]
        prob, _, _ = v12.ridge_prob(Xtr, y, Xte, fold, self.cfg)
        return test, prob


def refitters(ctx, cfg=config) -> list:
    """One refitter per component, in V16Config.components order."""
    out = []
    for key in cfg.ensemble_v16.components:
        key = tuple(key)
        if key in _baseline_keys(cfg):
            out.append(_Baseline(key, ctx, cfg))
        elif key == _v5_key(cfg):
            out.append(_V5(ctx, cfg))
        elif key == _v7_key(cfg):
            out.append(_V7(ctx, cfg))
        elif key == _v12_key(cfg):
            out.append(_V12(ctx, cfg))
        else:
            raise ValueError(f"no runner for component {key}")
    return out


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    e = cfg.ensemble_v16
    comps = [tuple(c) for c in e.components]
    want = _baseline_keys(cfg) | {_v5_key(cfg), _v7_key(cfg), _v12_key(cfg)}
    if set(comps) != want or len(comps) != len(want):
        raise ValueError(
            "V16Config.components must be the two LR baselines and the v5, v7 "
            f"and v12 headlines {sorted(want)}"
        )
    if len(e.weights) != len(comps) or min(e.weights) < 0:
        raise ValueError("V16Config.weights: one non-negative weight per component")
    if not np.isclose(sum(e.weights), 1.0):
        raise ValueError("V16Config.weights must sum to 1")
    if headline_key(cfg) in comps:
        raise ValueError("the ensemble row must differ from its components")
    if e.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V16Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if e.seed != cfg.training.seed:
        raise ValueError("V16Config.seed must equal TrainingConfig.seed")
    if e.analysis not in cfg.evaluation.analyses:
        raise ValueError(f"analysis {e.analysis!r} is not an evaluator analysis")
    if {e.analysis} != {
        cfg.signal_v5.analysis,
        cfg.drawing_v7.analysis,
        cfg.score_v12.analysis,
    }:
        raise ValueError("v16 and all components must use the same analysis set")
    if tuple(e.reference[:2]) in comps or tuple(e.reference[:2]) == headline_key(cfg):
        raise ValueError("the reference row must differ from the v16 rows")


# ---------------------------------------------------------------- settings


def settings(cfg=config) -> dict:
    e = asdict(cfg.ensemble_v16)
    for key in EXECUTION_KEYS:
        e.pop(key)
    return json.loads(
        json.dumps(
            {
                "ensemble_v16": e,
                "threshold": cfg.aggregate.threshold,
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
                "components_sha256": {
                    "/".join(k): (
                        v3._sha256(component_path(tuple(k), cfg))
                        if component_path(tuple(k), cfg).is_file()
                        else None
                    )
                    for k in cfg.ensemble_v16.components
                },
                "reference_sha256": (
                    v3._sha256(reference_path(cfg))
                    if reference_path(cfg).is_file()
                    else None
                ),
                "baselines_summary_sha256": (
                    v3._sha256(baselines_path(cfg).parent / "summary.json")
                    if (baselines_path(cfg).parent / "summary.json").is_file()
                    else None
                ),
                "v5_run_config": _json_or_none(v5.output_dir(cfg) / "run_config.json"),
                "v7_run_config": _json_or_none(v7.output_dir(cfg) / "run_config.json"),
                "v12_run_config": _json_or_none(
                    v12.output_dir(cfg) / "run_config.json"
                ),
            },
            default=str,
        )
    )


def _json_or_none(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_settings(path: Path, want: dict) -> None:
    path = Path(path)
    if path.is_file():
        have = json.loads(path.read_text(encoding="utf-8"))
        if have != want:
            changed = sorted(
                k for k in set(have) | set(want) if have.get(k) != want.get(k)
            )
            raise RuntimeError(
                f"{path} records different settings ({changed}); v16 runs once "
                "(Deviation 19). Log an addendum under Deviation 19 before any "
                "rerun; never delete the existing v16 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v16")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- inputs


def component_table(ctx, cfg=config) -> pd.DataFrame:
    """One row per primary respondent: fold, label and each component's
    stored P(SAD) (columns p0, p1, ... in components order). Checks that
    every component covers the primary set with the same folds and labels.
    Middle-band rows (ridge_v5 predicts them) are dropped first."""
    e = cfg.ensemble_v16
    merged = None
    for i, key in enumerate(e.components):
        key = tuple(key)
        path = component_path(key, cfg)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run that version first")
        preds = pd.read_csv(path, dtype={"participant_id": str})
        part = preds[(preds["model"] == key[0]) & (preds["feature_set"] == key[1])]
        part = part[part["analysis"] == e.analysis]
        part = part[~part["in_middle_band"].astype(str).str.lower().eq("true")]
        if part.empty:
            raise ValueError(f"{'/'.join(key)} has no rows in {path}")
        if part["participant_id"].duplicated().any():
            raise ValueError(f"{'/'.join(key)}: duplicate respondents in {path}")
        if sorted(part["participant_id"]) != sorted(ctx.primary):
            raise ValueError(f"{'/'.join(key)} does not cover the primary set")
        part = part.set_index("participant_id")[["fold", "label", "prob_sad"]]
        part = part.rename(columns={"prob_sad": f"p{i}"})
        if merged is None:
            merged = part
            continue
        merged = merged.merge(
            part, left_index=True, right_index=True, suffixes=("", "_other")
        )
        if (merged["fold"] != merged["fold_other"]).any():
            raise ValueError("components disagree on respondents' folds")
        if (merged["label"] != merged["label_other"]).any():
            raise ValueError("components disagree on respondents' labels")
        merged = merged.drop(columns=["fold_other", "label_other"])
    folds = ctx.folds.set_index("participant_id")["outer_fold"]
    if (merged["fold"].to_numpy() != folds.loc[merged.index].to_numpy()).any():
        raise ValueError("component folds differ from folds.csv")
    labels = ctx.labels[cfg.labeling.label_column]
    if (merged["label"].to_numpy() != labels.loc[merged.index].to_numpy()).any():
        raise ValueError("component labels differ from labels.csv")
    for i in range(len(e.components)):
        p = merged[f"p{i}"].to_numpy(dtype=float)
        if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
            raise ValueError(f"component {i}: P(SAD) outside [0, 1]")
    return merged.loc[sorted(merged.index)]


def combine(probs, cfg=config) -> np.ndarray:
    """Fixed weighted mean of the component P(SAD) arrays."""
    w = cfg.ensemble_v16.weights
    return sum(wi * np.asarray(p, dtype=float) for wi, p in zip(w, probs))


def check_reproduces(table: pd.DataFrame, refits: list, cfg=config) -> dict:
    """Refit fold 0 of every component; the max |difference| to the stored
    P(SAD). Stops if any exceeds V16Config.reproduce_atol."""
    out = {}
    for i, (key, refit) in enumerate(zip(cfg.ensemble_v16.components, refits)):
        ids, prob = refit.prob(0)
        diff = float(np.max(np.abs(table.loc[ids, f"p{i}"].to_numpy() - prob)))
        out["/".join(key)] = diff
        if diff > cfg.ensemble_v16.reproduce_atol:
            raise RuntimeError(
                f"{'/'.join(key)}: refit of fold 0 differs from the stored "
                f"predictions by {diff:.3g}; its inputs changed. Stop."
            )
    return out


def fold_sets(fold: int, ctx) -> list:
    _, test = fold_ids(ctx.folds, fold, ctx.primary)
    train, _ = fold_ids(ctx.folds, fold, ctx.full)
    assert_no_leakage(train, test)
    return list(test)


# ---------------------------------------------------------------- steps


def preflight(cfg=config) -> dict:
    """Check every v16 input before anything is written; counts only, plus
    the fold-0 reproduction check (no metric)."""
    require_frozen_or_synthetic(cfg, "run_v16")
    check_config(cfg)
    e = cfg.ensemble_v16
    hashes = v3._check_hashes(cfg)
    ctx = v5.context(cfg)
    sad = ctx.is_sad(ctx.primary, cfg)
    n, n_sad = len(ctx.primary), int(sad.sum())
    n_happy = n - n_sad
    majority = max(n_sad, n_happy) / n
    synthetic = is_synthetic_root(cfg.paths.data_root)
    if not synthetic:
        want = (e.expected_n_primary, e.expected_n_happy, e.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != e.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{e.expected_majority}. Stop."
            )
    table = component_table(ctx, cfg)
    for fold in range(cfg.cv.n_splits):
        fold_sets(fold, ctx)
    reproduce = check_reproduces(table, refitters(ctx, cfg), cfg)
    summary = {
        "analysis": e.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_primary": n,
        "n_primary_happy": n_happy,
        "n_primary_sad": n_sad,
        "majority": round(majority, 4),
        "components": ["/".join(c) for c in e.components],
        "weights": list(e.weights),
        "fold0_refit_max_abs_diff": reproduce,
        "per_fold_n": table["fold"].value_counts().sort_index().to_dict(),
        "headline": "/".join(headline_key(cfg)),
        "n_permutations": e.n_permutations,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


def _pred_rows(model, fs, table, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    frames = []
    for fold, part in table.assign(prob=prob).groupby("fold"):
        ids = list(part.index)
        frames.append(
            _rows(
                cfg.ensemble_v16.analysis,
                model,
                fs,
                int(fold),
                ids,
                labels,
                part["prob"].to_numpy(),
                ctx.middle(),
            )[list(PRED_COLUMNS)]
        )
    return pd.concat(frames, ignore_index=True)


def step_fit(cfg=config) -> Path:
    """predictions.csv (ensemble + the five components). No metric printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    table = component_table(ctx, cfg)
    e = cfg.ensemble_v16
    probs = [table[f"p{i}"].to_numpy() for i in range(len(e.components))]
    frames = [_pred_rows(*headline_key(cfg), table, combine(probs, cfg), ctx, cfg)]
    for i, key in enumerate(e.components):
        frames.append(_pred_rows(*key, table, probs[i], ctx, cfg))
    preds = pd.concat(frames, ignore_index=True).sort_values(
        ["model", "feature_set", "fold", "participant_id"], ignore_index=True
    )
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    read_predictions(cfg)
    print(f"fit: {len(v16_rows(cfg))} v16 rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.ensemble_v16.analysis,
        str(path),
        cfg,
    )


def step_evaluate(cfg=config) -> Path:
    out = _start(cfg)
    e = cfg.ensemble_v16
    preds = read_predictions(cfg)
    head = preds[
        (preds["model"] == headline_key(cfg)[0])
        & (preds["feature_set"] == headline_key(cfg)[1])
    ]
    ref = reference_rows(sorted(head["participant_id"]), cfg)
    if len(ref):
        preds = pd.concat([preds, ref], ignore_index=True)
    result = evaluator.evaluate(evaluator.analysis_frame(preds, e.analysis), cfg)
    written = []
    for name, table in (
        ("metrics.csv", result.comparison),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table.to_csv(path, index=False)
        written.append(path)
    a = result.groups[(e.analysis, *headline_key(cfg))]
    rows = []
    keys = [reference_key(cfg)] + [tuple(k) for k in e.components]
    for key in keys:
        if (e.analysis, *key) not in result.groups:
            continue
        b = result.groups[(e.analysis, *key)]
        delta, lo, hi = evaluator.paired_diff_ci(
            a, b, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
        )
        rows.append(
            {
                "role": "descriptive",
                "model": "/".join(headline_key(cfg)),
                "reference": "/".join(key),
                "delta_macro_f1": delta,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    path = out / "paired.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def null_draw(perm: int, refits: list, truth: dict, cfg=config) -> tuple:
    """(macro-F1, accuracy) of the ensemble in one draw: every component
    refit with its own shuffled training targets, null P(SAD) combined with
    the fixed weights; test labels true."""
    probs, y = [], []
    for fold in range(cfg.cv.n_splits):
        parts = [refit.prob(fold, perm) for refit in refits]
        ids = parts[0][0]
        aligned = []
        for got_ids, prob in parts:
            order = pd.Series(np.asarray(prob), index=got_ids)
            aligned.append(order.loc[ids].to_numpy())
        probs.append(combine(aligned, cfg))
        y.append(np.array([truth[p] for p in ids], dtype=bool))
    return v7._scores(np.concatenate(y), np.concatenate(probs), cfg)


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def null_distribution(ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    e = cfg.ensemble_v16
    final, n = null_path(cfg), e.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    refits = refitters(ctx, cfg)
    truth = dict(zip(ctx.primary, ctx.is_sad(ctx.primary, cfg)))
    step, total_began = e.permutation_chunk, time.perf_counter()
    for start in range(0, n, step):
        path = chunk_path(start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, refits, truth, cfg) for k in draws
        )
        v7._save_npy(np.asarray(values, dtype=float), path)
        took = time.perf_counter() - began
        left = (n - draws[-1] - 1) / max(len(draws), 1) * took
        print(
            f"draws {start}-{draws[-1]} in {took:.1f} s; about {left / 60:.1f} "
            f"min left ({(time.perf_counter() - total_began) / 60:.1f} min so far)",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(s, cfg)) for s in range(0, n, step)])
    v7._save_npy(null, final)
    return null


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    out = _start(cfg)
    ctx = v5.context(cfg)
    model, row = headline_key(cfg)
    preds = read_predictions(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == row)]
    obs_f1, obs_acc = v7._scores(
        (part["label"] == SAD).to_numpy(), part["prob_sad"].to_numpy(), cfg
    )
    null = null_distribution(ctx, cfg, n_jobs)
    table = pd.DataFrame(
        [
            {
                "row": f"{model}/{row}",
                "role": "headline",
                "n": len(null),
                "seed": cfg.training.seed,
                "observed_macro_f1": obs_f1,
                "p_macro_f1": p_value(null[:, 0], obs_f1),
                "null_mean_macro_f1": float(null[:, 0].mean()),
                "observed_accuracy": obs_acc,
                "p_accuracy": p_value(null[:, 1], obs_acc),
                "null_mean_accuracy": float(null[:, 1].mean()),
            }
        ]
    )
    path = out / "permutation.csv"
    table.to_csv(path, index=False)
    print(f"Written: {path}")
    return path


# ---------------------------------------------------------------- report


def _ci(row, m: str) -> str:
    return f"{row[m]:.3f} [{row[m + '_ci_low']:.3f}, {row[m + '_ci_high']:.3f}]"


def _metric_line(row) -> str:
    return (
        f"macro-F1 {_ci(row, 'macro_f1')}; accuracy {_ci(row, 'accuracy')}; "
        f"balanced accuracy {_ci(row, 'balanced_accuracy')}; "
        f"ROC-AUC {_ci(row, 'roc_auc')}"
    )


def plot_rows(table: pd.DataFrame, majority: float, path: Path, cfg=config) -> None:
    labels = [f"{m}/{f}" for m, f in zip(table["model"], table["feature_set"])]
    y = np.arange(len(table))[::-1]
    acc = table["accuracy"].to_numpy()
    err = np.vstack([acc - table["accuracy_ci_low"], table["accuracy_ci_high"] - acc])
    fig, ax = plt.subplots(figsize=(7.0, 0.6 * len(table) + 1.4))
    ax.errorbar(acc, y, xerr=err, fmt="o", color="#2a6fbb", capsize=3)
    ax.axvline(majority, color="#888888", ls="--", lw=1)
    ax.text(majority, y.max() + 0.6, " majority", color="#666666", fontsize=8)
    target = cfg.ensemble_v16.target_accuracy
    ax.axvline(target, color="#bb3a2a", ls=":", lw=1)
    ax.text(target, y.max() + 0.6, " brief target", color="#bb3a2a", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.3, 0.9)
    ax.set_xlabel("accuracy on the primary set (95% bootstrap CI)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def step_report(cfg=config) -> Path:
    out = _start(cfg)
    e = cfg.ensemble_v16
    for name in (
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        if not (out / name).is_file():
            raise FileNotFoundError(f"{out / name} not found; run the earlier steps")
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv")
    perm = pd.read_csv(out / "permutation.csv").iloc[0]

    def row_of(model, fs):
        hit = metrics[(metrics["model"] == model) & (metrics["feature_set"] == fs)]
        if hit.empty:
            raise ValueError(f"{model}/{fs} missing from metrics.csv")
        return hit.iloc[0]

    order = v16_rows(cfg)
    ref_hit = (metrics["model"] == reference_key(cfg)[0]) & (
        metrics["feature_set"] == reference_key(cfg)[1]
    )
    if ref_hit.any():
        order = order + [reference_key(cfg)]
    table = pd.DataFrame([row_of(m, f) for m, f in order])
    head = row_of(*headline_key(cfg))
    n, n_sad = int(head["n_participants"]), int(head["n_sad"])
    majority = max(n_sad, n - n_sad) / n
    weights = ", ".join(
        f"{w:g} x {'/'.join(c)}" for w, c in zip(e.weights, e.components)
    )
    lines = [
        REPORT_HEADER,
        "EMHA v16 -- fixed equal-weight ensemble of every pre-registered linear model",
        "",
        "1. Data and setting",
        f" test: the primary set, n = {n} (SAD {n_sad}, HAPPY {n - n_sad}); "
        f"majority {majority:.3f}",
        f" prob_sad = {weights} (out-of-fold, read unchanged); SAD at >= "
        f"{cfg.aggregate.threshold:g}. Nothing is fit.",
        "",
        f"2. Pre-declared headline: {'/'.join(headline_key(cfg))}",
        f" {_metric_line(head)}; majority (evaluator, training-fold) "
        f"{head['majority_baseline']:.3f}",
        f" permutation test (N = {int(perm['n'])}, seed {int(perm['seed'])}):",
        f"  macro-F1 p = {perm['p_macro_f1']:.4f} (null mean "
        f"{perm['null_mean_macro_f1']:.3f})",
        f"  accuracy p = {perm['p_accuracy']:.4f} (null mean "
        f"{perm['null_mean_accuracy']:.3f})",
        " per fold (macro-F1 / accuracy / n):",
    ]
    hm, hf = headline_key(cfg)
    pf = per_fold[(per_fold["model"] == hm) & (per_fold["feature_set"] == hf)]
    for _, r in pf.sort_values("fold").iterrows():
        lines.append(
            f"  fold {int(r['fold'])}: n {int(r['n_participants'])}, "
            f"{r['macro_f1']:.3f} / {r['accuracy']:.3f}"
        )
    cm = confusion[(confusion["model"] == hm) & (confusion["feature_set"] == hf)]
    if not cm.empty:
        c = cm.iloc[0]
        lines.append(
            " confusion (SAD positive): "
            + ", ".join(f"{k} {int(c[k])}" for k in ("tp", "fn", "fp", "tn") if k in c)
        )
    lines += ["", "3. All v16 rows (descriptive except the headline; reference quoted)"]
    for (m, f), (_, r) in zip(order, table.iterrows()):
        tag = " HEADLINE" if (m, f) == headline_key(cfg) else ""
        tag = " REFERENCE" if (m, f) == reference_key(cfg) else tag
        lines.append(f" {m}/{f}: {_metric_line(r)}{tag}")
    lines += ["", "4. Paired macro-F1 differences (descriptive)"]
    for _, r in paired.iterrows():
        lines.append(
            f" {r['model']} - {r['reference']}: {r['delta_macro_f1']:+.3f} "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        )
    lines += [
        "",
        "5. How to read it (plan section 5, written before any v16 number)",
        f" Compare accuracy with the majority baseline {majority:.3f}, with v15",
        " (0.588) and with the five components. A p below 0.05 shows a signal;",
        f" it does not show the {e.target_accuracy:.0%} target or a 60% target. A",
        " v16 at or above 0.60 is one more look at the same respondents and",
        " needs new data to confirm. A v16 below v15 is reported as it is; v15",
        " is not replaced.",
        "",
        f"6. Limitations. {LIMITATIONS}",
    ]
    final = final_dir(cfg)
    final.mkdir(parents=True, exist_ok=True)
    path = final / e.report_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_rows(table, majority, final / e.figure_rows, cfg)
    print(f"Written: {path}")
    print(f"Written: {final / e.figure_rows}")
    return path


# ---------------------------------------------------------------- snapshot


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.ensemble_v16.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v16 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
        f"tops: {' '.join(tops)}\nutc: {stamp}\nfiles: {len(rows)}"
    )
    hash_tree.write(rows, path, header)
    print(f"wrote {len(rows)} checksums to {path}")
    return path


def step_compare(cfg=config) -> dict:
    path = snapshot_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step snapshot first")
    check_config(cfg)
    diff = hash_tree.compare(
        Path(cfg.paths.output_root),
        path,
        list(cfg.ensemble_v16.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError(
            "compare FAILED: files changed or appeared outside v16 paths since "
            "the snapshot (another run writing to the same output root also "
            "triggers this; read the list above)"
        )
    print("OK")
    return diff


# ---------------------------------------------------------------- CLI


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def run_step(step: str, cfg=config, n_jobs: int = 1):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "preflight":
        return preflight(cfg)
    if step == "fit":
        return step_fit(cfg)
    if step == "evaluate":
        return step_evaluate(cfg)
    if step == "permutation":
        return step_permutation(cfg, n_jobs)
    if step == "report":
        return step_report(cfg)
    if step == "compare":
        return step_compare(cfg)
    raise ValueError(f"unknown step {step!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step", choices=STEPS, required=True)
    parser.add_argument("--n-jobs", type=int, default=1, help="speed only")
    args = parser.parse_args(argv)
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v16 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
