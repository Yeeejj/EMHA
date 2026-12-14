"""
v10 -- confident predictions only (selective classification) on the v1
lr_embeddings/concat model. EXPLORATORY, post hoc (EVALUATION_PROTOCOL.md
section 9, Deviation 12). Never part of the primary claim; the primary
model stays CNN-HMM v1 (run_hybrid.py). No new model is trained and v1-v9
outputs are only read.

Per outer fold k (folds.csv, primary set only; the middle band is never
used; assert_no_leakage every fold):
  a) refit lr_embeddings/concat on outer-train exactly as
     run_baselines.run (same matrix, same train ids, fit_lr with pca=True,
     seed = TrainingConfig.seed + k); its test P(SAD) must equal the saved
     v1 predictions within V10Config.reproduce_tol with every HAPPY/SAD
     call identical, else the run stops
  b) inner out-of-fold P(SAD) of the outer-train respondents:
     StratifiedKFold(inner_folds, shuffle, inner_seed_base + k) on the
     TRUE labels, the same fit_lr on 4/5, predict 1/5
  c) confidence = |P(SAD) - 0.5|
  d) cut-off t_k(c) = (1 - c) quantile of the outer-train OOF confidence;
     a test respondent is answered when its confidence >= t_k(c)
  e) answered respondents are SAD when P(SAD) >= AggregateConfig.threshold
No test label is used in a-d (src/analysis/selective_v10.py).

Headline (pre-declared, the only test): accuracy on the answered
respondents at headline_coverage (0.30), with realized coverage, answered
HAPPY/SAD counts and majority rate, balanced accuracy, macro-F1, per-class
recall, participant bootstrap CIs, and a permutation test (outer-train
labels shuffled with permutation_seed(seed, draw, fold); outer model,
inner OOF and cut-off refit on the shuffled labels; inner folds stratified
on the true labels; answered test respondents scored against true
labels). Descriptive: the other coverages, the coverage curve, the pooled
top-c variant (D-c) and the pooled method on saved predictions of other
models (D-d).

    python -m src.analysis.run_v10 --step snapshot
    python -m src.analysis.run_v10 --step preflight
    python -m src.analysis.run_v10 --step fit
    python -m src.analysis.run_v10 --step evaluate
    python -m src.analysis.run_v10 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v10 --step report
    python -m src.analysis.run_v10 --step compare

Outputs (v10 paths only): results/confident_v10/primary/ (run_config.json,
fold_<k>.npz, predictions.csv, reproduction.csv, cutoffs.csv,
metrics.csv, curve.csv, per_fold.csv, pooled_rows.csv, permutation/,
permutation.csv); results/final/EXPLORATORY_v10.txt, fig_v10_coverage.png;
<output_root>/logs/v10_<step>_<UTC>.log;
<output_root>/v10_checksums_before.txt.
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
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from scripts import hash_tree
from src.analysis import selective_v10 as sel
from src.analysis.permutation import permutation_seed
from src.data.dataloader import labels_csv_path
from src.training import evaluator
from src.training import run_baselines as rb
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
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
EXECUTION_KEYS = ("perm_chunk",)
CI_METRICS = (
    "coverage",
    "majority_rate",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "recall_sad",
    "recall_happy",
)
NOT_RUN = "not available (not run)"
NOT_IN_FILE = "not available (row not in file)"
IDS_DIFFER = "skipped: ids differ"
LABELS_DIFFER = "skipped: labels differ"
OK = "ok"
REPORT_HEADER = (
    "EXPLORATORY, POST HOC (Deviation 12). Not part of the primary claim; "
    "the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused)."
)
LIMITATIONS = (
    "Limitations. v10 is post hoc (Deviation 12), decided after the v1-v9 "
    "results were known; it is the tenth look at the same respondents. No "
    "model was trained or tuned for it: it changes only how v1's "
    "lr_embeddings/concat output is reported. The accuracy at a coverage "
    "below 1.0 describes the answered respondents only, not the whole "
    "sample; the 70% target was set for all respondents. The cut-off comes "
    "from training respondents, so the realized coverage is close to, not "
    "exactly, the nominal one. Only the headline (coverage 0.30) is a test; "
    "every other coverage, the curve and the pooled rows are descriptive. "
    "The label is a concurrent self-report, not a diagnosis."
)
SERIES, SECOND, REFERENCE, MUTED, GRID = (
    "#2a78d6",
    "#eb6834",
    "#898781",
    "#898781",
    "#e1e0d9",
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    c = cfg.confident_v10
    return cfg.paths.results_dir / c.output_subdir / c.analysis


def fold_path(fold: int, cfg=config) -> Path:
    return output_dir(cfg) / f"fold_{fold}.npz"


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.confident_v10.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.confident_v10.log_subdir
        / f"v10_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v10 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    c = cfg.confident_v10
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / c.report_name),
        rel(final_dir(cfg) / c.figure_coverage),
    ]


def v1_path(cfg=config) -> Path:
    """The saved v1 baseline predictions v10 must reproduce (read only)."""
    return (
        cfg.paths.results_dir
        / cfg.baselines.output_subdir
        / cfg.confident_v10.analysis
        / "predictions.csv"
    )


def pooled_source(rel: str, cfg=config) -> Path:
    return Path(cfg.paths.output_root) / rel


def answered_column(c: float) -> str:
    return f"answered_{int(round(c * 100))}"


def all_coverages(cfg=config) -> list:
    """Coverages and curve points, highest first, without duplicates."""
    c = cfg.confident_v10
    return sorted({float(x) for x in tuple(c.coverages) + tuple(c.curve)}, reverse=True)


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    c = cfg.confident_v10
    for name, values in (("coverages", c.coverages), ("curve", c.curve)):
        if not values or any(not 0.0 < float(v) <= 1.0 for v in values):
            raise ValueError(f"V10Config.{name} must be non-empty and in (0, 1]")
        if len(set(values)) != len(values):
            raise ValueError(f"V10Config.{name} has duplicates")
    if 1.0 not in c.coverages:
        raise ValueError("V10Config.coverages must include 1.0 (the full set)")
    if c.headline_coverage not in c.coverages:
        raise ValueError("headline_coverage must be one of V10Config.coverages")
    if c.headline_coverage == 1.0:
        raise ValueError("headline_coverage must be below 1.0")
    if tuple(c.model) != ("lr_embeddings", "concat"):
        raise ValueError("v10 reports v1's lr_embeddings/concat model only")
    if c.inner_folds < 2:
        raise ValueError("inner_folds must be >= 2")
    if c.reproduce_tol < 0 or c.n_permutations < 1 or c.perm_chunk < 1:
        raise ValueError("reproduce_tol >= 0, n_permutations and perm_chunk >= 1")
    if c.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V10Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if c.seed != cfg.training.seed:
        raise ValueError("V10Config.seed must equal TrainingConfig.seed")
    keys = [(m, fs) for m, fs, _ in c.pooled_rows]
    if len(set(keys)) != len(keys) or tuple(c.model) in keys:
        raise ValueError("pooled_rows must be distinct models other than v10's own")
    for _, _, rel in c.pooled_rows:
        if not rel.startswith("results/") or not rel.endswith("predictions.csv"):
            raise ValueError(f"pooled_rows path {rel!r} must be a results/ file")


# ---------------------------------------------------------------- settings


def _input_files(cfg=config) -> list:
    emb = cfg.paths.results_dir / cfg.embedding.output_subdir
    prefix = cfg.confident_v10.embedding_prefix
    return [emb / f"{prefix}_{f}.npz" for f in rb.FAMILIES] + [v1_path(cfg)]


def settings(cfg=config) -> dict:
    c = asdict(cfg.confident_v10)
    for key in EXECUTION_KEYS:
        c.pop(key)
    return json.loads(
        json.dumps(
            {
                "confident_v10": c,
                "baselines": asdict(cfg.baselines),
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "threshold": cfg.aggregate.threshold,
                "ci_level": cfg.evaluation.ci_level,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
                "inputs_sha256": {
                    p.name if p != v1_path(cfg) else "baselines/predictions.csv": (
                        v3._sha256(p) if p.is_file() else None
                    )
                    for p in _input_files(cfg)
                },
            },
            default=str,
        )
    )


def check_settings(path: Path, want: dict) -> None:
    path = Path(path)
    if path.is_file():
        have = json.loads(path.read_text(encoding="utf-8"))
        if have != want:
            changed = sorted(
                k for k in set(have) | set(want) if have.get(k) != want.get(k)
            )
            raise RuntimeError(
                f"{path} records different settings ({changed}); v10 runs once "
                "(Deviation 12, R25). Log an addendum under Deviation 12 before "
                "any rerun; never delete the existing v10 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v10")
    check_config(cfg)
    if not snapshot_path(cfg).is_file():
        raise RuntimeError("run --step snapshot first (before any v10 output exists)")
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- data


def fold_sets(fold: int, ctx) -> tuple:
    """(train, test) primary ids of an outer fold, sorted; never overlapping."""
    train, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if (set(train) | set(test)) & ctx.middle():
        raise ValueError(f"fold {fold}: middle-band respondent in a v10 fold")
    return list(train), list(test)


def label_index(ids, ctx, cfg=config) -> np.ndarray:
    """0/1 labels as run_baselines maps them (LabelingConfig column)."""
    labels = ctx.labels[cfg.labeling.label_column]
    return labels.loc[list(ids)].map(cfg.data.label_to_index).to_numpy()


def feature_matrix(ctx, cfg=config) -> pd.DataFrame:
    """The v1 lr_embeddings/concat matrix (run_baselines.feature_sets builds
    the same one): participant-mean frozen ResNet18 embedding per family,
    side by side."""
    emb = rb._embedding_sets(cfg, cfg.confident_v10.embedding_prefix, rb.FAMILIES)
    if emb is None:
        raise FileNotFoundError(
            f"{cfg.confident_v10.embedding_prefix}_*.npz missing; "
            "run src.features.embeddings"
        )
    X = emb[cfg.confident_v10.model[1]]
    missing = sorted(set(ctx.primary) - set(X.index))
    if missing:
        raise ValueError(f"no embeddings for {len(missing)} respondents: {missing[:5]}")
    X = X.loc[ctx.primary]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("non-finite embedding values")
    return X


def _fit(X: pd.DataFrame, ids, y, fold: int, cfg=config, cv_labels=None):
    return rb.fit_lr(
        X.loc[list(ids)],
        y,
        cfg,
        pca=True,
        seed=cfg.training.seed + fold,
        cv_labels=cv_labels,
    )


def _prob(pipe, X: pd.DataFrame, ids) -> np.ndarray:
    sad = config.data.label_to_index[SAD]
    col = list(pipe.classes_).index(sad)
    return pipe.predict_proba(X.loc[list(ids)].to_numpy(dtype=float))[:, col]


def inner_splits(y_true: np.ndarray, fold: int, cfg=config) -> list:
    """Inner folds of the outer-train respondents, stratified on the TRUE
    labels (also in permutation draws)."""
    c = cfg.confident_v10
    skf = StratifiedKFold(
        n_splits=c.inner_folds, shuffle=True, random_state=c.inner_seed_base + fold
    )
    return list(skf.split(np.zeros((len(y_true), 1)), y_true))


def fold_fit(
    X: pd.DataFrame,
    train: list,
    test: list,
    y_true: np.ndarray,
    fold: int,
    cfg=config,
    y_fit: np.ndarray | None = None,
) -> tuple:
    """(test P(SAD), outer-train OOF P(SAD)). y_fit (permutation draws) are
    the labels the models learn; inner folds and every GridSearch are
    stratified on y_true. With y_fit None this is exactly v1's outer model
    plus the true-label inner OOF."""
    permuted = y_fit is not None
    y_fit = y_true if y_fit is None else np.asarray(y_fit)
    outer = _fit(X, train, y_fit, fold, cfg, cv_labels=y_true if permuted else None)
    p_test = _prob(outer, X, test)
    train_arr = np.asarray(train)
    oof = np.full(len(train), np.nan)
    for tr, va in inner_splits(y_true, fold, cfg):
        pipe = _fit(
            X,
            train_arr[tr],
            y_fit[tr],
            fold,
            cfg,
            cv_labels=y_true[tr] if permuted else None,
        )
        oof[va] = _prob(pipe, X, train_arr[va])
    if np.isnan(oof).any():
        raise RuntimeError(f"fold {fold}: inner out-of-fold predictions incomplete")
    return p_test, oof


def fold_cutoffs(oof: np.ndarray, coverages) -> dict:
    conf = sel.confidence(oof)
    return {float(c): sel.cutoff(conf, c) for c in coverages}


# ---------------------------------------------------------------- v1 rows


def v1_rows(ctx, cfg=config) -> pd.DataFrame:
    """Saved v1 lr_embeddings/concat test rows of the primary set."""
    path = v1_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run src.training.run_baselines")
    analysis = cfg.confident_v10.analysis
    frame = evaluator.analysis_frame(
        evaluator.validate(
            pd.read_csv(path, dtype={"participant_id": str}), analysis, str(path), cfg
        ),
        analysis,
    )
    model, fs = cfg.confident_v10.model
    rows = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
    if sorted(rows["participant_id"]) != sorted(ctx.primary):
        raise ValueError(
            f"{path}: {model}/{fs} respondents differ from the primary set"
        )
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    if (
        rows["fold"].to_numpy() != fold_of.loc[rows["participant_id"]].to_numpy()
    ).any():
        raise ValueError(f"{path}: {model}/{fs} folds differ from folds.csv")
    return rows.set_index("participant_id")


def reproduction(fold: int, test: list, p_test: np.ndarray, saved, cfg=config):
    """Max |refit - saved v1| test P(SAD) of a fold. Raises when it is above
    V10Config.reproduce_tol or when any respondent's HAPPY/SAD call differs
    from the saved v1 call (plan section 6: stop, never adjust the recipe).
    The tolerance allows the floating-point noise of a different machine or
    library version (Deviation 12 amendment), not a different model."""
    want = saved.loc[test, "prob_sad"].to_numpy(dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    diff = np.abs(p_test - want)
    worst = float(diff.max()) if diff.size else 0.0
    thr = cfg.aggregate.threshold
    flipped = [test[i] for i in np.flatnonzero((p_test >= thr) != (want >= thr))]
    tol = cfg.confident_v10.reproduce_tol
    if worst > tol or flipped:
        order = np.argsort(-diff)[:5]
        detail = ", ".join(
            f"{test[i]}: refit {p_test[i]:.12f} vs saved {want[i]:.12f}" for i in order
        )
        why = (
            f"{len(flipped)} HAPPY/SAD calls differ (e.g. {flipped[:5]})"
            if flipped
            else f"max abs diff {worst:.3e} > {tol:g}"
        )
        raise RuntimeError(
            f"fold {fold}: refit does not reproduce v1 lr_embeddings/concat "
            f"({why}; max abs diff {worst:.3e}). Largest: {detail}. STOP: paste "
            "this log in the Project chat; do not adjust the recipe."
        )
    return worst


# ---------------------------------------------------------------- preflight


def _pooled_status(cfg=config) -> dict:
    out = {}
    for model, fs, rel in cfg.confident_v10.pooled_rows:
        path = pooled_source(rel, cfg)
        out[f"{model}/{fs}"] = "found" if path.is_file() else NOT_RUN
    return out


def preflight(cfg=config) -> dict:
    """Check every v10 input and the v1 reproduction; nothing is written."""
    require_frozen_or_synthetic(cfg, "run_v10")
    check_config(cfg)
    c = cfg.confident_v10
    hashes = v3._check_hashes(cfg)
    ctx = v5.context(cfg)
    if set(ctx.primary) & ctx.middle():
        raise ValueError("primary set overlaps the middle band")
    sad = ctx.is_sad(ctx.primary, cfg)
    n, n_sad = len(ctx.primary), int(sad.sum())
    n_happy = n - n_sad
    majority = max(n_sad, n_happy) / n
    synthetic = is_synthetic_root(cfg.paths.data_root)
    if not synthetic:
        want = (c.expected_n_primary, c.expected_n_happy, c.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != c.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{c.expected_majority}. Stop."
            )
    X = feature_matrix(ctx, cfg)
    saved = v1_rows(ctx, cfg)
    diffs = {}
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        pipe = _fit(X, train, label_index(train, ctx, cfg), fold, cfg)
        diffs[fold] = reproduction(fold, test, _prob(pipe, X, test), saved, cfg)
        print(f"fold {fold}: refit matches v1 (max abs diff {diffs[fold]:.2e})")
    summary = {
        "analysis": c.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_primary": n,
        "n_happy": n_happy,
        "n_sad": n_sad,
        "majority": round(majority, 4),
        "n_middle_band_unused": len(ctx.middle()),
        "features": f"{c.model[0]}/{c.model[1]} ({X.shape[1]} columns)",
        "reproduction_max_abs_diff": diffs,
        "coverages": list(c.coverages),
        "headline_coverage": c.headline_coverage,
        "pooled_rows": _pooled_status(cfg),
        "n_permutations": c.n_permutations,
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- fit


def _save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_fold(fold: int, cfg=config) -> dict:
    path = fold_path(fold, cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["test_ids"] = [str(p) for p in out["test_ids"]]
    out["train_ids"] = [str(p) for p in out["train_ids"]]
    out["cutoffs"] = dict(zip(out["coverage"].tolist(), out["cutoff"].tolist()))
    return out


def step_fit(cfg=config) -> Path:
    """fold_<k>.npz, predictions.csv, reproduction.csv, cutoffs.csv. No
    metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    X = feature_matrix(ctx, cfg)
    saved = v1_rows(ctx, cfg)
    covs = all_coverages(cfg)
    labels = ctx.labels[cfg.labeling.label_column]
    frames, repro, cuts = [], [], []
    for fold in range(cfg.cv.n_splits):
        began = time.perf_counter()
        train, test = fold_sets(fold, ctx)
        y_train = label_index(train, ctx, cfg)
        p_test, oof = fold_fit(X, train, test, y_train, fold, cfg)
        worst = reproduction(fold, test, p_test, saved, cfg)
        repro.append({"fold": fold, "n_test": len(test), "max_abs_diff": worst})
        t = fold_cutoffs(oof, covs)
        _save_npz(
            fold_path(fold, cfg),
            test_ids=np.asarray(test),
            test_prob=p_test,
            train_ids=np.asarray(train),
            oof_prob=oof,
            coverage=np.asarray(covs, dtype=float),
            cutoff=np.asarray([t[c] for c in covs], dtype=float),
        )
        cuts += [
            {"fold": fold, "coverage": c, "cutoff": t[c], "n_train": len(train)}
            for c in covs
        ]
        rows = rb._rows(
            cfg.confident_v10.analysis,
            cfg.confident_v10.model[0],
            cfg.confident_v10.model[1],
            fold,
            test,
            labels,
            p_test,
            ctx.middle(),
        )[list(rb.PRED_COLUMNS)]
        conf = sel.confidence(p_test)
        rows["confidence"] = conf
        for c in cfg.confident_v10.coverages:
            rows[answered_column(c)] = sel.answered(conf, t[float(c)])
        frames.append(rows)
        print(f"fit fold {fold}: {time.perf_counter() - began:.1f} s", flush=True)
    preds = pd.concat(frames, ignore_index=True)
    preds = preds.sort_values(["fold", "participant_id"], kind="mergesort")
    path = out / "predictions.csv"
    v3.write_part(preds.reset_index(drop=True), path)
    v3.write_part(pd.DataFrame(repro), out / "reproduction.csv")
    v3.write_part(pd.DataFrame(cuts), out / "cutoffs.csv")
    evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.confident_v10.analysis,
        str(path),
        cfg,
    )
    print(f"fit: {len(preds)} predictions -> {path}")
    return path


# ---------------------------------------------------------------- evaluate


def pooled_test(ctx, cfg=config) -> pd.DataFrame:
    """All test respondents of the five folds, sorted by participant_id:
    participant_id, fold, y_sad, prob_sad and one answered mask per
    coverage and curve point (each fold's own training cut-off)."""
    frames = []
    for fold in range(cfg.cv.n_splits):
        f = load_fold(fold, cfg)
        _, test = fold_sets(fold, ctx)
        if f["test_ids"] != test:
            raise RuntimeError(f"{fold_path(fold, cfg)}: respondents differ")
        conf = sel.confidence(f["test_prob"])
        frame = pd.DataFrame(
            {
                "participant_id": test,
                "fold": fold,
                "prob_sad": f["test_prob"],
            }
        )
        for c in all_coverages(cfg):
            frame[c] = sel.answered(conf, f["cutoffs"][c])
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table = table.sort_values("participant_id", kind="mergesort")
    table = table.reset_index(drop=True)
    table.insert(2, "y_sad", ctx.is_sad(table["participant_id"], cfg))
    return table


def metric_row(y, p, mask, weights, cfg=config) -> dict:
    """Point metrics of the answered rows plus percentile CIs on the shared
    participant resamples."""
    thr = cfg.aggregate.threshold
    row = sel.answered_metrics(y, p, mask, thr)
    boot = sel.resampled_metrics(y, p, mask, thr, weights)
    for m in CI_METRICS:
        row[f"{m}_ci_low"], row[f"{m}_ci_high"] = sel.percentile_ci(
            boot[m], cfg.evaluation.ci_level
        )
    return row


def _weights(n: int, cfg=config) -> np.ndarray:
    c = cfg.confident_v10
    return sel.resample_weights(n, c.n_bootstrap, c.seed)


def _read_pooled(model, fs, rel, ids, y_sad, cfg=config) -> tuple:
    """(status, prob_sad sorted like ids or None) of one saved predictions
    file: primary set, middle band dropped, the same respondents and
    labels as v10, else skipped (never merged)."""
    path = pooled_source(rel, cfg)
    if not path.is_file():
        return NOT_RUN, None
    frame = pd.read_csv(path, dtype={"participant_id": str})
    need = {"analysis", "model", "feature_set", "participant_id", "label", "prob_sad"}
    if need - set(frame.columns):
        return IDS_DIFFER, None
    rows = frame[
        (frame["model"] == model)
        & (frame["feature_set"] == fs)
        & (frame["analysis"] == cfg.confident_v10.analysis)
    ]
    if "in_middle_band" in rows.columns:
        mid = rows["in_middle_band"].map(
            {True: True, False: False, "True": True, "False": False}
        )
        rows = rows[~mid.fillna(False).astype(bool)]
    if rows.empty:
        return NOT_IN_FILE, None
    pids = rows["participant_id"].astype(str)
    if pids.duplicated().any() or sorted(pids) != list(ids):
        return IDS_DIFFER, None
    rows = rows.assign(participant_id=pids).set_index("participant_id").loc[list(ids)]
    if ((rows["label"] == SAD).to_numpy() != np.asarray(y_sad)).any():
        return LABELS_DIFFER, None
    return OK, rows["prob_sad"].to_numpy(dtype=float)


def pooled_table(table: pd.DataFrame, weights, cfg=config) -> pd.DataFrame:
    """D-c (v10's own test P(SAD)) and D-d (saved predictions of other
    models), pooled top-c over all test respondents, every coverage."""
    c = cfg.confident_v10
    ids = list(table["participant_id"])
    y = table["y_sad"].to_numpy()
    sources = [(c.model[0], c.model[1], "v10 fit (D-c)", OK, table["prob_sad"])]
    for model, fs, rel in c.pooled_rows:
        status, prob = _read_pooled(model, fs, rel, ids, y, cfg)
        sources.append((model, fs, rel, status, prob))
    rows = []
    for model, fs, source, status, prob in sources:
        base = {
            "model": model,
            "feature_set": fs,
            "source": source,
            "status": status,
            "method": "pooled",
        }
        for cov in c.coverages:
            row = {**base, "nominal_coverage": float(cov)}
            if prob is not None:
                p = np.asarray(prob, dtype=float)
                mask = sel.pooled_mask(p, cov)
                row.update(metric_row(y, p, mask, weights, cfg))
            rows.append(row)
    return pd.DataFrame(rows)


def step_evaluate(cfg=config) -> Path:
    """metrics.csv (coverages), curve.csv, per_fold.csv, pooled_rows.csv;
    no metric is printed."""
    out = _start(cfg)
    c = cfg.confident_v10
    ctx = v5.context(cfg)
    table = pooled_test(ctx, cfg)
    if sorted(table["participant_id"]) != sorted(ctx.primary):
        raise RuntimeError("v10 test respondents differ from the primary set")
    y = table["y_sad"].to_numpy()
    p = table["prob_sad"].to_numpy()
    weights = _weights(len(table), cfg)
    rows = {}
    for cov in all_coverages(cfg):
        rows[cov] = {
            "model": c.model[0],
            "feature_set": c.model[1],
            "method": "fold_cutoff",
            "nominal_coverage": cov,
            "role": "headline" if cov == c.headline_coverage else "descriptive",
            **metric_row(y, p, table[cov].to_numpy(), weights, cfg),
        }
    metrics = pd.DataFrame([rows[float(cov)] for cov in c.coverages])
    curve = pd.DataFrame([rows[float(cov)] for cov in c.curve])
    per_fold = []
    cutoffs = pd.read_csv(out / "cutoffs.csv")
    for (fold, cov), cut in cutoffs.set_index(["fold", "coverage"])["cutoff"].items():
        if float(cov) not in {float(x) for x in c.coverages}:
            continue
        part = table[table["fold"] == fold]
        m = sel.answered_metrics(
            part["y_sad"],
            part["prob_sad"],
            part[float(cov)],
            cfg.aggregate.threshold,
        )
        per_fold.append(
            {
                "fold": int(fold),
                "nominal_coverage": float(cov),
                "cutoff": cut,
                "n_test": len(part),
                **m,
            }
        )
    written = []
    for name, frame in (
        ("metrics.csv", metrics),
        ("curve.csv", curve),
        ("per_fold.csv", pd.DataFrame(per_fold)),
        ("pooled_rows.csv", pooled_table(table, weights, cfg)),
    ):
        path = out / name
        v3.write_part(frame, path)
        written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _plan(ctx, X: pd.DataFrame, cfg=config) -> list:
    """Per fold: (fold, train ids, test ids, true train labels, test y_sad)."""
    plan = []
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        plan.append(
            (
                fold,
                train,
                test,
                label_index(train, ctx, cfg),
                ctx.is_sad(test, cfg),
            )
        )
    return plan


def shuffled_labels(y_train: np.ndarray, perm: int, fold: int, cfg=config):
    """Outer-train labels of one draw (permutation_seed, as run_v7)."""
    rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
    return y_train[rng.permutation(len(y_train))]


def null_draw(perm: int, plan: list, X: pd.DataFrame, cfg=config) -> tuple:
    """(accuracy, balanced accuracy) of the answered test respondents at the
    headline coverage in one draw: outer model, inner OOF and cut-off refit
    on shuffled outer-train labels; test labels true."""
    cov = cfg.confident_v10.headline_coverage
    ys, ps, masks = [], [], []
    with threadpool_limits(limits=1):
        for fold, train, test, y_train, y_test in plan:
            shuffled = shuffled_labels(y_train, perm, fold, cfg)
            p_test, oof = fold_fit(X, train, test, y_train, fold, cfg, y_fit=shuffled)
            t = sel.cutoff(sel.confidence(oof), cov)
            ys.append(y_test)
            ps.append(p_test)
            masks.append(sel.answered(sel.confidence(p_test), t))
    m = sel.answered_metrics(
        np.concatenate(ys),
        np.concatenate(ps),
        np.concatenate(masks),
        cfg.aggregate.threshold,
    )
    return m["accuracy"], m["balanced_accuracy"]


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def _save_npy(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def null_distribution(ctx, X, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) accuracy and balanced accuracy; chunked and
    resumable."""
    c = cfg.confident_v10
    final, n = null_path(cfg), c.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    plan = _plan(ctx, X, cfg)
    step, total_began = c.perm_chunk, time.perf_counter()
    for start in range(0, n, step):
        path = chunk_path(start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, plan, X, cfg) for k in draws
        )
        _save_npy(np.asarray(values, dtype=float), path)
        took = time.perf_counter() - began
        left = (n - draws[-1] - 1) / max(len(draws), 1) * took
        print(
            f"draws {start}-{draws[-1]} in {took:.1f} s; projected {left / 60:.1f} "
            f"min left ({(time.perf_counter() - total_began) / 60:.1f} min so far)",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(s, cfg)) for s in range(0, n, step)])
    _save_npy(null, final)
    return null


def p_value(null, observed: float) -> float:
    """(1 + #{null >= observed}) / (1 + N); a draw with nobody answered
    (NaN) counts as >= observed, which can only raise p."""
    null = np.asarray(null, dtype=float)
    hits = np.sum(np.isnan(null) | (null >= observed))
    return float((1 + hits) / (1 + len(null)))


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    """Null distribution of the headline only; p for accuracy and balanced
    accuracy (same draws)."""
    out = _start(cfg)
    c = cfg.confident_v10
    ctx = v5.context(cfg)
    X = feature_matrix(ctx, cfg)
    metrics = pd.read_csv(out / "metrics.csv")
    head = metrics[metrics["role"] == "headline"].iloc[0]
    obs_acc, obs_bal = float(head["accuracy"]), float(head["balanced_accuracy"])
    null = null_distribution(ctx, X, cfg, n_jobs)
    table = pd.DataFrame(
        [
            {
                "row": f"{c.model[0]}/{c.model[1]} @ coverage {c.headline_coverage}",
                "role": "headline",
                "n": len(null),
                "seed": cfg.training.seed,
                "n_empty_draws": int(np.isnan(null[:, 0]).sum()),
                "observed_accuracy": obs_acc,
                "p_accuracy": p_value(null[:, 0], obs_acc),
                "null_mean_accuracy": float(np.nanmean(null[:, 0])),
                "observed_balanced_accuracy": obs_bal,
                "p_balanced_accuracy": p_value(null[:, 1], obs_bal),
                "null_mean_balanced_accuracy": float(np.nanmean(null[:, 1])),
            }
        ]
    )
    path = out / "permutation.csv"
    v3.write_part(table, path)
    print(f"Written: {path}")
    return path


# ---------------------------------------------------------------- report


def _ci(row, m: str) -> str:
    return (
        f"{row[m]:.3f} [{row[f'{m}_ci_low']:.3f}, {row[f'{m}_ci_high']:.3f}]"
        if pd.notna(row[m])
        else "n/a (nobody answered)"
    )


def accuracy_line(row, full_accuracy: float) -> str:
    """Every accuracy the report prints goes through here, so it always
    carries coverage, n answered, the answered-set majority rate and the
    full-set accuracy (Deviation 12, R22)."""
    return (
        f"accuracy {_ci(row, 'accuracy')} | coverage {row['nominal_coverage']:.2f} "
        f"(realized {row['coverage']:.3f}, n answered {int(row['n_answered'])}: "
        f"HAPPY {int(row['n_happy'])}, SAD {int(row['n_sad'])}) | answered "
        f"majority {row['majority_rate']:.3f} | full-set accuracy {full_accuracy:.3f}"
    )


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors="#333333", labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_coverage(curve: pd.DataFrame, path: Path, cfg=config) -> None:
    """Accuracy and balanced accuracy vs nominal coverage (CI bands), the
    answered-set majority rate (dashed), the target (dotted), headline
    marked."""
    c = cfg.confident_v10
    x = curve["nominal_coverage"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for metric, color, name in (
        ("accuracy", SERIES, "accuracy"),
        ("balanced_accuracy", SECOND, "balanced accuracy"),
    ):
        ax.fill_between(
            x,
            curve[f"{metric}_ci_low"],
            curve[f"{metric}_ci_high"],
            color=color,
            alpha=0.15,
            linewidth=0,
        )
        ax.plot(
            x,
            curve[metric],
            color=color,
            linewidth=2,
            marker="o",
            ms=4,
            label=f"{name} [95% CI band]",
        )
    ax.plot(
        x,
        curve["majority_rate"],
        color=REFERENCE,
        linestyle="--",
        linewidth=1.5,
        label="answered-set majority rate",
    )
    ax.axhline(
        c.target_accuracy,
        color=MUTED,
        linestyle=":",
        linewidth=1,
        label=f"target {c.target_accuracy:.2f} (set for all respondents)",
    )
    head = curve[curve["nominal_coverage"] == c.headline_coverage]
    if len(head):
        h = head.iloc[0]
        ax.plot(
            h["nominal_coverage"],
            h["accuracy"],
            marker="D",
            ms=9,
            color=SERIES,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linestyle="none",
            label=f"headline (coverage {c.headline_coverage:.2f})",
        )
    ax.set_xlim(1.02, min(x) - 0.08)
    ax.set_xlabel("coverage (share of respondents the model answers)")
    ax.set_ylabel("answered respondents [95% bootstrap CI]")
    ax.set_title(
        "v10 confident predictions only, v1 lr_embeddings/concat "
        "(exploratory; only coverage 0.30 is a test)",
        fontsize=9,
    )
    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
    )
    _style(ax)
    evaluator._save(fig, path, cfg)


def _pooled_lines(pooled: pd.DataFrame, cfg=config) -> list:
    c = cfg.confident_v10
    lines = []
    for (model, fs), g in pooled.groupby(["model", "feature_set"], sort=False):
        first = g.iloc[0]
        tag = " (D-c)" if (model, fs) == tuple(c.model) else ""
        lines.append(f"  {model}/{fs}{tag}  [{first['source']}]")
        if first["status"] != OK:
            lines.append(f"    {first['status']}")
            continue
        full = g[g["nominal_coverage"] == 1.0].iloc[0]["accuracy"]
        for _, r in g.iterrows():
            lines.append(
                f"    {accuracy_line(r, full)}; balanced accuracy "
                f"{_ci(r, 'balanced_accuracy')}"
            )
    return lines


def step_report(cfg=config) -> Path:
    """EXPLORATORY_v10.txt and fig_v10_coverage.png (needs fit and
    evaluate; the permutation block says so when it has not run)."""
    out = _start(cfg)
    c = cfg.confident_v10
    ctx = v5.context(cfg)
    metrics = pd.read_csv(out / "metrics.csv")
    curve = pd.read_csv(out / "curve.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    pooled = pd.read_csv(out / "pooled_rows.csv")
    repro = pd.read_csv(out / "reproduction.csv")
    perm_path = out / "permutation.csv"
    perm = pd.read_csv(perm_path) if perm_path.is_file() else None
    sad = ctx.is_sad(ctx.primary, cfg)
    full = metrics[metrics["nominal_coverage"] == 1.0].iloc[0]
    full_acc = float(full["accuracy"])
    head = metrics[metrics["role"] == "headline"].iloc[0]
    model = "/".join(c.model)

    lines = [
        REPORT_HEADER,
        "EMHA v10 -- confident predictions only (selective classification)",
        "",
        "1. Data and setting",
        f"  primary set {len(ctx.primary)} (HAPPY {int((~sad).sum())}, SAD "
        f"{int(sad.sum())}); middle band {len(ctx.middle())} not used",
        f"  model: v1 {model}, refit unchanged; no new model trained",
        f"  confidence |P(SAD) - 0.5|; cut-off per fold = (1 - c) quantile of "
        f"the outer-train {c.inner_folds}-fold out-of-fold confidence; SAD when "
        f"P(SAD) >= {cfg.aggregate.threshold}",
        f"  coverages (fixed by Deviation 12): "
        f"{', '.join(f'{x:.2f}' for x in c.coverages)}; headline "
        f"{c.headline_coverage:.2f}",
        "",
        "2. Reproduction of v1 (refit test P(SAD) vs saved v1 predictions)",
    ]
    for _, r in repro.iterrows():
        lines.append(
            f"  fold {int(r['fold'])}: n {int(r['n_test'])}, max abs diff "
            f"{r['max_abs_diff']:.2e}"
        )
    lines.append(
        f"  tolerance {c.reproduce_tol:g} and identical HAPPY/SAD calls: all "
        "folds pass"
    )
    lines += [
        "",
        f"3. Pre-declared headline: {model} at coverage {c.headline_coverage:.2f}",
        f"  {accuracy_line(head, full_acc)}",
        f"  answered majority rate {_ci(head, 'majority_rate')} (the baseline to "
        "beat at this coverage, not the full-set majority)",
        f"  balanced accuracy {_ci(head, 'balanced_accuracy')}",
        f"  macro-F1 {_ci(head, 'macro_f1')}",
        f"  recall SAD {_ci(head, 'recall_sad')}; recall HAPPY "
        f"{_ci(head, 'recall_happy')}",
        f"  realized coverage {_ci(head, 'coverage')}",
    ]
    hf = per_fold[per_fold["nominal_coverage"] == c.headline_coverage]
    lines.append(
        "  n answered per fold: "
        + ", ".join(
            f"fold {int(r['fold'])} {int(r['n_answered'])}/{int(r['n_test'])}"
            for _, r in hf.iterrows()
        )
    )
    if perm is not None:
        r = perm.iloc[0]
        lines += [
            f"  permutation test (N = {int(r['n'])}, seed {int(r['seed'])}; draws "
            f"with nobody answered: {int(r['n_empty_draws'])}):",
            f"    accuracy           p = {r['p_accuracy']:.4f} (null mean "
            f"{r['null_mean_accuracy']:.3f})",
            f"    balanced accuracy  p = {r['p_balanced_accuracy']:.4f} (null mean "
            f"{r['null_mean_balanced_accuracy']:.3f})",
        ]
    else:
        lines.append("  permutation test: not run yet (--step permutation)")
    lines += [
        f"  beside it, all {len(ctx.primary)} respondents (coverage 1.00):",
        f"    {accuracy_line(full, full_acc)}",
        f"    balanced accuracy {_ci(full, 'balanced_accuracy')}; macro-F1 "
        f"{_ci(full, 'macro_f1')}",
        "",
        "4. All pre-declared coverages (only the headline is a test)",
    ]
    for _, r in metrics.iterrows():
        tag = "  HEADLINE" if r["role"] == "headline" else ""
        lines.append(f"  {accuracy_line(r, full_acc)}{tag}")
        lines.append(
            f"      balanced accuracy {_ci(r, 'balanced_accuracy')}; macro-F1 "
            f"{_ci(r, 'macro_f1')}"
        )
    lines += ["", "5. Coverage curve (descriptive; figure fig_v10_coverage.png)"]
    for _, r in curve.iterrows():
        lines.append(f"  {accuracy_line(r, full_acc)}")
    lines += [
        "",
        "6. Pooled cut-off (descriptive): rank all test respondents by "
        "confidence and keep the top share (label-free, but the cut-off uses "
        "test outputs)",
    ]
    lines += _pooled_lines(pooled, cfg)
    lines += ["", "7. Sentence for the paper (numbers from this run)"]
    p_text = (
        f"permutation p = {perm.iloc[0]['p_accuracy']:.3f}"
        if perm is not None
        else "permutation p = (not run yet)"
    )
    lines += [
        f'  "When the model answered only the {c.headline_coverage:.0%} of '
        "respondents it was most confident about (n = "
        f"{int(head['n_answered'])}), accuracy was {head['accuracy']:.1%} "
        f"(95% CI {head['accuracy_ci_low']:.1%}-{head['accuracy_ci_high']:.1%}), "
        f"against {head['majority_rate']:.1%} for always guessing the majority "
        f"class among those respondents ({p_text}). On all "
        f'{len(ctx.primary)} respondents, accuracy was {full_acc:.1%}."',
    ]
    lines += ["", "8. " + LIMITATIONS]
    path = final_dir(cfg) / c.report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure = final_dir(cfg) / c.figure_coverage
    plot_coverage(curve, figure, cfg)
    for p in (path, figure):
        print(f"Written: {p}")
    return path


# ---------------------------------------------------------------- snapshot


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.confident_v10.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v10 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
        list(cfg.confident_v10.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError(
            "compare FAILED: v10 changed or added files outside v10 paths"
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
            print(f"v10 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
