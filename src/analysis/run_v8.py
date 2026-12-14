"""
v8 -- block stacking + middle-band training data. EXPLORATORY, post hoc
(EVALUATION_PROTOCOL.md section 9, Deviation 10). Never part of the primary
claim; the primary model stays CNN-HMM v1. v1-v7 outputs are only read.

Blocks (all existing caches, label-free, one row per respondent; nothing
new is computed):
  emb_drawing, emb_word, emb_cursive   v1 participant-mean frozen ResNet18
                                       embeddings (results/embeddings)
  handcrafted                          v1 handcrafted_participant.csv
  drawing_proj, writing_graph, contrast  v7 caches (results/features)

Per outer fold k (folds.csv):
  training set T_k  outer-train primary respondents, plus the outer-train
                    middle-band respondents for "+mb" rows
  test set          fold k's PRIMARY respondents only (identical to v1-v7)
  base models       one run_baselines.fit_lr per block (C by inner CV on
                    T_k only, PCA above V8Config.pca_min_dims columns,
                    median imputer for the v7 blocks)
  inner OOF         stratified V8Config.inner_folds-fold split of T_k
                    (seed + k): each base model is fit on the inner train
                    part and gives logit P(SAD) on the held-out part
  meta model        LogisticRegression(L2, C = meta_C, balanced), not tuned,
                    fit on the out-of-fold logits of T_k
  test              base models refit on all of T_k -> test logits -> meta
                    -> P(SAD); SAD when P(SAD) >= AggregateConfig.threshold
Inner folds (stacking and C choice) are stratified on the true labels, also
inside permutation draws.

Rows: stack_v8/all7+mb (THE headline), stack_v8/all7, lr_v8/emb_concat+mb,
stack_v8/emb3+mb. Only the headline gets a permutation test (labels
shuffled within T_k with permutation_seed(seed, draw, fold), middle band
included, test labels true) and paired macro-F1 differences.

    python -m src.analysis.run_v8 --step snapshot
    python -m src.analysis.run_v8 --step preflight
    python -m src.analysis.run_v8 --step fit [--n-jobs -1]
    python -m src.analysis.run_v8 --step evaluate
    python -m src.analysis.run_v8 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v8 --step report
    python -m src.analysis.run_v8 --step compare

Outputs (v8 paths only): results/stacking_v8/primary/ (run_config.json,
predictions.csv, meta_weights.csv, metrics.csv, per_fold.csv,
confusion.csv, paired.csv, permutation/<row>.npy, permutation.csv);
results/final/EXPLORATORY_v8.txt and fig_v8_rows.png;
<output_root>/logs/v8_<step>_<UTC>.log; <output_root>/v8_checksums_before.txt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from scripts import hash_tree
from src.analysis import run_v7 as v7
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import labels_csv_path
from src.features import drawing_proj_v7, writing_graph_v7
from src.features.embeddings import FAMILIES
from src.training import evaluator
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training.run_baselines import PRED_COLUMNS, _participant_means, _rows, fit_lr
from src.training.splits import assert_no_leakage, fold_ids
from src.utils.config import config
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic

STEPS = ("snapshot", "preflight", "fit", "evaluate", "permutation", "report", "compare")
EMBEDDING_BLOCKS = {f"emb_{f}": f for f in FAMILIES}
SAD = "SAD"
EXECUTION_KEYS = ("permutation_chunk",)
NO_REFERENCE = "reference not found"
REFERENCE_SOURCES = {**v3.REFERENCE_SOURCES, "lr_v7": "drawing_v7"}
REPORT_HEADER = (
    "EXPLORATORY, POST HOC (Deviation 10). Not part of the primary claim; the "
    "primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). One pre-declared "
    "headline (stack_v8/all7+mb); the other three rows are descriptive."
)
READING = (
    "How to read it (plan section 6, written before any v8 result):",
    "  headline above 0.578 and p < 0.05: best exploratory result of the study;",
    "    the three isolating rows say which change helped. v1 stays primary.",
    "  headline about 0.57-0.58: stacking and extra training data did not move",
    "    the ceiling; same conclusion as v7, from the strongest setup tried.",
    "  headline below 0.57: the extra blocks or borderline labels hurt.",
    "  Always quote accuracy with the majority baseline and balanced accuracy.",
)
LIMITATIONS = (
    "Limitations. v8 is post hoc (Deviation 10), decided after v1-v7 results "
    "were known, although Deviation 9 had named v7 the last version; it is the "
    "eighth model version on the same respondents. Only the headline is a "
    "test; the three other rows and the meta-model weights are descriptive. "
    "Middle-band labels sit close to the cutoff and may be noisier. The label "
    "is a concurrent self-report, not a diagnosis."
)
SERIES, REFERENCE, MUTED = "#2a78d6", "#898781", "#898781"


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    v8 = cfg.stacking_v8
    return cfg.paths.results_dir / v8.output_subdir / v8.analysis


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.stacking_v8.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.stacking_v8.log_subdir
        / f"v8_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v8 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    v8 = cfg.stacking_v8
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / v8.report_name),
        rel(final_dir(cfg) / v8.figure_rows),
    ]


def reference_path(model: str, cfg=config) -> Path:
    source = REFERENCE_SOURCES[model]
    return cfg.paths.results_dir / source / cfg.stacking_v8.analysis / "predictions.csv"


def row_name(model: str, fs: str) -> str:
    return f"{model}__{fs}"


# ---------------------------------------------------------------- config


def row_label(fs: str, middle: bool, cfg=config) -> str:
    return fs + (cfg.stacking_v8.middle_band_suffix if middle else "")


def v8_rows(cfg=config) -> list:
    """[(model, feature_set label, base feature set, middle band)], report order."""
    return [(m, row_label(fs, mb, cfg), fs, mb) for m, fs, mb in cfg.stacking_v8.rows]


def check_config(cfg=config) -> None:
    v8 = cfg.stacking_v8
    known = set(EMBEDDING_BLOCKS) | {"handcrafted", *v7.TRAIT_BLOCKS}
    if set(v8.blocks) - known:
        raise ValueError(f"unknown v8 blocks {sorted(set(v8.blocks) - known)}")
    if set(v8.impute_blocks) - set(v8.blocks):
        raise ValueError("impute_blocks must be v8 blocks")
    names = [name for name, _ in v8.feature_sets]
    if len(set(names)) != len(names):
        raise ValueError("V8Config.feature_sets names must be unique")
    sets = dict(v8.feature_sets)
    for name, blocks in v8.feature_sets:
        if not blocks or set(blocks) - set(v8.blocks):
            raise ValueError(f"feature set {name}: blocks must be v8 blocks")
    labels = []
    for model, fs, mb in v8.rows:
        if model not in (v8.stack_model, v8.single_model):
            raise ValueError(f"row model {model!r} is not stack_v8 or lr_v8")
        if fs not in sets:
            raise ValueError(f"row feature set {fs!r} is not defined")
        if model == v8.stack_model and len(sets[fs]) < 2:
            raise ValueError(f"{model}/{fs}: stacking needs at least two blocks")
        labels.append((model, row_label(fs, mb, cfg)))
    if len(set(labels)) != len(labels):
        raise ValueError("V8Config.rows must be unique")
    if tuple(v8.headline) not in labels:
        raise ValueError(f"headline {v8.headline} is not a v8 row")
    for model, _ in v8.paired_references:
        if model not in REFERENCE_SOURCES:
            raise ValueError(f"no source for reference model {model!r}")
    if v8.meta_C <= 0:
        raise ValueError("meta_C must be > 0")
    if v8.meta_l1_ratio != 0.0:
        raise ValueError("meta_l1_ratio must be 0.0 (L2, Deviation 10)")
    if v8.inner_folds < 2:
        raise ValueError("inner_folds must be >= 2")
    if v8.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V8Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if v8.seed != cfg.training.seed:
        raise ValueError("V8Config.seed must equal TrainingConfig.seed")
    if v8.inner_folds != cfg.baselines.inner_cv:
        raise ValueError("V8Config.inner_folds must equal BaselineConfig.inner_cv")
    if v8.pca_min_dims != cfg.drawing_v7.pca_min_dims:
        raise ValueError("V8Config.pca_min_dims must equal V7Config.pca_min_dims")
    if v8.n_permutations < 1 or v8.permutation_chunk < 1:
        raise ValueError("n_permutations and permutation_chunk must be >= 1")


# ---------------------------------------------------------------- inputs


def input_paths(block: str, cfg=config) -> list:
    if block in EMBEDDING_BLOCKS:
        out = cfg.paths.results_dir / cfg.embedding.output_subdir
        return [out / f"resnet18_{EMBEDDING_BLOCKS[block]}.npz"]
    return [v7.input_path(block, cfg)]


def read_block(block: str, cfg=config) -> pd.DataFrame:
    """One cached block, all respondents, columns prefixed '<block>__'."""
    if block in EMBEDDING_BLOCKS:
        path = input_paths(block, cfg)[0]
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run src.features.embeddings")
        table = _participant_means(path)
        table.index = table.index.astype(str)
        return table.add_prefix(f"{block}__")
    return v7._read_block(block, cfg)


def load_tables(ids, cfg=config) -> dict:
    """{block: respondents (ids, in order) x features}; checks rows and values."""
    tables = {}
    for block in cfg.stacking_v8.blocks:
        table = read_block(block, cfg)
        missing = sorted(set(ids) - set(table.index))
        if missing:
            raise ValueError(
                f"{block}: no row for {len(missing)} respondents, e.g. {missing[:5]}"
            )
        table = table.loc[list(ids)]
        if block not in cfg.stacking_v8.impute_blocks and table.isna().any().any():
            raise ValueError(f"{block}: NaN values")
        if np.isinf(table.to_numpy(dtype=float)).any():
            raise ValueError(f"{block}: infinite values")
        tables[block] = table
    return tables


def feature_table(fs: str, tables: dict, cfg=config) -> pd.DataFrame:
    """Concatenated blocks of a feature set (lr_v8 rows only)."""
    return pd.concat(
        [tables[b] for b in dict(cfg.stacking_v8.feature_sets)[fs]], axis=1
    )


def all_ids(ctx) -> list:
    return sorted(set(ctx.primary) | ctx.middle())


def _file_hashes(cfg=config) -> dict:
    out = {}
    for block in cfg.stacking_v8.blocks:
        for p in input_paths(block, cfg):
            out[p.name] = v3._sha256(p) if p.is_file() else None
    for model, _ in cfg.stacking_v8.paired_references:
        p = reference_path(model, cfg)
        out[f"{REFERENCE_SOURCES[model]}/predictions.csv"] = (
            v3._sha256(p) if p.is_file() else None
        )
    return out


def settings(cfg=config) -> dict:
    v8 = asdict(cfg.stacking_v8)
    for key in EXECUTION_KEYS:
        v8.pop(key)
    return json.loads(
        json.dumps(
            {
                "stacking_v8": v8,
                "baselines": asdict(cfg.baselines),
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "threshold": cfg.aggregate.threshold,
                "logit_eps": cfg.aggregate.logit_eps,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
                "inputs_sha256": _file_hashes(cfg),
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
                f"{path} records different settings ({changed}); v8 runs once "
                "(Deviation 10, R12). Log an addendum under Deviation 10 before "
                "any rerun; never delete the existing v8 outputs."
            )
        return
    v3._write_json(want, path)


# ---------------------------------------------------------------- references


def reference_rows(model: str, fs: str, cfg=config) -> pd.DataFrame | None:
    """Primary-set rows of a v1/v7 reference (middle band dropped, read only)."""
    path = reference_path(model, cfg)
    if not path.is_file():
        return None
    analysis = cfg.stacking_v8.analysis
    frame = evaluator.analysis_frame(
        evaluator.validate(
            pd.read_csv(path, dtype={"participant_id": str}), analysis, str(path), cfg
        ),
        analysis,
    )
    rows = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
    return None if rows.empty else rows


# ---------------------------------------------------------------- folds


@dataclass
class FoldSet:
    fold: int
    train: list  # T_k: primary (+ middle band) outer-train respondents
    test: list  # fold k's primary respondents
    n_middle_train: int


def fold_set(fold: int, ctx, middle: bool) -> FoldSet:
    """T_k and the test set of outer fold k. The middle band is training only."""
    train, test = fold_ids(ctx.folds, fold, ctx.primary)
    band = sorted(ctx.middle())
    mid_train, mid_test = fold_ids(ctx.folds, fold, band) if band else ([], [])
    assert_no_leakage(train, test, mid_train, mid_test)
    if set(test) & ctx.middle():
        raise ValueError(f"fold {fold}: middle-band respondent in a test set")
    if middle:
        return FoldSet(fold, sorted(train + mid_train), list(test), len(mid_train))
    return FoldSet(fold, list(train), list(test), 0)


# ---------------------------------------------------------------- models


def _logit(prob: np.ndarray, cfg=config) -> np.ndarray:
    eps = cfg.aggregate.logit_eps
    p = np.clip(np.asarray(prob, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def base_fit(block: str, X: pd.DataFrame, ids, y, strata, fold: int, cfg=config):
    """run_baselines.fit_lr on one block; inner C folds stratified on strata."""
    v8 = cfg.stacking_v8
    return fit_lr(
        X.loc[list(ids)],
        np.asarray(y),
        cfg,
        pca=X.shape[1] > v8.pca_min_dims,
        seed=cfg.training.seed + fold,
        impute=v8.imputation if block in v8.impute_blocks else None,
        cv_labels=np.asarray(strata),
    )


def prob_sad(pipe, X) -> np.ndarray:
    col = list(pipe.classes_).index(1)
    return pipe.predict_proba(np.asarray(X, dtype=float))[:, col]


def meta_model(cfg=config) -> LogisticRegression:
    v8 = cfg.stacking_v8
    return LogisticRegression(
        C=v8.meta_C,
        l1_ratio=v8.meta_l1_ratio,
        class_weight=v8.meta_class_weight,
        max_iter=cfg.baselines.max_iter,
    )


def inner_splits(strata: np.ndarray, fold: int, cfg=config) -> list:
    n_inner = min(
        cfg.stacking_v8.inner_folds, int(np.bincount(strata, minlength=2).min())
    )
    if n_inner < 2:
        raise ValueError("each class needs >= 2 training respondents for stacking")
    cv = StratifiedKFold(
        n_splits=n_inner, shuffle=True, random_state=cfg.training.seed + fold
    )
    return list(cv.split(np.zeros((len(strata), 1)), strata))


def oof_logits(tables: dict, blocks, train, y, strata, fold: int, cfg=config):
    """(n_train, n_blocks) inner out-of-fold logit P(SAD) of every base model."""
    train = np.asarray(train)
    out = np.full((len(train), len(blocks)), np.nan)
    for tr, va in inner_splits(strata, fold, cfg):
        for j, block in enumerate(blocks):
            X = tables[block]
            pipe = base_fit(block, X, train[tr], y[tr], strata[tr], fold, cfg)
            out[va, j] = _logit(prob_sad(pipe, X.loc[train[va]]), cfg)
    if np.isnan(out).any():
        raise RuntimeError("inner out-of-fold logits incomplete")
    return out


def stack_fold(tables: dict, blocks, train, test, y, strata, fold: int, cfg=config):
    """P(SAD) of the test respondents and the fitted meta model.

    y: training labels (1 = SAD; shuffled in permutation draws); strata:
    true training labels, used only to stratify inner folds. No test
    respondent reaches a base model, the meta model or the C choice.
    The meta model carries oof_sd_, the SD of each block's OOF logits, so
    the report can show weight x SD (base models with a small C give
    compressed logits, which makes raw weights hard to compare).
    """
    y = np.asarray(y, dtype=int)
    strata = np.asarray(strata, dtype=int)
    assert_no_leakage(train, test)
    Z = oof_logits(tables, blocks, train, y, strata, fold, cfg)
    meta = meta_model(cfg).fit(Z, y)
    meta.oof_sd_ = Z.std(axis=0)  # descriptive only: weight x SD per block
    Z_test = np.column_stack(
        [
            _logit(
                prob_sad(
                    base_fit(b, tables[b], train, y, strata, fold, cfg),
                    tables[b].loc[list(test)],
                ),
                cfg,
            )
            for b in blocks
        ]
    )
    return prob_sad(meta, Z_test), meta


def single_fold(X: pd.DataFrame, train, test, y, strata, fold: int, cfg=config):
    """lr_v8: one fit_lr on a concatenated feature set (PCA above the limit)."""
    pipe = base_fit("concat", X, train, y, strata, fold, cfg)
    return prob_sad(pipe, X.loc[list(test)])


def row_probs(model, fs, fset: FoldSet, tables, y, strata, cfg=config) -> tuple:
    """(P(SAD) of fset.test, meta model or None) for one row in one fold."""
    v8 = cfg.stacking_v8
    blocks = dict(v8.feature_sets)[fs]
    if model == v8.stack_model:
        return stack_fold(
            tables, blocks, fset.train, fset.test, y, strata, fset.fold, cfg
        )
    X = feature_table(fs, tables, cfg)
    return single_fold(X, fset.train, fset.test, y, strata, fset.fold, cfg), None


# ---------------------------------------------------------------- steps


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v8")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


def preflight(cfg=config) -> dict:
    """Check every v8 input before anything is fit; print and return a summary."""
    require_frozen_or_synthetic(cfg, "run_v8")
    check_config(cfg)
    v8 = cfg.stacking_v8
    hashes = v3._check_hashes(cfg)
    ctx = v5.context(cfg)
    middle = ctx.middle()
    if set(ctx.primary) & middle:
        raise ValueError("primary set overlaps the middle band")
    sad = ctx.is_sad(ctx.primary, cfg)
    n, n_sad = len(ctx.primary), int(sad.sum())
    n_happy = n - n_sad
    majority = max(n_sad, n_happy) / n
    mid_sad = int(ctx.is_sad(sorted(middle), cfg).sum()) if middle else 0
    synthetic = is_synthetic_root(cfg.paths.data_root)
    if not synthetic:
        want = (v8.expected_n_primary, v8.expected_n_happy, v8.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != v8.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{v8.expected_majority} (plan R8'). Stop."
            )
        if len(middle) != v8.expected_n_middle:
            raise RuntimeError(
                f"middle band n = {len(middle)}, expected {v8.expected_n_middle}"
            )
    folds = []
    tests = []
    for fold in range(cfg.cv.n_splits):
        with_mb, without = fold_set(fold, ctx, True), fold_set(fold, ctx, False)
        if with_mb.test != without.test:
            raise ValueError(f"fold {fold}: test set depends on the middle band")
        if with_mb.test != v7.fold_sets(fold, ctx)[1]:
            raise ValueError(f"fold {fold}: test set differs from v7's")
        tests += with_mb.test
        folds.append(
            {
                "fold": fold,
                "n_test": len(with_mb.test),
                "n_train_primary": len(without.train),
                "n_train_with_middle": len(with_mb.train),
            }
        )
    if sorted(tests) != sorted(ctx.primary) or len(tests) != len(set(tests)):
        raise ValueError("test sets do not partition the primary set")
    tables = load_tables(all_ids(ctx), cfg)
    dims = {b: int(t.shape[1]) for b, t in tables.items()}
    for block, want in (
        ("drawing_proj", 4 * len(drawing_proj_v7.FEATURES)),
        ("writing_graph", len(writing_graph_v7.columns())),
    ):
        if block in dims and dims[block] != want:
            raise ValueError(f"{block}: {dims[block]} columns, expected {want}")
    nan_counts = {
        b: int(tables[b].isna().sum().sum()) for b in v8.impute_blocks if b in tables
    }
    references = {}
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    for model, fs in v8.paired_references:
        rows = reference_rows(model, fs, cfg)
        if rows is None:
            raise FileNotFoundError(f"reference {model}/{fs} not found")
        if set(rows["participant_id"]) != set(ctx.primary):
            raise ValueError(f"{model}/{fs}: respondents differ from the primary set")
        if (
            rows["fold"].to_numpy() != fold_of.loc[rows["participant_id"]].to_numpy()
        ).any():
            raise ValueError(f"{model}/{fs}: folds differ from folds.csv")
        references["/".join((model, fs))] = len(rows)
    summary = {
        "analysis": v8.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_primary": n,
        "n_happy": n_happy,
        "n_sad": n_sad,
        "majority": round(majority, 4),
        "n_middle_band_training_only": len(middle),
        "middle_band_sad": mid_sad,
        "middle_band_in_any_test_set": False,
        "test_sets_equal_v7": True,
        "folds": folds,
        "block_dims": dims,
        "nan_values_imputed": nan_counts,
        "pca_blocks": [b for b, d in dims.items() if d > v8.pca_min_dims],
        "references": references,
        "rows": ["/".join(r[:2]) for r in v8_rows(cfg)],
        "headline": "/".join(v8.headline),
        "n_permutations": v8.n_permutations,
    }
    print(json.dumps(summary, indent=2))
    return summary


def _pred_rows(model, fs, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    return _rows(
        cfg.stacking_v8.analysis, model, fs, fold, list(ids), labels, prob, ctx.middle()
    )[list(PRED_COLUMNS)]


def _fit_one(model, label, fs, mb, fold, ctx, tables, cfg=config) -> tuple:
    began = time.perf_counter()
    fset = fold_set(fold, ctx, mb)
    y = ctx.is_sad(fset.train, cfg).astype(int)
    prob, meta = row_probs(model, fs, fset, tables, y, y, cfg)
    weights = []
    if meta is not None:
        blocks = dict(cfg.stacking_v8.feature_sets)[fs]
        sign = 1.0 if list(meta.classes_).index(1) == 1 else -1.0
        weights = [
            {
                "model": model,
                "feature_set": label,
                "fold": fold,
                "block": b,
                "weight": float(sign * w),
                "oof_logit_sd": float(sd),
                "contribution": float(sign * w * sd),
                "intercept": float(sign * meta.intercept_[0]),
            }
            for b, w, sd in zip(blocks, meta.coef_[0], meta.oof_sd_)
        ]
    info = {
        "model": model,
        "feature_set": label,
        "fold": fold,
        "n_train": len(fset.train),
        "n_middle_train": fset.n_middle_train,
        "seconds": round(time.perf_counter() - began, 1),
    }
    return _pred_rows(model, label, fold, fset.test, prob, ctx, cfg), weights, info


def _sorted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["model", "feature_set", "fold", "participant_id"], kind="mergesort"
    ).reset_index(drop=True)


def step_fit(cfg=config, n_jobs: int = 1) -> Path:
    """predictions.csv for the four rows, meta_weights.csv. No metric printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    tables = load_tables(all_ids(ctx), cfg)
    jobs = [
        (model, label, fs, mb, fold)
        for model, label, fs, mb in v8_rows(cfg)
        for fold in range(cfg.cv.n_splits)
    ]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one)(*job, ctx, tables, cfg) for job in jobs
    )
    for _, _, info in results:
        print(
            f"fit {info['model']}/{info['feature_set']} fold {info['fold']}: "
            f"{info['n_train']} training respondents ({info['n_middle_train']} "
            f"middle band), {info['seconds']} s",
            flush=True,
        )
    preds = _sorted_rows(pd.concat([r[0] for r in results], ignore_index=True))
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    weights = pd.DataFrame([w for r in results for w in r[1]])
    v3.write_part(weights, out / cfg.stacking_v8.meta_weights_file)
    v3.write_part(pd.DataFrame([r[2] for r in results]), out / "fit_log.csv")
    evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.stacking_v8.analysis,
        str(path),
        cfg,
    )
    if preds["in_middle_band"].any():
        raise RuntimeError("a middle-band respondent was predicted as a test case")
    print(f"fit: {len(v8_rows(cfg))} rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.stacking_v8.analysis,
        str(path),
        cfg,
    )


def _paired(result, key_a: tuple, key_b: tuple, cfg=config) -> dict:
    analysis = cfg.stacking_v8.analysis
    row = {
        "model": "/".join(key_a),
        "reference": "/".join(key_b),
        "delta_macro_f1": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "note": "",
    }
    a = result.groups.get((analysis, *key_a))
    b = result.groups.get((analysis, *key_b))
    if a is None:
        raise ValueError(f"v8 row {row['model']} was not evaluated")
    if b is None:
        row["note"] = NO_REFERENCE
        return row
    row["delta_macro_f1"], row["ci_low"], row["ci_high"] = evaluator.paired_diff_ci(
        a, b, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
    )
    return row


def _references(cfg=config) -> list:
    return [
        r
        for m, fs in cfg.stacking_v8.paired_references
        if (r := reference_rows(m, fs, cfg)) is not None
    ]


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion and paired CSVs; no metric printed."""
    out = _start(cfg)
    v8 = cfg.stacking_v8
    preds = evaluator.analysis_frame(read_predictions(cfg), v8.analysis)
    result = evaluator.evaluate(
        pd.concat([preds, *_references(cfg)], ignore_index=True), cfg
    )
    models = {r[0] for r in v8_rows(cfg)}
    written = []
    for name, table in (
        ("metrics.csv", result.comparison),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table[table["model"].isin(models)].to_csv(path, index=False)
        written.append(path)
    paired = [
        _paired(result, tuple(v8.headline), tuple(r), cfg) for r in v8.paired_references
    ]
    path = out / "paired.csv"
    pd.DataFrame(paired).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _scores(y_true: np.ndarray, prob: np.ndarray, cfg=config) -> tuple:
    return v7._scores(y_true, prob, cfg)


def headline_spec(cfg=config) -> tuple:
    """(model, base feature set, middle band) of the headline row."""
    for model, label, fs, mb in v8_rows(cfg):
        if (model, label) == tuple(cfg.stacking_v8.headline):
            return model, fs, mb
    raise ValueError("headline is not a v8 row")


def _plan(ctx, cfg=config) -> list:
    """[(FoldSet, true training labels, true test labels)] of the headline."""
    _, _, mb = headline_spec(cfg)
    plan = []
    for fold in range(cfg.cv.n_splits):
        fset = fold_set(fold, ctx, mb)
        plan.append(
            (
                fset,
                ctx.is_sad(fset.train, cfg).astype(int),
                ctx.is_sad(fset.test, cfg).astype(int),
            )
        )
    return plan


def shuffled_labels(y_train: np.ndarray, perm: int, fold: int, cfg=config):
    """Training labels of one draw: a permutation of all T_k labels (middle
    band included), seeded by permutation_seed(seed, perm, fold)."""
    rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
    return np.asarray(y_train)[rng.permutation(len(y_train))]


def null_probs(perm: int, tables: dict, plan: list, cfg=config) -> list:
    """Headline test P(SAD) per fold with shuffled training labels."""
    model, fs, _ = headline_spec(cfg)
    out = []
    for fset, y_train, _ in plan:
        shuffled = shuffled_labels(y_train, perm, fset.fold, cfg)
        prob, _ = row_probs(model, fs, fset, tables, shuffled, y_train, cfg)
        out.append(prob)
    return out


def null_draw(perm: int, tables: dict, plan: list, cfg=config) -> tuple:
    """(macro-F1, accuracy) of one draw; test labels true."""
    probs = null_probs(perm, tables, plan, cfg)
    truth = np.concatenate([y_test for _, _, y_test in plan]).astype(bool)
    return _scores(truth, np.concatenate(probs), cfg)


def chunk_path(row: str, start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / row / f"draws_{start:05d}.npy"


def null_path(row: str, cfg=config) -> Path:
    return permutation_dir(cfg) / f"{row}.npy"


def null_distribution(ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy of the headline; chunked,
    resumable (a rerun skips every saved chunk)."""
    v8 = cfg.stacking_v8
    row = row_name(*v8.headline)
    final = null_path(row, cfg)
    n = v8.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    tables = load_tables(all_ids(ctx), cfg)
    plan = _plan(ctx, cfg)
    step = v8.permutation_chunk
    for start in range(0, n, step):
        path = chunk_path(row, start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, tables, plan, cfg) for k in draws
        )
        v7._save_npy(np.asarray(values, dtype=float), path)
        print(
            f"{row}: draws {start}-{draws[-1]} of {n} in "
            f"{time.perf_counter() - began:.1f} s",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(row, s, cfg)) for s in range(0, n, step)])
    v7._save_npy(null, final)
    return null


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    """Null distribution of the headline only; p for macro-F1 and accuracy."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    v8 = cfg.stacking_v8
    model, fs = v8.headline
    preds = read_predictions(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == fs)]
    obs_f1, obs_acc = _scores(
        (part["label"] == SAD).to_numpy(), part["prob_sad"].to_numpy(), cfg
    )
    null = null_distribution(ctx, cfg, n_jobs)
    row = {
        "row": f"{model}/{fs}",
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
    path = out / "permutation.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    print(f"Written: {path}")
    return path


# ---------------------------------------------------------------- report


def weight_summary(weights: pd.DataFrame, cfg=config) -> pd.DataFrame:
    """Mean meta-model weight per row and block, with the number of folds in
    which the weight is positive (descriptive)."""
    if weights.empty:
        return weights
    groups = weights.groupby(["model", "feature_set", "block"], sort=False)
    out = groups["weight"].agg(
        mean_weight="mean",
        sd_weight="std",
        n_positive=lambda w: int((w > 0).sum()),
        n_folds="size",
    )
    out["mean_contribution"] = groups["contribution"].mean()
    return out.reset_index()


def plot_rows(metrics: pd.DataFrame, refs: pd.DataFrame, path: Path, cfg=config):
    """Forest plot: macro-F1 [95% CI] of the four v8 rows and the references."""
    by_key = metrics.set_index(["model", "feature_set"])
    keys = [(m, fs) for m, fs, _, _ in v8_rows(cfg) if (m, fs) in by_key.index]
    ref_keys = [k for k in refs.index if k not in keys]
    labels, ys, n = [], [], len(keys) + len(ref_keys)
    fig, ax = plt.subplots(figsize=(7.2, 0.4 * n + 1.4))
    for i, key in enumerate(keys + ref_keys):
        r = by_key.loc[key] if key in by_key.index else refs.loc[key]
        y = n - 1 - i
        is_ref = key in ref_keys
        head = key == tuple(cfg.stacking_v8.headline)
        color = REFERENCE if is_ref else SERIES
        ax.plot(
            [r["macro_f1_ci_low"], r["macro_f1_ci_high"]],
            [y, y],
            color=color,
            linewidth=2,
            solid_capstyle="round",
        )
        ax.plot(
            r["macro_f1"],
            y,
            marker="D" if head else "o",
            markersize=8 if head else 6,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        name = "/".join(key) + (" (reference)" if is_ref else "")
        labels.append(name + ("  HEADLINE" if head else ""))
        ys.append(y)
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.set_yticks(ys, labels)
    ax.set_xlabel("participant macro-F1 [95% bootstrap CI], primary set")
    ax.set_title("v8 rows (exploratory; only the headline is a test)", fontsize=10)
    v7._style(ax)
    evaluator._save(fig, path, cfg)


def step_report(cfg=config) -> Path:
    """EXPLORATORY_v8.txt and fig_v8_rows.png."""
    out = _start(cfg)
    v8 = cfg.stacking_v8
    ctx = v5.context(cfg)
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv")
    weights_path = out / v8.meta_weights_file
    weights = pd.read_csv(weights_path) if weights_path.is_file() else pd.DataFrame()
    fit_log_path = out / "fit_log.csv"
    fit_log = pd.read_csv(fit_log_path) if fit_log_path.is_file() else pd.DataFrame()
    perm_path = out / "permutation.csv"
    perm = pd.read_csv(perm_path) if perm_path.is_file() else None
    by_key = metrics.set_index(["model", "feature_set"])
    head = tuple(v8.headline)
    h = by_key.loc[head]
    sad = ctx.is_sad(ctx.primary, cfg)
    middle = sorted(ctx.middle())
    mid_sad = int(ctx.is_sad(middle, cfg).sum()) if middle else 0

    lines = [
        "EMHA v8 -- block stacking + middle-band training data",
        REPORT_HEADER,
        "",
        "1. Data",
        f"  test respondents: primary set {len(ctx.primary)} (HAPPY "
        f"{int((~sad).sum())}, SAD {int(sad.sum())}), the same folds as v1-v7",
        f"  middle band {len(middle)} (HAPPY {len(middle) - mid_sad}, SAD "
        f"{mid_sad}): training folds of the +mb rows only, never tested",
        "  blocks: " + ", ".join(v8.blocks),
    ]
    if len(fit_log):
        head_log = fit_log[
            (fit_log["model"] == head[0]) & (fit_log["feature_set"] == head[1])
        ]
        lines.append(
            "  headline training respondents per fold: "
            + ", ".join(
                f"{int(r['n_train'])} ({int(r['n_middle_train'])} mb)"
                for _, r in head_log.iterrows()
            )
        )
    lines += [
        "",
        f"2. Pre-declared headline: {'/'.join(head)} (primary set)",
        f"  n = {int(h['n_participants'])} (SAD {int(h['n_sad'])}, HAPPY "
        f"{int(h['n_happy'])})",
        f"  {v5._metric_line(h)}",
    ]
    if perm is not None:
        r = perm.set_index("row").loc["/".join(head)]
        lines += [
            f"  permutation test (N = {int(r['n'])}, seed {int(r['seed'])}):",
            f"    macro-F1  p = {r['p_macro_f1']:.4f} (null mean "
            f"{r['null_mean_macro_f1']:.3f})",
            f"    accuracy  p = {r['p_accuracy']:.4f} (null mean "
            f"{r['null_mean_accuracy']:.3f})",
        ]
    else:
        lines.append("  permutation test: not run yet (--step permutation)")
    lines.append("  paired macro-F1 difference, headline - reference [CI]:")
    for _, r in paired.iterrows():
        lines.append(f"    vs {r['reference']:<28} {v5._paired_text(r)}")
    lines.append("  per fold (macro-F1 / accuracy / majority):")
    pf = per_fold[(per_fold["model"] == head[0]) & (per_fold["feature_set"] == head[1])]
    for _, r in pf.iterrows():
        lines.append(
            f"    fold {int(r['fold'])}: n {int(r['n_participants'])}, "
            f"{r['macro_f1']:.3f} / {r['accuracy']:.3f} / {r['majority_baseline']:.3f}"
        )
    c = confusion[
        (confusion["model"] == head[0]) & (confusion["feature_set"] == head[1])
    ]
    if len(c):
        c = c.iloc[0]
        lines.append(
            f"  confusion (SAD positive): TP {c['tp']}, FN {c['fn']}, "
            f"FP {c['fp']}, TN {c['tn']}"
        )
    lines += ["", "3. All four v8 rows, primary set (descriptive except the headline)"]
    what = {
        (v8.stack_model, "all7"): "stacking, all 7 blocks",
        (v8.single_model, "emb_concat"): "v1 lr_embeddings/concat setup",
        (v8.stack_model, "emb3"): "stacking, 3 embedding blocks",
    }
    for model, label, fs, mb in v8_rows(cfg):
        note = what.get((model, fs), "") + (
            ", + middle band" if mb else ", primary only"
        )
        if (model, label) in by_key.index:
            lines.append(f"  {model}/{label} ({note.strip(', ')}):")
            lines.append(f"    {v5._metric_line(by_key.loc[(model, label)])}")
        else:
            lines.append(f"  {model}/{label}: not evaluated")
    lines += [
        "",
        "4. Meta-model weights per block, descriptive (positive = towards SAD;",
        "   mean over folds; folds with a positive weight; weight x SD of the",
        "   block's OOF logits, which is comparable across blocks)",
    ]
    summary = weight_summary(weights, cfg)
    for (model, fs), part in (
        summary.groupby(["model", "feature_set"], sort=False) if len(summary) else []
    ):
        lines.append(f"  {model}/{fs}:")
        for _, r in part.iterrows():
            lines.append(
                f"    {r['block']:<14} weight {r['mean_weight']:+.3f} (SD "
                f"{r['sd_weight']:.3f}; positive in {int(r['n_positive'])}/"
                f"{int(r['n_folds'])} folds); weight x SD "
                f"{r['mean_contribution']:+.3f}"
            )
    lines += ["", "5. " + READING[0], *READING[1:], "", "6. " + LIMITATIONS]
    path = final_dir(cfg) / v8.report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    refs = metrics.iloc[0:0]
    ref_frames = _references(cfg)
    if ref_frames:
        refs = evaluator.evaluate(pd.concat(ref_frames, ignore_index=True), cfg)
        refs = refs.comparison[refs.comparison["analysis"] == v8.analysis]
    figure = final_dir(cfg) / v8.figure_rows
    plot_rows(metrics, refs.set_index(["model", "feature_set"]), figure, cfg)
    for p in (path, figure):
        print(f"Written: {p}")
    return path


# ---------------------------------------------------------------- snapshot / compare


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.stacking_v8.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v8 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
        f"tops: {' '.join(tops)}\nutc: {stamp}\nfiles: {len(rows)}"
    )
    hash_tree.write(rows, path, header)
    print(f"wrote {len(rows)} checksums to {path}")
    return path


def step_compare(cfg=config) -> dict:
    path = snapshot_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step snapshot first")
    diff = hash_tree.compare(
        Path(cfg.paths.output_root),
        path,
        list(cfg.stacking_v8.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError("compare FAILED: v8 changed or added files outside v8 paths")
    print("OK")
    return diff


# ---------------------------------------------------------------- CLI


def run_step(step: str, cfg=config, n_jobs: int = 1):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "preflight":
        return preflight(cfg)
    if step == "fit":
        return step_fit(cfg, n_jobs=n_jobs)
    if step == "evaluate":
        return step_evaluate(cfg)
    if step == "permutation":
        return step_permutation(cfg, n_jobs=n_jobs)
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
        tee = v7._Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v8 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
