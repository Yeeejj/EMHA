"""
v7 -- drawing traits + writing traits + within-person contrast. EXPLORATORY,
post hoc (EVALUATION_PROTOCOL.md section 9, Deviation 9). Never part of the
primary claim; the primary model stays CNN-HMM v1 (run_hybrid.py). v1-v6
outputs are only read.

Feature blocks (label-free, one row per participant, computed once):
  drawing_proj   src/features/drawing_proj_v7.py   (B1, 80 columns)
  writing_graph  src/features/writing_graph_v7.py  (B3, 36 columns)
  contrast       src/features/contrast_v7.py       (B2, 4 x word features)
Feature sets: V7Config.feature_sets (theory = B1 + B2 + B3; v7_all adds the
v1 lr_handcrafted/all and lr_embeddings/concat inputs).

Per outer fold (folds.csv, primary set only; the middle band is never used;
assert_no_leakage every fold):
  lr_v7     run_baselines.fit_lr (median imputer in the Pipeline, PCA only
            above V7Config.pca_min_dims columns), binary label
  ridge_v7  median imputer -> v5's StandardScaler -> PCA -> Ridge on
            total_score, alpha by inner CV, balanced 1-D calibrator
  rf_v7     median imputer -> RandomForestClassifier (fixed, untuned)
  fused_v7  fused_weight x lr_v7/v7_all + (1 - fused_weight) x v1
            cnn_hmm_fused/fused out-of-fold P(SAD)
Inner CV folds are stratified on the true labels (also in permutation
draws). A participant is SAD when P(SAD) >= AggregateConfig.threshold.

Headline (pre-declared, only one): lr_v7/v7_all, macro-F1 on the primary
set, with a permutation test (n_permutations draws, training labels
shuffled with permutation_seed(seed, draw, fold), test labels true).
lr_v7 on drawing_proj, writing_graph and contrast get descriptive
permutation tests with Benjamini-Hochberg q. Everything else is descriptive.

    python -m src.analysis.run_v7 --step snapshot
    python -m src.analysis.run_v7 --step features [--n-jobs -1] [--force]
    python -m src.analysis.run_v7 --step preflight
    python -m src.analysis.run_v7 --step debug [--n-debug 4]
    python -m src.analysis.run_v7 --step fit
    python -m src.analysis.run_v7 --step evaluate
    python -m src.analysis.run_v7 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v7 --step report
    python -m src.analysis.run_v7 --step compare

Outputs (v7 paths only): results/features/{drawing_proj,writing_graph,
contrast}_v7.csv and v7_nan_log.csv; results/drawing_v7/primary/
(run_config.json, predictions.csv, metrics.csv, per_fold.csv,
confusion.csv, paired.csv, ridge_alpha.csv, coefficients.csv,
group_means.csv, permutation/<row>.npy, permutation.csv);
results/final/EXPLORATORY_v7.txt, fig_v7_rows.png, fig_v7_traits.png;
<output_root>/logs/v7_<step>_<UTC>.log; <output_root>/v7_checksums_before.txt.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from scripts import hash_tree
from src.analysis.permutation import p_value, permutation_seed
from src.data.crop_manifest import ALL_CELLS, DRAWING_CELLS
from src.data.dataloader import labels_csv_path
from src.features import contrast_v7, drawing_proj_v7, ink_v7, writing_graph_v7
from src.features.embeddings import FAMILIES
from src.preprocessing.pipeline import _load_qc_dropped
from src.training import evaluator
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training.run_baselines import PRED_COLUMNS, _participant_means, _rows, fit_lr
from src.training.splits import assert_no_leakage, fold_ids
from src.utils.config import config
from src.utils.paths import read_manifest
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic

STEPS = (
    "snapshot",
    "features",
    "preflight",
    "debug",
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
TRAIT_BLOCKS = ("drawing_proj", "writing_graph", "contrast")
SCORE_COLUMN = "total_score"
SAD, HAPPY = "SAD", "HAPPY"
EXECUTION_KEYS = ("permutation_chunk",)
NO_REFERENCE = "reference not found"
REPORT_HEADER = (
    "EXPLORATORY, POST HOC (Deviation 9). Not part of the primary claim; the "
    "primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). One pre-declared "
    "headline (lr_v7/v7_all); every other row is descriptive."
)
LIMITATIONS = (
    "Limitations. v7 is post hoc (Deviation 9), decided after v1-v6 results "
    "were known; it is the seventh model version on the same participants. "
    "About 256 primary training participants per fold. Only the headline is "
    "a test: with 16 rows, one descriptive row will look best by chance. "
    "Block permutation tests are descriptive (BH q over three). Cohen's d "
    "values are descriptive, computed on the whole primary set, and were "
    "never used to choose a feature. The label is a concurrent self-report, "
    "not a diagnosis."
)
SERIES, REFERENCE, MUTED, GRID = "#2a78d6", "#898781", "#898781", "#e1e0d9"
TRAIT_B3 = "#eb6834"


# ---------------------------------------------------------------- paths


def features_dir(cfg=config) -> Path:
    return cfg.paths.results_dir / cfg.features.output_subdir


def feature_path(block: str, cfg=config) -> Path:
    v7 = cfg.drawing_v7
    name = {
        "drawing_proj": v7.drawing_file,
        "writing_graph": v7.writing_file,
        "contrast": v7.contrast_file,
    }[block]
    return features_dir(cfg) / name


def input_path(block: str, cfg=config) -> Path | list:
    if block in TRAIT_BLOCKS:
        return feature_path(block, cfg)
    if block == "handcrafted":
        return features_dir(cfg) / "handcrafted_participant.csv"
    if block == "resnet18":
        out = cfg.paths.results_dir / cfg.embedding.output_subdir
        return [out / f"resnet18_{f}.npz" for f in FAMILIES]
    raise ValueError(f"unknown v7 block {block!r}")


def output_dir(cfg=config) -> Path:
    v7 = cfg.drawing_v7
    return cfg.paths.results_dir / v7.output_subdir / v7.analysis


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.drawing_v7.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.drawing_v7.log_subdir
        / f"v7_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v7 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    v7 = cfg.drawing_v7
    out = [rel(feature_path(b, cfg)) for b in TRAIT_BLOCKS]
    out.append(rel(features_dir(cfg) / v7.nan_log_file))
    out.append(rel(output_dir(cfg)) + "/")
    out.append(rel(final_dir(cfg) / v7.report_name))
    out.append(rel(final_dir(cfg) / v7.figure_rows))
    out.append(rel(final_dir(cfg) / v7.figure_traits))
    return out


def row_name(model: str, fs: str) -> str:
    return f"{model}__{fs}"


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    v7 = cfg.drawing_v7
    names = [name for name, _ in v7.feature_sets]
    if len(set(names)) != len(names):
        raise ValueError("V7Config.feature_sets names must be unique")
    for name, blocks in v7.feature_sets:
        unknown = set(blocks) - set(v7.blocks)
        if unknown:
            raise ValueError(f"feature set {name}: unknown blocks {sorted(unknown)}")
    if tuple(v7.headline) not in {(m, f) for m in v7.models for f in names}:
        raise ValueError(f"headline {v7.headline} is not a v7 row")
    for model, fs in tuple(v7.block_tests) + tuple(v7.coefficient_rows):
        if model != "lr_v7" or fs not in names:
            raise ValueError(f"{model}/{fs}: tests and coefficients are lr_v7 rows")
    if tuple(v7.fused_inputs[0]) != tuple(v7.headline):
        raise ValueError("fused_v7 must fuse the headline row")
    if not 0.0 <= v7.fused_weight <= 1.0:
        raise ValueError("fused_weight must be in [0, 1]")
    if v7.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V7Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if v7.seed != cfg.training.seed:
        raise ValueError("V7Config.seed must equal TrainingConfig.seed")
    if v7.inner_cv != cfg.baselines.inner_cv:
        raise ValueError("V7Config.inner_cv must equal BaselineConfig.inner_cv")
    if v7.drawing_source not in ("processed", "raw"):
        raise ValueError("drawing_source must be processed or raw")
    if not 0.0 <= v7.baseline_trim < 0.5:
        raise ValueError("baseline_trim must be in [0, 0.5)")
    if v7.frame_band_px < 0 or v7.frame_run_px < 1 or v7.line_smooth_px < 1:
        raise ValueError("frame_band_px >= 0, frame_run_px and line_smooth_px >= 1")
    for key in (
        "line_min_sep_frac",
        "line_prominence_frac",
        "line_valley_frac",
        "baseline_outlier_frac",
    ):
        if not 0.0 < getattr(v7, key) < 1.0:
            raise ValueError(f"{key} must be in (0, 1)")


def v7_rows(cfg=config) -> list:
    """The 16 reported rows, in report order."""
    v7 = cfg.drawing_v7
    rows = [(m, fs) for m in v7.models for fs, _ in v7.feature_sets]
    return rows + [(v7.fused_model, v7.fused_feature_set)]


def tested_rows(cfg=config) -> list:
    v7 = cfg.drawing_v7
    return [tuple(v7.headline)] + [tuple(r) for r in v7.block_tests]


# ---------------------------------------------------------------- features


def _nan_log(block: str, table: pd.DataFrame) -> list:
    data = table.drop(columns="participant_id")
    counts = data.isna().sum()
    return [
        {
            "block": block,
            "kind": "nan_values",
            "column": col,
            "n_nan": int(n),
            "n_rows": len(data),
        }
        for col, n in counts.items()
        if n
    ]


def _blank_crops(block: str, crops: pd.DataFrame, feats) -> list:
    blank = crops[list(feats)].isna().all(axis=1)
    out = []
    for cell, n in crops[blank].groupby("cell").size().items():
        out.append(
            {
                "block": block,
                "kind": "blank_crops",
                "column": cell,
                "n_nan": int(n),
                "n_rows": int((crops["cell"] == cell).sum()),
            }
        )
    return out


def step_features(cfg=config, n_jobs: int = 1, force: bool = False) -> dict:
    """Compute and cache B1, B3 and B2 (label-free); log every NaN."""
    require_frozen_or_synthetic(cfg, "run_v7")
    check_config(cfg)
    if force and (output_dir(cfg) / "predictions.csv").is_file():
        raise RuntimeError(
            "v7 fit has already run; feature code and caches are frozen "
            "(Deviation 9, R6). Log an addendum before any change."
        )
    paths = {b: feature_path(b, cfg) for b in TRAIT_BLOCKS}
    if not force and all(p.is_file() for p in paths.values()):
        for p in paths.values():
            print(f"cached: {p}")
        return paths
    meta = cfg.paths.metadata_dir
    dropped = _load_qc_dropped(meta)
    log = []

    def keep(frame):
        bad = [
            (p, c) in dropped for p, c in zip(frame["participant_id"], frame["cell"])
        ]
        return frame[~np.asarray(bad, dtype=bool)]

    began = time.perf_counter()
    b1_file, _ = drawing_proj_v7.path_column(cfg)
    drawings = keep(read_manifest(meta / b1_file, cfg))
    b1, b1_crops = drawing_proj_v7.build_table(drawings, cfg, n_jobs=n_jobs)
    log += _blank_crops("drawing_proj", b1_crops, drawing_proj_v7.FEATURES)
    print(f"drawing_proj: {len(b1_crops)} crops, {time.perf_counter() - began:.1f} s")

    began = time.perf_counter()
    raw = keep(read_manifest(meta / "crop_manifest.csv", cfg))
    b3, b3_crops = writing_graph_v7.build_table(raw, cfg, n_jobs=n_jobs)
    log += _blank_crops("writing_graph", b3_crops, writing_graph_v7.FEATURES)
    print(f"writing_graph: {len(b3_crops)} crops, {time.perf_counter() - began:.1f} s")

    crop_path = features_dir(cfg) / v3.HANDCRAFTED_CROP
    if not crop_path.is_file():
        raise FileNotFoundError(f"{crop_path} not found; run src.features.handcrafted")
    b2 = contrast_v7.build_table(
        pd.read_csv(crop_path, dtype={"participant_id": str}), ALL_CELLS
    )
    for block, table in (("drawing_proj", b1), ("writing_graph", b3), ("contrast", b2)):
        log += _nan_log(block, table)
        v3.write_part(table, paths[block])
        print(f"Written: {paths[block]} ({len(table)} x {table.shape[1] - 1})")
    nan_log = pd.DataFrame(log, columns=["block", "kind", "column", "n_nan", "n_rows"])
    v3.write_part(nan_log, features_dir(cfg) / cfg.drawing_v7.nan_log_file)
    for (block, kind), part in nan_log.groupby(["block", "kind"], sort=False):
        print(f"{block}: {int(part['n_nan'].sum())} {kind.replace('_', ' ')}")
    return paths


# ---------------------------------------------------------------- inputs


def _read_block(block: str, cfg=config) -> pd.DataFrame:
    path = input_path(block, cfg)
    if block == "resnet18":
        missing = [p for p in path if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{missing[0]} not found; run src.features.embeddings"
            )
        parts = [
            _participant_means(p).add_prefix(f"{f}__") for f, p in zip(FAMILIES, path)
        ]
        table = pd.concat(parts, axis=1, join="inner")
    else:
        if not path.is_file():
            hint = (
                "--step features"
                if block in TRAIT_BLOCKS
                else "src.features.handcrafted"
            )
            raise FileNotFoundError(f"{path} not found; run {hint}")
        table = pd.read_csv(path, dtype={"participant_id": str}).set_index(
            "participant_id"
        )
    table.index = table.index.astype(str)
    return table.add_prefix(f"{block}__")


def feature_table(fs: str, ctx, cfg=config) -> pd.DataFrame:
    """Primary participants x features of one feature set (NaN allowed in
    the trait blocks; imputed inside each fit)."""
    blocks = dict(cfg.drawing_v7.feature_sets)[fs]
    parts = []
    for block in blocks:
        table = _read_block(block, cfg)
        missing = sorted(set(ctx.primary) - set(table.index))
        if missing:
            raise ValueError(
                f"{block}: no row for {len(missing)} primary participants, "
                f"e.g. {missing[:5]}"
            )
        table = table.loc[ctx.primary]
        if block not in TRAIT_BLOCKS and table.isna().any().any():
            raise ValueError(f"{block}: NaN values")
        if np.isinf(table.to_numpy(dtype=float)).any():
            raise ValueError(f"{block}: infinite values")
        parts.append(table)
    return pd.concat(parts, axis=1)


def _file_hashes(cfg=config) -> dict:
    out = {}
    for block in cfg.drawing_v7.blocks:
        paths = input_path(block, cfg)
        for p in paths if isinstance(paths, list) else [paths]:
            out[p.name] = v3._sha256(p) if p.is_file() else None
    for model, _ in cfg.drawing_v7.paired_references:
        p = reference_path(model, cfg)
        out[f"{v3.REFERENCE_SOURCES[model]}/predictions.csv"] = (
            v3._sha256(p) if p.is_file() else None
        )
    return out


def settings(cfg=config) -> dict:
    from dataclasses import asdict

    v7 = asdict(cfg.drawing_v7)
    for key in EXECUTION_KEYS:
        v7.pop(key)
    return json.loads(
        json.dumps(
            {
                "drawing_v7": v7,
                "baselines": asdict(cfg.baselines),
                "features_border": [
                    cfg.features.border_band_px,
                    cfg.features.border_line_frac,
                ],
                "preprocessing": asdict(cfg.preprocessing),
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "threshold": cfg.aggregate.threshold,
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
                f"{path} records different settings ({changed}); v7 runs once "
                "(Deviation 9, R6). Log an addendum under Deviation 9 before any "
                "rerun; never delete the existing v7 outputs."
            )
        return
    v3._write_json(want, path)


# ---------------------------------------------------------------- references


def reference_path(model: str, cfg=config) -> Path:
    source = v3.REFERENCE_SOURCES[model]
    return cfg.paths.results_dir / source / cfg.drawing_v7.analysis / "predictions.csv"


def reference_rows(model: str, fs: str, cfg=config) -> pd.DataFrame | None:
    """v1 primary-set rows of (model, fs), middle band dropped (read only)."""
    path = reference_path(model, cfg)
    if not path.is_file():
        return None
    analysis = cfg.drawing_v7.analysis
    frame = evaluator.analysis_frame(
        evaluator.validate(
            pd.read_csv(path, dtype={"participant_id": str}), analysis, str(path), cfg
        ),
        analysis,
    )
    rows = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
    return None if rows.empty else rows


# ---------------------------------------------------------------- preflight


def _example_path(manifest: Path, cells, column: str, cfg=config) -> str:
    frame = read_manifest(manifest, cfg)
    rows = frame[frame["cell"].isin(cells)]
    if rows.empty:
        raise ValueError(f"{manifest.name}: no rows for {cells[0]}...")
    return str(rows.iloc[0][column])


def preflight(cfg=config) -> dict:
    """Check every v7 input before anything is fit; print and return a summary."""
    require_frozen_or_synthetic(cfg, "run_v7")
    check_config(cfg)
    v7 = cfg.drawing_v7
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
        want = (v7.expected_n_primary, v7.expected_n_happy, v7.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != v7.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{v7.expected_majority} (plan R1). Stop."
            )
    nan_counts, dims = {}, {}
    for block in TRAIT_BLOCKS:
        table = _read_block(block, cfg)
        missing = sorted(set(ctx.primary) - set(table.index))
        if missing:
            raise ValueError(f"{block}: no row for {len(missing)} primary participants")
        part = table.loc[ctx.primary]
        nan_counts[block] = {
            "n_nan_values": int(part.isna().sum().sum()),
            "n_participants_with_nan": int(part.isna().any(axis=1).sum()),
            "n_all_nan_columns": int(part.isna().all().sum()),
        }
    for fs, _ in v7.feature_sets:
        dims[fs] = int(feature_table(fs, ctx, cfg).shape[1])
    for fs, want in (
        ("drawing_proj", 4 * len(drawing_proj_v7.FEATURES)),
        ("writing_graph", len(writing_graph_v7.columns())),
    ):
        if dims[fs] != want:
            raise ValueError(f"{fs}: {dims[fs]} columns, expected {want}")
    meta = cfg.paths.metadata_dir
    b3_example = _example_path(
        meta / "crop_manifest.csv", writing_graph_v7.writing_cells(), "path", cfg
    )
    writing_graph_v7.check_raw_path(b3_example, cfg)
    examples = {
        "drawing_proj": _example_path(
            meta / drawing_proj_v7.path_column(cfg)[0],
            DRAWING_CELLS,
            drawing_proj_v7.path_column(cfg)[1],
            cfg,
        ),
        "writing_graph": b3_example,
        "contrast": str(features_dir(cfg) / v3.HANDCRAFTED_CROP),
    }
    references = {}
    for model, fs in tuple(v7.paired_references) + (tuple(v7.fused_inputs[1]),):
        rows = reference_rows(model, fs, cfg)
        if rows is None:
            raise FileNotFoundError(f"v1 reference {model}/{fs} not found")
        if set(rows["participant_id"]) != set(ctx.primary):
            raise ValueError(f"{model}/{fs}: participants differ from the primary set")
        fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
        if (
            rows["fold"].to_numpy() != fold_of.loc[rows["participant_id"]].to_numpy()
        ).any():
            raise ValueError(f"{model}/{fs}: folds differ from folds.csv")
        references["/".join((model, fs))] = len(rows)
    summary = {
        "analysis": v7.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_primary": n,
        "n_happy": n_happy,
        "n_sad": n_sad,
        "majority": round(majority, 4),
        "n_middle_band_unused": len(ctx.middle()),
        "nan_counts": nan_counts,
        "feature_set_dims": dims,
        "example_paths": examples,
        "references": references,
        "headline": "/".join(v7.headline),
        "n_permutations": v7.n_permutations,
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- folds and models


def fold_sets(fold: int, ctx) -> tuple:
    """(train, test) primary ids of an outer fold; never overlapping."""
    train, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if (set(train) | set(test)) & ctx.middle():
        raise ValueError(f"fold {fold}: middle-band participant in a v7 fold")
    return list(train), list(test)


def use_pca(X: pd.DataFrame, cfg=config) -> bool:
    return X.shape[1] > cfg.drawing_v7.pca_min_dims


def lr_fit(X: pd.DataFrame, train, y, fold: int, cfg=config, y_true=None):
    v7 = cfg.drawing_v7
    return fit_lr(
        X.loc[train],
        y,
        cfg,
        pca=use_pca(X, cfg),
        seed=cfg.training.seed + fold,
        impute=v7.imputation,
        cv_labels=y if y_true is None else y_true,
    )


def prob_sad(model, X) -> np.ndarray:
    col = list(model.classes_).index(1)
    return model.predict_proba(np.asarray(X, dtype=float))[:, col]


def _imputer(cfg=config) -> SimpleImputer:
    return SimpleImputer(strategy=cfg.drawing_v7.imputation, keep_empty_features=True)


def _imputed_project(X_fit, X_apply, n_comp, seed, cfg=config):
    imp = _imputer(cfg).fit(X_fit)
    return v5._project(
        imp.transform(X_fit), [imp.transform(X_apply)], n_comp, seed, cfg
    )


def ridge_fold(X: pd.DataFrame, train, test, y_true, fold: int, cfg=config):
    """v5.RidgeFold with a median imputer per split; inner folds on true labels."""
    v7 = cfg.drawing_v7
    seed = cfg.training.seed + fold
    n_inner = min(v7.inner_cv, int(np.bincount(y_true, minlength=2).min()))
    if n_inner < 2:
        raise ValueError("each class needs >= 2 training participants for inner CV")
    Xt = X.loc[train].to_numpy(dtype=float)
    n_comp = v5.n_components(len(train), n_inner, Xt.shape[1], cfg)
    cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    splits = list(cv.split(Xt, y_true))
    inner = [_imputed_project(Xt[tr], Xt[va], n_comp, seed, cfg) for tr, va in splits]
    z_train, z_test = _imputed_project(
        Xt, X.loc[test].to_numpy(dtype=float), n_comp, seed, cfg
    )
    return v5.RidgeFold(list(train), list(test), splits, inner, z_train, z_test)


def ridge_prob(X, train, test, ctx, fold, cfg=config) -> tuple:
    v7 = cfg.drawing_v7
    y = ctx.is_sad(train, cfg).astype(int)
    rf = ridge_fold(X, train, test, y, fold, cfg)
    score = ctx.column(SCORE_COLUMN, train).astype(float)
    fit = v5.fit_ridge(
        rf,
        score,
        y.astype(bool),
        cfg,
        alphas=v7.ridge_alphas,
        calibrator_C=v7.calibrator_C,
    )
    return fit["prob"], fit["alpha"]


def rf_fit(X: pd.DataFrame, train, y, cfg=config):
    v7 = cfg.drawing_v7
    forest = RandomForestClassifier(
        n_estimators=v7.rf_trees,
        max_features=v7.rf_max_features,
        min_samples_leaf=v7.rf_min_samples_leaf,
        class_weight=v7.rf_class_weight,
        random_state=v7.rf_random_state,
        n_jobs=1,
    )
    pipe = Pipeline([("imputer", _imputer(cfg)), ("rf", forest)])
    return pipe.fit(X.loc[train].to_numpy(dtype=float), y)


def _pred_rows(model, fs, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    return _rows(
        cfg.drawing_v7.analysis, model, fs, fold, list(ids), labels, prob, ctx.middle()
    )[list(PRED_COLUMNS)]


def fused_rows(preds: pd.DataFrame, ctx, cfg=config) -> pd.DataFrame:
    """fused_v7: fixed-weight mean of lr_v7/v7_all and v1 cnn_hmm_fused/fused."""
    v7 = cfg.drawing_v7
    (m_a, fs_a), (m_b, fs_b) = v7.fused_inputs
    a = preds[(preds["model"] == m_a) & (preds["feature_set"] == fs_a)]
    b = reference_rows(m_b, fs_b, cfg)
    if b is None:
        raise FileNotFoundError(f"v1 {m_b}/{fs_b} predictions not found")
    both = a.merge(
        b[["participant_id", "fold", "prob_sad"]],
        on="participant_id",
        suffixes=("", "_b"),
    )
    if len(both) != len(a) or (both["fold"] != both["fold_b"]).any():
        raise ValueError("fused_v7: participants or folds differ between inputs")
    w = v7.fused_weight
    frames = []
    for fold, part in both.groupby("fold", sort=True):
        prob = w * part["prob_sad"].to_numpy() + (1 - w) * part["prob_sad_b"].to_numpy()
        frames.append(
            _pred_rows(
                v7.fused_model,
                v7.fused_feature_set,
                int(fold),
                part["participant_id"],
                prob,
                ctx,
                cfg,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _coefficients(pipe, names) -> np.ndarray:
    """Standardized LR coefficients (positive = towards SAD), one per column."""
    coef = pipe.named_steps["lr"].coef_[0]
    sign = 1.0 if list(pipe.classes_).index(1) == 1 else -1.0
    if len(coef) != len(names):
        raise ValueError("coefficient count differs from the feature count")
    return sign * coef


def coefficient_table(per_fold: list, cfg=config) -> pd.DataFrame:
    """Top n_coefficients mean |coefficient| per row, with every fold's value."""
    frame = pd.DataFrame(per_fold)
    n_folds = cfg.cv.n_splits
    out = []
    for (model, fs), part in frame.groupby(["model", "feature_set"], sort=False):
        wide = part.pivot(index="feature", columns="fold", values="coefficient")
        mean = wide.mean(axis=1)
        top = mean.abs().sort_values(ascending=False, kind="mergesort")
        for rank, feat in enumerate(top.index[: cfg.drawing_v7.n_coefficients], 1):
            vals = wide.loc[feat]
            row = {
                "model": model,
                "feature_set": fs,
                "rank": rank,
                "feature": feat,
                "mean_coefficient": float(mean[feat]),
                "n_folds_same_sign": int((np.sign(vals) == np.sign(mean[feat])).sum()),
            }
            row.update(
                {f"fold_{f}": float(vals.get(f, np.nan)) for f in range(n_folds)}
            )
            out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- steps


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v7")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


def _sorted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["model", "feature_set", "fold", "participant_id"], kind="mergesort"
    ).reset_index(drop=True)


def step_fit(cfg=config) -> Path:
    """predictions.csv for every v7 row; ridge_alpha.csv; coefficients.csv.
    No metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    v7 = cfg.drawing_v7
    coef_rows = {tuple(r) for r in v7.coefficient_rows}
    frames, alphas, coefs = [], [], []
    for fs, _ in v7.feature_sets:
        X = feature_table(fs, ctx, cfg)
        for fold in range(cfg.cv.n_splits):
            began = time.perf_counter()
            train, test = fold_sets(fold, ctx)
            y = ctx.is_sad(train, cfg).astype(int)
            if "lr_v7" in v7.models:
                pipe = lr_fit(X, train, y, fold, cfg)
                prob = prob_sad(pipe, X.loc[test])
                frames.append(_pred_rows("lr_v7", fs, fold, test, prob, ctx, cfg))
                if ("lr_v7", fs) in coef_rows:
                    if use_pca(X, cfg):
                        raise ValueError(f"lr_v7/{fs}: coefficients need a non-PCA row")
                    values = _coefficients(pipe, X.columns)
                    coefs += [
                        {
                            "model": "lr_v7",
                            "feature_set": fs,
                            "fold": fold,
                            "feature": name,
                            "coefficient": float(c),
                        }
                        for name, c in zip(X.columns, values)
                    ]
            if "ridge_v7" in v7.models:
                prob, alpha = ridge_prob(X, train, test, ctx, fold, cfg)
                frames.append(_pred_rows("ridge_v7", fs, fold, test, prob, ctx, cfg))
                alphas.append({"feature_set": fs, "fold": fold, "alpha": alpha})
            if "rf_v7" in v7.models:
                prob = prob_sad(rf_fit(X, train, y, cfg), X.loc[test])
                frames.append(_pred_rows("rf_v7", fs, fold, test, prob, ctx, cfg))
            print(
                f"fit {fs} fold {fold}: {time.perf_counter() - began:.1f} s", flush=True
            )
    preds = pd.concat(frames, ignore_index=True)
    preds = _sorted_rows(
        pd.concat([preds, fused_rows(preds, ctx, cfg)], ignore_index=True)
    )
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    v3.write_part(pd.DataFrame(alphas), out / "ridge_alpha.csv")
    if coefs:
        v3.write_part(coefficient_table(coefs, cfg), out / "coefficients.csv")
    evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}), v7.analysis, str(path), cfg
    )
    groups = preds.groupby(["model", "feature_set"], sort=False).size()
    print(
        f"fit: {len(groups)} rows of the v7 table, {len(preds)} predictions -> {path}"
    )
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.drawing_v7.analysis,
        str(path),
        cfg,
    )


def _paired(result, key_a: tuple, key_b: tuple, cfg=config) -> dict:
    analysis = cfg.drawing_v7.analysis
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
        raise ValueError(f"v7 row {row['model']} was not evaluated")
    if b is None:
        row["note"] = NO_REFERENCE
        return row
    row["delta_macro_f1"], row["ci_low"], row["ci_high"] = evaluator.paired_diff_ci(
        a, b, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
    )
    return row


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion and paired CSVs; no metric printed."""
    out = _start(cfg)
    v7 = cfg.drawing_v7
    preds = evaluator.analysis_frame(read_predictions(cfg), v7.analysis)
    refs = [
        r
        for m, fs in v7.paired_references
        if (r := reference_rows(m, fs, cfg)) is not None
    ]
    result = evaluator.evaluate(pd.concat([preds, *refs], ignore_index=True), cfg)
    models = {m for m, _ in v7_rows(cfg)}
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
        _paired(result, tuple(v7.headline), tuple(r), cfg) for r in v7.paired_references
    ]
    path = out / "paired.csv"
    pd.DataFrame(paired).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _scores(y_true: np.ndarray, prob: np.ndarray, cfg=config) -> tuple:
    pred = prob >= cfg.aggregate.threshold
    both = [False, True]
    return (
        float(f1_score(y_true, pred, labels=both, average="macro", zero_division=0)),
        float(accuracy_score(y_true, pred)),
    )


def null_draw(perm: int, X: pd.DataFrame, plan: list, cfg=config) -> tuple:
    """(macro-F1, accuracy) of one draw: training labels shuffled per fold
    with permutation_seed(seed, perm, fold); inner folds and test labels true."""
    probs, truth = [], []
    for fold, train, test, y_train, y_test in plan:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        shuffled = y_train[rng.permutation(len(y_train))]
        pipe = lr_fit(X, train, shuffled, fold, cfg, y_true=y_train)
        probs.append(prob_sad(pipe, X.loc[test]))
        truth.append(y_test)
    return _scores(np.concatenate(truth).astype(bool), np.concatenate(probs), cfg)


def _plan(ctx, cfg=config) -> list:
    plan = []
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        plan.append(
            (
                fold,
                train,
                test,
                ctx.is_sad(train, cfg).astype(int),
                ctx.is_sad(test, cfg).astype(int),
            )
        )
    return plan


def chunk_path(row: str, start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / row / f"draws_{start:05d}.npy"


def null_path(row: str, cfg=config) -> Path:
    return permutation_dir(cfg) / f"{row}.npy"


def _save_npy(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def null_distribution(model, fs, ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy; chunked, resumable."""
    v7 = cfg.drawing_v7
    row = row_name(model, fs)
    final = null_path(row, cfg)
    n = v7.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    X = feature_table(fs, ctx, cfg)
    plan = _plan(ctx, cfg)
    step = v7.permutation_chunk
    for start in range(0, n, step):
        path = chunk_path(row, start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, X, plan, cfg) for k in draws
        )
        _save_npy(np.asarray(values, dtype=float), path)
        print(
            f"{row}: draws {start}-{draws[-1]} in "
            f"{time.perf_counter() - began:.1f} s",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(row, s, cfg)) for s in range(0, n, step)])
    _save_npy(null, final)
    return null


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    """Null distributions of the headline and the three block rows; p, BH q."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    v7 = cfg.drawing_v7
    preds = read_predictions(cfg)
    rows = []
    for model, fs in tested_rows(cfg):
        part = preds[(preds["model"] == model) & (preds["feature_set"] == fs)]
        obs_f1, obs_acc = _scores(
            (part["label"] == SAD).to_numpy(), part["prob_sad"].to_numpy(), cfg
        )
        null = null_distribution(model, fs, ctx, cfg, n_jobs)
        rows.append(
            {
                "row": f"{model}/{fs}",
                "role": (
                    "headline" if (model, fs) == tuple(v7.headline) else "descriptive"
                ),
                "n": len(null),
                "seed": cfg.training.seed,
                "observed_macro_f1": obs_f1,
                "p_macro_f1": p_value(null[:, 0], obs_f1),
                "null_mean_macro_f1": float(null[:, 0].mean()),
                "observed_accuracy": obs_acc,
                "p_accuracy": p_value(null[:, 1], obs_acc),
                "null_mean_accuracy": float(null[:, 1].mean()),
            }
        )
    table = pd.DataFrame(rows)
    blocks = table["role"] == "descriptive"
    table["q_bh_macro_f1"] = np.nan
    table.loc[blocks, "q_bh_macro_f1"] = v3.bh_qvalues(table.loc[blocks, "p_macro_f1"])
    path = out / "permutation.csv"
    table.to_csv(path, index=False)
    print(f"Written: {path}")
    return path


# ---------------------------------------------------------------- report


def group_means(ctx, cfg=config) -> pd.DataFrame:
    """Per-class mean, SD and Cohen's d (pooled SD) of every B1 and B3
    feature on the primary set. Descriptive only (R10): written by the
    report step and never read by any fit or selection."""
    sad = pd.Series(ctx.is_sad(ctx.primary, cfg), index=ctx.primary)
    rows = []
    for block in cfg.drawing_v7.trait_blocks:
        table = _read_block(block, cfg).loc[ctx.primary]
        for col in table.columns:
            h = table.loc[~sad, col].dropna().to_numpy(dtype=float)
            s = table.loc[sad, col].dropna().to_numpy(dtype=float)
            row = {
                "block": block,
                "feature": col.split("__", 1)[1],
                "n_happy": len(h),
                "mean_happy": h.mean() if len(h) else np.nan,
                "sd_happy": h.std(ddof=1) if len(h) > 1 else np.nan,
                "n_sad": len(s),
                "mean_sad": s.mean() if len(s) else np.nan,
                "sd_sad": s.std(ddof=1) if len(s) > 1 else np.nan,
            }
            dof = len(h) + len(s) - 2
            pooled = (
                math.sqrt(
                    (
                        (len(h) - 1) * row["sd_happy"] ** 2
                        + (len(s) - 1) * row["sd_sad"] ** 2
                    )
                    / dof
                )
                if len(h) > 1 and len(s) > 1 and dof > 0
                else np.nan
            )
            row["cohens_d_sad_minus_happy"] = (
                (row["mean_sad"] - row["mean_happy"]) / pooled
                if pooled and not math.isnan(pooled)
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors="#333333", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rows(metrics: pd.DataFrame, refs: pd.DataFrame, path: Path, cfg=config):
    """Forest plot: macro-F1 [95% CI] of the 16 v7 rows and the v1 references."""
    by_key = metrics.set_index(["model", "feature_set"])
    keys = [k for k in v7_rows(cfg) if k in by_key.index]
    ref_keys = [k for k in refs.index if k not in keys]
    labels, ys, n = [], [], len(keys) + len(ref_keys)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * n + 1.4))
    for i, key in enumerate(keys + ref_keys):
        r = by_key.loc[key] if key in by_key.index else refs.loc[key]
        y = n - 1 - i
        is_ref = key in ref_keys
        head = key == tuple(cfg.drawing_v7.headline)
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
        name = "/".join(key) + (" (v1 reference)" if is_ref else "")
        labels.append(name + ("  HEADLINE" if head else ""))
        ys.append(y)
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.set_yticks(ys, labels)
    ax.set_xlabel("participant macro-F1 [95% bootstrap CI], primary set")
    ax.set_title("v7 rows (exploratory; only the headline is a test)", fontsize=10)
    _style(ax)
    evaluator._save(fig, path, cfg)


def plot_traits(means: pd.DataFrame, path: Path, cfg=config) -> None:
    """Cohen's d (SAD - HAPPY) of every B1 and B3 feature, descriptive."""
    frame = means.reset_index(drop=True)
    n = len(frame)
    fig, ax = plt.subplots(figsize=(7.2, 0.14 * n + 1.4))
    y = np.arange(n)[::-1]
    d = frame["cohens_d_sad_minus_happy"].to_numpy(dtype=float)
    colors = [SERIES if b == "drawing_proj" else TRAIT_B3 for b in frame["block"]]
    ax.barh(y, np.nan_to_num(d), height=0.7, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(y, frame["feature"], fontsize=5)
    ax.legend(
        handles=[
            Patch(color=SERIES, label="drawing_proj (B1)"),
            Patch(color=TRAIT_B3, label="writing_graph (B3)"),
        ],
        frameon=False,
        fontsize=8,
        loc="lower right",
    )
    ax.set_xlabel("Cohen's d, SAD minus HAPPY (descriptive, no test; blank = n/a)")
    ax.set_title("v7 traits, primary set", fontsize=10)
    _style(ax)
    evaluator._save(fig, path, cfg)


def _metric_line(row) -> str:
    return v5._metric_line(row)


def step_report(cfg=config) -> Path:
    """EXPLORATORY_v7.txt, group_means.csv and both figures."""
    out = _start(cfg)
    v7 = cfg.drawing_v7
    ctx = v5.context(cfg)
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv")
    alphas = pd.read_csv(out / "ridge_alpha.csv")
    coefs = (
        pd.read_csv(out / "coefficients.csv")
        if (out / "coefficients.csv").is_file()
        else pd.DataFrame()
    )
    perm_path = out / "permutation.csv"
    perm = pd.read_csv(perm_path) if perm_path.is_file() else None
    by_key = metrics.set_index(["model", "feature_set"])
    head = tuple(v7.headline)
    h = by_key.loc[head]
    sad = ctx.is_sad(ctx.primary, cfg)
    dims = {fs: feature_table(fs, ctx, cfg).shape[1] for fs, _ in v7.feature_sets}
    nan_log_path = features_dir(cfg) / v7.nan_log_file
    nan_log = pd.read_csv(nan_log_path) if nan_log_path.is_file() else pd.DataFrame()

    means = group_means(ctx, cfg)
    means_path = out / "group_means.csv"
    means.to_csv(means_path, index=False)

    lines = [
        "EMHA v7 -- drawing traits + writing traits + within-person contrast",
        REPORT_HEADER,
        "",
        "1. Data",
        f"  primary set {len(ctx.primary)} (HAPPY {int((~sad).sum())}, SAD "
        f"{int(sad.sum())}); middle band {len(ctx.middle())} not used",
        "  feature-set dims: " + ", ".join(f"{k} {v}" for k, v in dims.items()),
    ]
    groups = nan_log.groupby(["block", "kind"], sort=False) if len(nan_log) else []
    for (block, kind), part in groups:
        what = "blank crops (no ink)" if kind == "blank_crops" else "NaN values"
        lines.append(
            f"  {block}: {int(part['n_nan'].sum())} {what} (NaN median-imputed "
            "inside each fit)"
        )
    lines += [
        "",
        f"2. Pre-declared headline: {'/'.join(head)} (primary set)",
        f"  n = {int(h['n_participants'])} (SAD {int(h['n_sad'])}, HAPPY "
        f"{int(h['n_happy'])})",
        f"  {_metric_line(h)}",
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
    lines += ["", "3. All 16 v7 rows, primary set (descriptive except the headline)"]
    for key in v7_rows(cfg):
        if key in by_key.index:
            lines.append(f"  {'/'.join(key)}: {_metric_line(by_key.loc[key])}")
        else:
            lines.append(f"  {'/'.join(key)}: not evaluated")
    lines += ["", "4. Descriptive block permutation tests (lr_v7, BH q over three)"]
    if perm is not None:
        for _, r in perm[perm["role"] == "descriptive"].iterrows():
            lines.append(
                f"  {r['row']:<24} macro-F1 {r['observed_macro_f1']:.3f} p = "
                f"{r['p_macro_f1']:.4f}, q = {r['q_bh_macro_f1']:.4f}; accuracy "
                f"{r['observed_accuracy']:.3f} p = {r['p_accuracy']:.4f}"
            )
    else:
        lines.append("  not run yet")
    lines += [
        "",
        "5. ridge_v7 alpha per fold: "
        + "; ".join(
            f"{fs} " + ",".join(f"{a:g}" for a in part["alpha"])
            for fs, part in alphas.groupby("feature_set", sort=False)
        ),
        "",
        "6. Largest mean standardized coefficients (positive = towards SAD), "
        "descriptive",
    ]
    for (model, fs), part in (
        coefs.groupby(["model", "feature_set"], sort=False) if len(coefs) else []
    ):
        lines.append(f"  {model}/{fs}:")
        for _, r in part.iterrows():
            lines.append(
                f"    {int(r['rank']):>2}. {r['feature']:<44} "
                f"{r['mean_coefficient']:+.3f} (same sign in "
                f"{int(r['n_folds_same_sign'])}/{cfg.cv.n_splits} folds)"
            )
    top = means.reindex(
        means["cohens_d_sad_minus_happy"].abs().sort_values(ascending=False).index
    ).head(v7.n_coefficients)
    lines += [
        "",
        "7. Largest |Cohen's d| (SAD - HAPPY), descriptive, no test "
        "(all in group_means.csv)",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"  {r['block']}/{r['feature']:<36} "
            f"d = {r['cohens_d_sad_minus_happy']:+.3f} (HAPPY "
            f"{r['mean_happy']:.4g} +/- {r['sd_happy']:.3g}, SAD "
            f"{r['mean_sad']:.4g} +/- {r['sd_sad']:.3g})"
        )
    lines += ["", "8. " + LIMITATIONS]
    path = final_dir(cfg) / v7.report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    analysis = v7.analysis
    refs = metrics.iloc[0:0]
    ref_frames = [
        r
        for m, fs in v7.paired_references
        if (r := reference_rows(m, fs, cfg)) is not None
    ]
    if ref_frames:
        refs = evaluator.evaluate(
            pd.concat(ref_frames, ignore_index=True), cfg
        ).comparison
        refs = refs[refs["analysis"] == analysis]
    plot_rows(
        metrics,
        refs.set_index(["model", "feature_set"]),
        final_dir(cfg) / v7.figure_rows,
        cfg,
    )
    plot_traits(means, final_dir(cfg) / v7.figure_traits, cfg)
    for p in (
        means_path,
        path,
        final_dir(cfg) / v7.figure_rows,
        final_dir(cfg) / v7.figure_traits,
    ):
        print(f"Written: {p}")
    return path


# ---------------------------------------------------------------- debug (plan 6)


DEBUG_CELLS = ("D3", "W1_RH", "CS1")


def _debug_text(feats: dict, names) -> str:
    return "  ".join(f"{k}={feats[k]:.3g}" for k in names)


def step_debug(cfg=config, n: int = 4) -> Path:
    """Plan section 6: n participants (first by ID; no label is read) x one
    drawing, word and cursive cell, each with its ink mask (red), the B1
    bounding box or the B3 baseline (blue) and its numbers printed under it.
    Feature code may still be fixed after this; once fit has run it may not."""
    require_frozen_or_synthetic(cfg, "run_v7")
    meta = cfg.paths.metadata_dir
    b1_file, b1_col = drawing_proj_v7.path_column(cfg)
    b1 = read_manifest(meta / b1_file, cfg)
    raw = read_manifest(meta / "crop_manifest.csv", cfg)
    pids = sorted(raw["participant_id"].astype(str).unique())[:n]
    fig, axes = plt.subplots(
        len(pids), len(DEBUG_CELLS), figsize=(15, 2.6 * len(pids)), squeeze=False
    )
    for i, pid in enumerate(pids):
        for j, cell in enumerate(DEBUG_CELLS):
            ax = axes[i, j]
            ax.axis("off")
            drawing = cell in DRAWING_CELLS
            frame, col = (b1, b1_col) if drawing else (raw, "path")
            row = frame[(frame["participant_id"] == pid) & (frame["cell"] == cell)]
            if row.empty:
                ax.set_title(f"{pid} {cell}: missing", fontsize=7)
                continue
            path = row.iloc[0][col]
            if not drawing:
                path = writing_graph_v7.check_raw_path(path, cfg)
            with open(path, "rb") as handle, Image.open(handle) as im:
                gray = np.array(im.convert("L"))
            if drawing:
                img = drawing_proj_v7.prepared(gray, cell, cfg)
                mask = ink_v7.ink_mask(img, cfg)
                feats = drawing_proj_v7.drawing_features(gray, cell, cfg)
                names = ("bbox_area_frac", "centroid_x", "centroid_y", "stroke_width")
            else:
                img, mask = writing_graph_v7.prepared(gray, cfg)
                feats = writing_graph_v7.writing_features(gray, cfg)
                names = ("baseline_slope_deg", "slant_deg", "size_med", "gap_med")
            rgb = np.dstack([img] * 3).astype(float) / 255.0
            rgb[mask] = (0.85, 0.1, 0.1)
            ax.imshow(rgb, interpolation="nearest")
            if drawing and mask.any():
                rows, cols = np.nonzero(mask)
                ax.add_patch(
                    plt.Rectangle(
                        (cols.min(), rows.min()),
                        cols.max() - cols.min(),
                        rows.max() - rows.min(),
                        fill=False,
                        edgecolor=SERIES,
                        linewidth=1.2,
                    )
                )
            elif not drawing:
                fit = writing_graph_v7.baseline_fit(mask, cfg)
                if fit is not None:
                    slope, intercept, x, _ = fit
                    xs = np.array([x.min(), x.max()])
                    ax.plot(xs, slope * xs + intercept, color=SERIES, linewidth=1.5)
            ax.set_title(f"{pid} {cell}\n{_debug_text(feats, names)}", fontsize=7)
    path = output_dir(cfg) / "debug_traits.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    evaluator._save(fig, path, cfg)
    print(f"Written: {path}")
    return path


# ---------------------------------------------------------------- snapshot / compare


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.drawing_v7.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v7 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
        list(cfg.drawing_v7.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError("compare FAILED: v7 changed or added files outside v7 paths")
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


def run_step(
    step: str, cfg=config, n_jobs: int = 1, force: bool = False, n_debug: int = 4
):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "features":
        return step_features(cfg, n_jobs=n_jobs, force=force)
    if step == "preflight":
        return preflight(cfg)
    if step == "debug":
        return step_debug(cfg, n=n_debug)
    if step == "fit":
        return step_fit(cfg)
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
    parser.add_argument(
        "--force",
        action="store_true",
        help="features only: recompute the caches (refused once fit has run)",
    )
    parser.add_argument(
        "--n-debug", type=int, default=4, help="debug only: participants shown"
    )
    args = parser.parse_args(argv)
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v7 --step {args.step} | log {path}")
            try:
                run_step(
                    args.step,
                    config,
                    n_jobs=args.n_jobs,
                    force=args.force,
                    n_debug=args.n_debug,
                )
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
