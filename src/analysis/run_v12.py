"""
v12 -- score regression on stronger frozen embeddings. EXPLORATORY, post hoc,
pre-registered (EVALUATION_PROTOCOL.md section 9, Deviation 15;
DOCS/plans/v12_plan.txt). Never part of the primary claim; the primary
model stays CNN-HMM v1 (run_hybrid.py). v1-v11 outputs are only read.

Per outer fold f (folds.csv unchanged; assert_no_leakage every fold):
  train = every labeled respondent with outer_fold != f (middle band
          included: their scores inform a regression like anyone's)
  test  = the primary-set respondents with outer_fold == f
Features: per respondent, the mean frozen embedding of each family's crops,
the three families concatenated (run_baselines._embedding_sets "concat"),
for ConvNeXt-Tiny (src.features.embeddings_v12) and the v1 ResNet18.
Rows ({ridge, lr} x {convnext_tiny, resnet18}):
  ridge_v12/convnext_tiny_concat  HEADLINE (the only test)
      StandardScaler -> PCA(min(EmbeddingConfig.pca_components, n_train - 1,
      n_features)) -> RidgeCV(V12Config.ridge_alphas, leave-one-out) on
      total_score (labels.csv, verbatim). prob_sad = 1 / (1 + exp((score_hat
      - cutoff) / sd_train)), sd_train = SD of the training scores, so SAD
      (prob_sad >= AggregateConfig.threshold) <=> score_hat <= cutoff.
  ridge_v12/resnet18_concat, lr_v12/convnext_tiny_concat,
  lr_v12/resnet18_concat  descriptive (lr = run_baselines.fit_lr with PCA
      on the label, as v1 lr_embeddings)
The permutation test refits the headline only: per draw and fold the
training respondents' (score, label) pairs are shuffled together with
permutation_seed(seed, draw, fold); test labels stay true.

    python -m src.analysis.run_v12 --step snapshot
    python -m src.analysis.run_v12 --step embed [--device cuda]
    python -m src.analysis.run_v12 --step preflight
    python -m src.analysis.run_v12 --step fit
    python -m src.analysis.run_v12 --step evaluate
    python -m src.analysis.run_v12 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v12 --step report
    python -m src.analysis.run_v12 --step compare

Outputs (v12 paths only): results/embeddings/convnext_tiny_<family>.npz;
results/score_v12/primary/ (run_config.json, fit_details.csv,
predictions.csv, metrics.csv, per_fold.csv, confusion.csv, paired.csv,
permutation/, permutation.csv); results/final/EXPLORATORY_v12.txt,
fig_v12_rows.png; <output_root>/logs/v12_<step>_<UTC>.log;
<output_root>/v12_checksums_before.txt.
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
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts import hash_tree
from src.analysis import run_v9 as v9
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import labels_csv_path
from src.features import embeddings_v12
from src.training import evaluator
from src.training import run_baselines as rb
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training.run_baselines import PRED_COLUMNS, _rows
from src.training.splits import assert_no_leakage, fold_ids
from src.utils.config import config
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic

STEPS = (
    "snapshot",
    "embed",
    "preflight",
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
SAD, HAPPY = "SAD", "HAPPY"
EXECUTION_KEYS = ("permutation_chunk", "batch_size")
REPORT_HEADER = (
    "EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 15). Not part of the "
    "primary claim; the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). "
    "One pre-declared headline (ridge_v12/convnext_tiny_concat); every other "
    "row is descriptive."
)
LIMITATIONS = (
    "v12 is post hoc (Deviation 15), decided after the v1-v11 results were "
    "known; it is the twelfth look at the same respondents. Its design was "
    "fixed and pushed before any v12 code or number existed. Only the "
    "headline is a test; the other three rows of the 2 x 2 are descriptive, "
    "and a gain there needs new data to confirm. Training includes the "
    "middle band (as in v11), so v12 trains on more respondents than v1. "
    "The label is a concurrent self-report, not a diagnosis."
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    e = cfg.score_v12
    return cfg.paths.results_dir / e.output_subdir / e.analysis


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.score_v12.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.score_v12.log_subdir
        / f"v12_{step}_{stamp}.log"
    )


def embedding_path(prefix: str, family: str, cfg=config) -> Path:
    return (
        cfg.paths.results_dir / cfg.embedding.output_subdir / f"{prefix}_{family}.npz"
    )


def allowed_new(cfg=config) -> list:
    """Output paths (relative to output_root) v12 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    e = cfg.score_v12
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / e.report_name),
        rel(final_dir(cfg) / e.figure_rows),
    ] + [rel(embeddings_v12.cache_path(f, cfg)) for f in rb.FAMILIES]


def feature_set(prefix: str) -> str:
    return f"{prefix}_concat"


def all_rows(cfg=config) -> list:
    """(model, feature_set) over {ridge, lr} x feature_prefixes."""
    e = cfg.score_v12
    return [
        (model, feature_set(p))
        for model in (e.ridge_model, e.lr_model)
        for p in e.feature_prefixes
    ]


def v12_rows(cfg=config) -> list:
    """Every v12 row, headline first."""
    head = tuple(cfg.score_v12.headline)
    return [head] + [r for r in all_rows(cfg) if r != head]


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    e = cfg.score_v12
    rows = all_rows(cfg)
    if tuple(e.headline) not in rows:
        raise ValueError(f"headline {e.headline} is not a v12 row")
    if len(set(rows)) != 4:
        raise ValueError("v12 needs exactly 4 rows: {ridge, lr} x 2 feature prefixes")
    if tuple(e.paired_reference) not in rows or e.paired_reference == e.headline:
        raise ValueError(f"paired_reference {e.paired_reference} is not another row")
    if e.backbone_prefix not in e.feature_prefixes:
        raise ValueError("V12Config.backbone_prefix must be one of feature_prefixes")
    if e.headline[0] != e.ridge_model:
        raise ValueError("the v12 headline must be a ridge (score regression) row")
    if not e.ridge_alphas or min(e.ridge_alphas) <= 0:
        raise ValueError("V12Config.ridge_alphas must be positive")
    if e.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V12Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if e.seed != cfg.training.seed:
        raise ValueError("V12Config.seed must equal TrainingConfig.seed")
    if e.analysis not in cfg.evaluation.analyses:
        raise ValueError(f"analysis {e.analysis!r} is not an evaluator analysis")


# ---------------------------------------------------------------- settings


def _input_files(cfg=config) -> list:
    return [
        embedding_path(p, f, cfg)
        for p in cfg.score_v12.feature_prefixes
        for f in rb.FAMILIES
    ]


def settings(cfg=config) -> dict:
    e = asdict(cfg.score_v12)
    for key in EXECUTION_KEYS:
        e.pop(key)
    return json.loads(
        json.dumps(
            {
                "score_v12": e,
                "pca_components": cfg.embedding.pca_components,
                "baselines": asdict(cfg.baselines),
                "cutoff": cfg.labeling.cutoff,
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "threshold": cfg.aggregate.threshold,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
                "inputs_sha256": {
                    p.name: v3._sha256(p) if p.is_file() else None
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
                f"{path} records different settings ({changed}); v12 runs once "
                "(Deviation 15). Log an addendum under Deviation 15 before any "
                "rerun; never delete the existing v12 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v12")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- data


def fold_sets(fold: int, ctx) -> tuple:
    """(train, test): every labeled respondent outside the fold trains; the
    fold's primary-set respondents test. Never overlapping."""
    train, _ = fold_ids(ctx.folds, fold, ctx.full)
    _, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if set(test) & ctx.middle():
        raise ValueError(f"fold {fold}: a test respondent is in the middle band")
    return list(train), list(test)


def embedding_matrix(prefix: str, ids: list, cfg=config) -> pd.DataFrame:
    """Family means concatenated, rows in the order of ids."""
    emb = rb._embedding_sets(cfg, prefix, rb.FAMILIES)
    if emb is None:
        raise FileNotFoundError(
            f"{prefix}_*.npz missing under results/{cfg.embedding.output_subdir}; "
            "run --step embed (convnext_tiny) or src.features.embeddings (resnet18)"
        )
    X = emb["concat"]
    missing = sorted(set(ids) - set(X.index))
    if missing:
        raise ValueError(f"{prefix}: no embeddings for {len(missing)}: {missing[:5]}")
    X = X.loc[list(ids)]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{prefix}: non-finite embedding values")
    return X


def scores(ctx, ids, cfg=config) -> np.ndarray:
    s = ctx.column(cfg.score_v12.score_column, ids).astype(float)
    if not np.isfinite(s).all():
        raise ValueError("missing total_score among the respondents")
    return s


# ---------------------------------------------------------------- models


def n_pca(n_train: int, n_features: int, cfg=config) -> int:
    return int(min(cfg.embedding.pca_components, n_train - 1, n_features))


def ridge_fit(X_train: np.ndarray, y_score: np.ndarray, fold: int, cfg=config):
    """scaler -> PCA -> RidgeCV (leave-one-out over V12Config.ridge_alphas)."""
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "pca",
                PCA(
                    n_components=n_pca(*X_train.shape, cfg),
                    random_state=cfg.training.seed + fold,
                ),
            ),
            ("ridge", RidgeCV(alphas=np.asarray(cfg.score_v12.ridge_alphas))),
        ]
    )
    return pipe.fit(X_train, y_score)


def score_to_prob_sad(score_hat, sd_train: float, cfg=config) -> np.ndarray:
    """logistic((cutoff - score_hat) / sd_train): >= 0.5 iff score_hat <= cutoff."""
    if not sd_train > 0:
        raise ValueError("training scores have zero spread")
    z = (cfg.labeling.cutoff - np.asarray(score_hat, dtype=float)) / sd_train
    return 1.0 / (1.0 + np.exp(-z))


def ridge_prob(X_train, y_score, X_test, fold, cfg=config) -> tuple:
    """(test prob_sad, fitted pipeline, sd_train)."""
    pipe = ridge_fit(X_train, y_score, fold, cfg)
    sd = float(np.std(y_score))
    return score_to_prob_sad(pipe.predict(X_test), sd, cfg), pipe, sd


def lr_prob(X_train, y_sad, X_test, fold, cfg=config) -> np.ndarray:
    pipe = rb.fit_lr(
        X_train, y_sad, cfg, pca=True, seed=cfg.training.seed + fold, cv_labels=y_sad
    )
    col = list(pipe.classes_).index(1)
    return pipe.predict_proba(X_test)[:, col]


def _pred_rows(model, fs, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    return _rows(
        cfg.score_v12.analysis, model, fs, fold, list(ids), labels, prob, ctx.middle()
    )[list(PRED_COLUMNS)]


# ---------------------------------------------------------------- steps


def step_embed(cfg=config, device: str | None = None) -> list:
    """ConvNeXt-Tiny embedding caches (label-free; resumes per family)."""
    require_frozen_or_synthetic(cfg, "run_v12")
    check_config(cfg)
    return embeddings_v12.run(device, cfg)


def preflight(cfg=config) -> dict:
    """Check every v12 input before anything is fit; counts only, no metric."""
    require_frozen_or_synthetic(cfg, "run_v12")
    check_config(cfg)
    e = cfg.score_v12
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
        want = (e.expected_n_primary, e.expected_n_happy, e.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != e.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{e.expected_majority}. Stop."
            )
    s_all = scores(ctx, ctx.full, cfg)
    label_sad = ctx.is_sad(ctx.full, cfg)
    wrong_side = int(((s_all > cfg.labeling.cutoff) & label_sad).sum()) + int(
        ((s_all < cfg.labeling.cutoff) & ~label_sad).sum()
    )
    if wrong_side:
        raise ValueError(
            f"{wrong_side} labels disagree with total_score vs cutoff "
            f"{cfg.labeling.cutoff}; v12's decision rule assumes low score = SAD"
        )
    folds = {}
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        folds[fold] = {
            "n_train": len(train),
            "n_train_middle_band": len(set(train) & ctx.middle()),
            "n_test": len(test),
            "n_test_sad": int(ctx.is_sad(test, cfg).sum()),
        }
    dims = {p: embedding_matrix(p, ctx.full, cfg).shape[1] for p in e.feature_prefixes}
    summary = {
        "analysis": e.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_labeled": len(ctx.full),
        "n_primary": n,
        "n_primary_happy": n_happy,
        "n_primary_sad": n_sad,
        "majority": round(majority, 4),
        "n_middle_band": len(ctx.middle()),
        "score_range": [float(s_all.min()), float(s_all.max())],
        "cutoff": cfg.labeling.cutoff,
        "feature_dims": dims,
        "folds": folds,
        "headline": "/".join(e.headline),
        "n_permutations": e.n_permutations,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


def fold_predictions(fold, ctx, mats, cfg=config) -> tuple:
    """(prediction frames, fit-detail rows) of one outer fold."""
    e = cfg.score_v12
    train, test = fold_sets(fold, ctx)
    y_score = scores(ctx, train, cfg)
    y_sad = ctx.is_sad(train, cfg).astype(int)
    frames, details = [], []
    for prefix in e.feature_prefixes:
        X = mats[prefix]
        Xtr = X.loc[train].to_numpy(dtype=float)
        Xte = X.loc[test].to_numpy(dtype=float)
        prob, pipe, sd = ridge_prob(Xtr, y_score, Xte, fold, cfg)
        fs = feature_set(prefix)
        frames.append(_pred_rows(e.ridge_model, fs, fold, test, prob, ctx, cfg))
        details.append(
            {
                "fold": fold,
                "feature_set": fs,
                "n_train": len(train),
                "n_test": len(test),
                "pca_components": int(pipe.named_steps["pca"].n_components_),
                "ridge_alpha": float(pipe.named_steps["ridge"].alpha_),
                "sd_train": sd,
            }
        )
        prob = lr_prob(Xtr, y_sad, Xte, fold, cfg)
        frames.append(_pred_rows(e.lr_model, fs, fold, test, prob, ctx, cfg))
    return frames, details


def step_fit(cfg=config) -> Path:
    """predictions.csv (4 rows) and fit_details.csv. No metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    mats = {
        p: embedding_matrix(p, ctx.full, cfg) for p in cfg.score_v12.feature_prefixes
    }
    frames, details = [], []
    for fold in range(cfg.cv.n_splits):
        began = time.perf_counter()
        f, d = fold_predictions(fold, ctx, mats, cfg)
        frames += f
        details += d
        print(f"fit fold {fold}: {time.perf_counter() - began:.1f} s", flush=True)
    preds = v9._sorted_rows(pd.concat(frames, ignore_index=True))
    v3.write_part(pd.DataFrame(details), out / "fit_details.csv")
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    read_predictions(cfg)
    print(f"fit: {len(v12_rows(cfg))} v12 rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.score_v12.analysis,
        str(path),
        cfg,
    )


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion, paired; no metric printed."""
    out = _start(cfg)
    e = cfg.score_v12
    preds = evaluator.analysis_frame(read_predictions(cfg), e.analysis)
    result = evaluator.evaluate(preds, cfg)
    written = []
    for name, table in (
        ("metrics.csv", result.comparison),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table.to_csv(path, index=False)
        written.append(path)
    a = result.groups[(e.analysis, *e.headline)]
    b = result.groups[(e.analysis, *e.paired_reference)]
    delta, lo, hi = evaluator.paired_diff_ci(
        a, b, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
    )
    path = out / "paired.csv"
    pd.DataFrame(
        [
            {
                "role": "descriptive",
                "model": "/".join(e.headline),
                "reference": "/".join(e.paired_reference),
                "delta_macro_f1": delta,
                "ci_low": lo,
                "ci_high": hi,
            }
        ]
    ).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _plan(ctx, cfg=config) -> list:
    """Per fold: (fold, X_train, X_test, y_score, y_sad_train, y_sad_test)."""
    prefix = cfg.score_v12.headline[1].removesuffix("_concat")
    X = embedding_matrix(prefix, ctx.full, cfg)
    plan = []
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        plan.append(
            (
                fold,
                X.loc[train].to_numpy(dtype=float),
                X.loc[test].to_numpy(dtype=float),
                scores(ctx, train, cfg),
                ctx.is_sad(test, cfg),
            )
        )
    return plan


def null_draw(perm: int, plan: list, cfg=config) -> tuple:
    """(macro-F1, accuracy) of the headline in one draw: training scores
    shuffled per fold with permutation_seed(seed, perm, fold) (labels move
    with them, so each respondent's score-label pair stays whole); test
    labels true."""
    probs, truth = [], []
    for fold, Xtr, Xte, y_score, y_test in plan:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        shuffled = y_score[rng.permutation(len(y_score))]
        prob, _, _ = ridge_prob(Xtr, shuffled, Xte, fold, cfg)
        probs.append(prob)
        truth.append(y_test)
    return v9._scores(np.concatenate(truth).astype(bool), np.concatenate(probs), cfg)


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def null_distribution(ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy; chunked, resumable."""
    e = cfg.score_v12
    final, n = null_path(cfg), e.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    plan = _plan(ctx, cfg)
    step, total_began = e.permutation_chunk, time.perf_counter()
    for start in range(0, n, step):
        path = chunk_path(start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, plan, cfg) for k in draws
        )
        v9._save_npy(np.asarray(values, dtype=float), path)
        took = time.perf_counter() - began
        left = (n - draws[-1] - 1) / max(len(draws), 1) * took
        print(
            f"draws {start}-{draws[-1]} in {took:.1f} s; about {left / 60:.1f} "
            f"min left ({(time.perf_counter() - total_began) / 60:.1f} min so far)",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(s, cfg)) for s in range(0, n, step)])
    v9._save_npy(null, final)
    return null


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    """Null distribution of the headline only; p for macro-F1 and accuracy."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    model, row = cfg.score_v12.headline
    preds = read_predictions(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == row)]
    obs_f1, obs_acc = v9._scores(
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
    """Accuracy with bootstrap CI per v12 row; majority and target dashed."""
    labels = [f"{m}/{f}" for m, f in zip(table["model"], table["feature_set"])]
    y = np.arange(len(table))[::-1]
    acc = table["accuracy"].to_numpy()
    err = np.vstack([acc - table["accuracy_ci_low"], table["accuracy_ci_high"] - acc])
    fig, ax = plt.subplots(figsize=(7.0, 0.6 * len(table) + 1.4))
    ax.errorbar(acc, y, xerr=err, fmt="o", color="#2a6fbb", capsize=3)
    ax.axvline(majority, color="#888888", ls="--", lw=1)
    ax.text(majority, y.max() + 0.6, " majority", color="#666666", fontsize=8)
    target = cfg.score_v12.target_accuracy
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
    """results/final/EXPLORATORY_v12.txt and fig_v12_rows.png."""
    out = _start(cfg)
    e = cfg.score_v12
    names = (
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
        "fit_details.csv",
    )
    for name in names:
        if not (out / name).is_file():
            raise FileNotFoundError(f"{out / name} not found; run the earlier steps")
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv").iloc[0]
    perm = pd.read_csv(out / "permutation.csv").iloc[0]
    details = pd.read_csv(out / "fit_details.csv")

    def row_of(model, fs):
        hit = metrics[(metrics["model"] == model) & (metrics["feature_set"] == fs)]
        if hit.empty:
            raise ValueError(f"{model}/{fs} missing from metrics.csv")
        return hit.iloc[0]

    order = v12_rows(cfg)
    table = pd.DataFrame([row_of(m, f) for m, f in order])
    head = row_of(*e.headline)
    n, n_sad = int(head["n_participants"]), int(head["n_sad"])
    majority = max(n_sad, n - n_sad) / n
    hd = details[details["feature_set"] == e.headline[1]].sort_values("fold")
    lines = [
        REPORT_HEADER,
        "EMHA v12 -- score regression on frozen ConvNeXt-Tiny embeddings",
        "",
        "1. Data and setting",
        f" test: the primary set, n = {n} (SAD {n_sad}, HAPPY {n - n_sad}); "
        f"majority {majority:.3f}",
        " training per fold: every labeled respondent outside the fold (middle "
        "band included)",
        f" target: {e.score_column} (verbatim); SAD when predicted score <= cutoff "
        f"{cfg.labeling.cutoff:g}",
        f" ridge: scaler -> PCA ({cfg.embedding.pca_components}) -> RidgeCV over "
        f"{len(e.ridge_alphas)} alphas (leave-one-out); chosen alpha per fold: "
        + ", ".join(f"{a:g}" for a in hd["ridge_alpha"]),
        "",
        f"2. Pre-declared headline: {'/'.join(e.headline)}",
        f" {_metric_line(head)}; majority (evaluator, training-fold) "
        f"{head['majority_baseline']:.3f}",
        f" permutation test (N = {int(perm['n'])}, seed {int(perm['seed'])}):",
        f"  macro-F1 p = {perm['p_macro_f1']:.4f} (null mean "
        f"{perm['null_mean_macro_f1']:.3f})",
        f"  accuracy p = {perm['p_accuracy']:.4f} (null mean "
        f"{perm['null_mean_accuracy']:.3f})",
        " per fold (macro-F1 / accuracy / n):",
    ]
    hm, hf = e.headline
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
    lines += ["", "3. The 2 x 2 (descriptive except the headline)"]
    for (m, f), (_, r) in zip(order, table.iterrows()):
        tag = " HEADLINE" if (m, f) == tuple(e.headline) else ""
        lines.append(f" {m}/{f}: {_metric_line(r)}{tag}")
    lines += [
        "",
        "4. Paired macro-F1 difference (descriptive)",
        f" {paired['model']} - {paired['reference']}: {paired['delta_macro_f1']:+.3f} "
        f"[{paired['ci_low']:+.3f}, {paired['ci_high']:+.3f}]",
        "",
        "5. Earlier results on the primary set (quoted, not recomputed)",
        f" {e.earlier_results}",
        "",
        "6. How to read it (plan section 5, written before any v12 number)",
        f" Compare accuracy with the majority baseline {majority:.3f} and with the",
        " earlier results above. A p below 0.05 shows a signal; it does not show",
        f" the {e.target_accuracy:.0%} target. A gain in the 2 x 2 is descriptive.",
        "",
        f"7. Limitations. {LIMITATIONS}",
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
    tops = list(cfg.score_v12.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v12 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
        list(cfg.score_v12.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError(
            "compare FAILED: v12 changed or added files outside v12 paths"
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


def run_step(step: str, cfg=config, n_jobs: int = 1, device: str | None = None):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "embed":
        return step_embed(cfg, device)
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
    parser.add_argument("--device", default=None, help="embed step: cpu | cuda")
    args = parser.parse_args(argv)
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v12 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs, device=args.device)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
