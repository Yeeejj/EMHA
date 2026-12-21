"""
v12 -- label-free handwriting adaptation of the v1 backbone. EXPLORATORY,
post hoc, pre-registered (EVALUATION_PROTOCOL.md section 9, Deviation 15;
DOCS/plans/v12_plan.txt). Never part of the primary claim; the primary
model stays CNN-HMM v1 (run_hybrid.py). v1-v11 outputs are only read.

Per outer fold f (folds.csv unchanged; assert_no_leakage every fold):
  adapt  SimCLR on the crops of every labeled respondent outside fold f
         (src/features/adapt_v12.py; label-free; fold-f crops never seen)
  embed  the fold-f network embeds every labeled crop (512-d)
  fit    the v1 lr_embeddings/concat recipe unchanged on the primary set:
         participant mean per family, families side by side,
         run_baselines.fit_lr with PCA, seed + fold; train = primary
         outer-train, test = primary fold f
Rows: lr_v12/concat HEADLINE (the only test); lr_v12/drawing, word,
cursive descriptive. SAD when P(SAD) >= AggregateConfig.threshold. The
adapted networks are label-free, so a permutation draw only refits the
headline regression on the cached embeddings (outer-train labels shuffled
with permutation_seed(seed, draw, fold); inner folds stratified on the true
labels; test labels true).

    python -m src.analysis.run_v12 --step snapshot
    python -m src.analysis.run_v12 --step preflight
    python -m src.analysis.run_v12 --step adapt [--folds 0,1] [--device cuda]
    python -m src.analysis.run_v12 --step embed [--device cuda]
    python -m src.analysis.run_v12 --step fit
    python -m src.analysis.run_v12 --step evaluate
    python -m src.analysis.run_v12 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v12 --step report
    python -m src.analysis.run_v12 --step compare

Outputs (v12 paths only): models/adapt_v12/fold<f>.{pt,json};
results/adapt_v12/primary/ (run_config.json, embeddings/, predictions.csv,
metrics.csv, per_fold.csv, confusion.csv, references.csv, paired.csv,
permutation/, permutation.csv); results/final/EXPLORATORY_v12.txt,
fig_v12_rows.png; <output_root>/logs/v12_<step>_<UTC>.log;
<output_root>/v12_checksums_before.txt.
"""

from __future__ import annotations

import argparse
import contextlib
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
from src.analysis import run_v9 as v9
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import labels_csv_path
from src.features import adapt_v12 as adapt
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
    "preflight",
    "adapt",
    "embed",
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
SAD, HAPPY = "SAD", "HAPPY"
EXECUTION_KEYS = ("permutation_chunk", "device", "num_workers", "embed_batch_size")
REPORT_HEADER = (
    "EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 15). Not part of the "
    "primary claim; the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). "
    "One pre-declared headline (lr_v12/concat); every other row is descriptive."
)
LIMITATIONS = (
    "v12 is post hoc (Deviation 15), decided after the v1-v10 results were "
    "known; it is the twelfth look at the same respondents. Its design was "
    "fixed and pushed before any v12 code or number existed. The adaptation "
    "is label-free and never sees a test-fold crop, but it is one setting "
    "(SimCLR, 30 epochs, layer3 and layer4) chosen in advance, not a search; "
    "with only translation, brightness, contrast and blur as views the "
    "pretext task is easy and may change the features little. Only the "
    "headline is a test; the per-family rows and the paired difference are "
    "descriptive. The label is a concurrent self-report, not a diagnosis."
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    a = cfg.adapt_v12
    return cfg.paths.results_dir / a.output_subdir / a.analysis


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.adapt_v12.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.adapt_v12.log_subdir
        / f"v12_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v12 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    a = cfg.adapt_v12
    return [
        rel(output_dir(cfg)) + "/",
        rel(adapt.model_dir(cfg)) + "/",
        rel(final_dir(cfg) / a.report_name),
        rel(final_dir(cfg) / a.figure_rows),
    ]


def headline_key(cfg=config) -> tuple:
    return (cfg.adapt_v12.model, cfg.adapt_v12.headline)


def v12_rows(cfg=config) -> list:
    return [(cfg.adapt_v12.model, r) for r in cfg.adapt_v12.rows]


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    a = cfg.adapt_v12
    if set(a.rows) != {"concat", *adapt.FAMILIES} or len(a.rows) != 4:
        raise ValueError("V12Config.rows must be concat, drawing, word and cursive")
    if a.headline not in a.rows:
        raise ValueError(f"headline {a.headline!r} is not a v12 row")
    if a.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V12Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if a.seed != cfg.training.seed:
        raise ValueError("V12Config.seed must equal TrainingConfig.seed")
    if a.analysis not in cfg.evaluation.analyses:
        raise ValueError(f"analysis {a.analysis!r} is not an evaluator analysis")
    if a.epochs < 1 or a.batch_size < 2:
        raise ValueError("V12Config needs epochs >= 1 and batch_size >= 2")
    if not 0.0 <= a.translate_frac < 0.5:
        raise ValueError("V12Config.translate_frac must be in [0, 0.5)")
    if a.temperature <= 0:
        raise ValueError("V12Config.temperature must be > 0")
    known = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}
    if not set(a.trainable_layers) <= known or not a.trainable_layers:
        raise ValueError(f"trainable_layers must be a non-empty subset of {known}")


# ---------------------------------------------------------------- settings


def settings(cfg=config) -> dict:
    a = asdict(cfg.adapt_v12)
    for key in EXECUTION_KEYS:
        a.pop(key)
    return json.loads(
        json.dumps(
            {
                "adapt_v12": a,
                "augment": asdict(cfg.augment),
                "preprocessing_invert": cfg.preprocessing.invert,
                "baselines": asdict(cfg.baselines),
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "threshold": cfg.aggregate.threshold,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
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


# ---------------------------------------------------------------- folds


def fold_sets(fold: int, ctx) -> tuple:
    """(train, test) primary ids of an outer fold; never overlapping, no
    middle band (the v1 sets)."""
    train, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if (set(train) | set(test)) & ctx.middle():
        raise ValueError(f"fold {fold}: middle-band respondent in a v12 LR fold")
    return list(train), list(test)


def adaptation_crops(fold: int, ctx, cfg=config) -> tuple:
    """(adaptation crops, fold-f ids). The crops belong to labeled
    respondents outside fold f only."""
    outside, inside = adapt.adaptation_ids(fold, ctx.folds, ctx.full)
    _, test = fold_sets(fold, ctx)
    assert_no_leakage(outside, test)
    crops = adapt.read_crops(outside, cfg)
    assert_no_leakage(crops["participant_id"].astype(str).unique(), inside)
    return crops, inside


def check_record(fold: int, ctx, cfg=config) -> dict:
    """The saved adaptation record of fold f: no fold-f respondent in it."""
    path = adapt.record_path(fold, cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step adapt first")
    record = json.loads(path.read_text(encoding="utf-8"))
    outside, inside = adapt.adaptation_ids(fold, ctx.folds, ctx.full)
    if record["adaptation_ids"] != outside:
        raise RuntimeError(f"{path}: adaptation respondents differ from folds.csv")
    assert_no_leakage(record["adaptation_ids"], inside)
    return record


# ---------------------------------------------------------------- preflight


def preflight(cfg=config) -> dict:
    """Check every v12 input before anything is trained; print and return a
    summary (counts only, no metric)."""
    require_frozen_or_synthetic(cfg, "run_v12")
    check_config(cfg)
    a = cfg.adapt_v12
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
        want = (a.expected_n_primary, a.expected_n_happy, a.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != a.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{a.expected_majority}. Stop."
            )
    every = adapt.read_crops(ctx.full, cfg)
    per_family = every["task_family"].value_counts().to_dict()
    folds = {}
    for fold in range(cfg.cv.n_splits):
        crops, inside = adaptation_crops(fold, ctx, cfg)
        train, test = fold_sets(fold, ctx)
        ids = set(crops["participant_id"].astype(str))
        folds[fold] = {
            "n_adapt_respondents": len(ids),
            "n_adapt_middle_band": len(ids & ctx.middle()),
            "n_adapt_crops": int(len(crops)),
            "n_fold_respondents_excluded": len(inside),
            "n_lr_train": len(train),
            "n_test": len(test),
            "n_test_sad": int(ctx.is_sad(test, cfg).sum()),
        }
    reference = v9.reference_rows(*a.paired_reference, cfg)
    summary = {
        "analysis": a.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_labeled": len(ctx.full),
        "n_primary": n,
        "n_middle_band": len(ctx.middle()),
        "n_crops": int(len(every)),
        "crops_per_family": {k: int(v) for k, v in per_family.items()},
        "folds": folds,
        "v1_reference_found": reference is not None,
        "headline": "/".join(headline_key(cfg)),
        "epochs": a.epochs,
        "n_permutations": a.n_permutations,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


# ---------------------------------------------------------------- adapt, embed


def _fold_list(folds, cfg=config) -> list:
    every = list(range(cfg.cv.n_splits))
    if folds is None:
        return every
    folds = sorted(set(int(f) for f in folds))
    if not set(folds) <= set(every):
        raise ValueError(f"folds must be within {every}")
    return folds


def step_adapt(cfg=config, folds=None, device=None) -> list:
    """Train the label-free network of each fold (resume: done folds skip)."""
    _start(cfg)
    ctx = v5.context(cfg)
    done = []
    for fold in _fold_list(folds, cfg):
        if adapt.checkpoint_path(fold, cfg).is_file():
            check_record(fold, ctx, cfg)
            print(f"adapt fold {fold}: checkpoint exists, skipped")
            done.append(fold)
            continue
        crops, _ = adaptation_crops(fold, ctx, cfg)
        began = time.perf_counter()
        adapt.adapt_fold(fold, crops, cfg, device)
        check_record(fold, ctx, cfg)
        print(f"adapt fold {fold}: {(time.perf_counter() - began) / 60:.1f} min")
        done.append(fold)
    return done


def step_embed(cfg=config, device=None) -> list:
    """Embed every labeled crop with each fold's network (resume)."""
    _start(cfg)
    ctx = v5.context(cfg)
    every = adapt.read_crops(ctx.full, cfg)
    written = []
    for fold in range(cfg.cv.n_splits):
        check_record(fold, ctx, cfg)
        paths = [adapt.embeddings_path(fold, f, cfg) for f in adapt.FAMILIES]
        if all(p.is_file() for p in paths):
            print(f"embed fold {fold}: cached, skipped")
            written += paths
            continue
        written += adapt.embed_fold(fold, every, cfg, device)
        print(f"embed fold {fold}: {len(every)} crops")
    return written


# ---------------------------------------------------------------- fit


def fold_matrices(fold: int, ctx, cfg=config) -> tuple:
    """({row: X participants x features}, train ids, test ids)."""
    check_record(fold, ctx, cfg)
    train, test = fold_sets(fold, ctx)
    sets = adapt.participant_means(fold, cfg)
    for row, X in sets.items():
        missing = sorted(set(train + test) - set(X.index))
        if missing:
            raise ValueError(f"fold {fold} {row}: no embeddings for {missing[:5]}")
    return {r: sets[r] for r in cfg.adapt_v12.rows}, train, test


def lr_prob(X, train, test, y, fold, cfg=config, y_true=None) -> np.ndarray:
    """The v1 lr_embeddings recipe: fit_lr with PCA, seed + fold."""
    pipe = rb.fit_lr(
        X.loc[train].to_numpy(dtype=float),
        y,
        cfg,
        pca=True,
        seed=cfg.training.seed + fold,
        cv_labels=y if y_true is None else y_true,
    )
    col = list(pipe.classes_).index(1)
    return pipe.predict_proba(X.loc[test].to_numpy(dtype=float))[:, col]


def fold_probs(fold: int, ctx, cfg=config) -> tuple:
    """({row: test P(SAD)}, test ids) of one outer fold."""
    mats, train, test = fold_matrices(fold, ctx, cfg)
    y = ctx.is_sad(train, cfg).astype(int)
    return {r: lr_prob(X, train, test, y, fold, cfg) for r, X in mats.items()}, test


def _pred_rows(row, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    a = cfg.adapt_v12
    return _rows(a.analysis, a.model, row, fold, list(ids), labels, prob, ctx.middle())[
        list(PRED_COLUMNS)
    ]


def step_fit(cfg=config) -> Path:
    """predictions.csv (4 rows). No metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    frames = []
    for fold in range(cfg.cv.n_splits):
        probs, test = fold_probs(fold, ctx, cfg)
        for row in cfg.adapt_v12.rows:
            frames.append(_pred_rows(row, fold, test, probs[row], ctx, cfg))
    preds = v9._sorted_rows(pd.concat(frames, ignore_index=True))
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
        cfg.adapt_v12.analysis,
        str(path),
        cfg,
    )


# ---------------------------------------------------------------- evaluate


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion, references, paired; no metric printed."""
    out = _start(cfg)
    a = cfg.adapt_v12
    preds = evaluator.analysis_frame(read_predictions(cfg), a.analysis)
    ref = v9.reference_rows(*a.paired_reference, cfg)
    frames = [preds] + ([] if ref is None else [ref])
    result = evaluator.evaluate(pd.concat(frames, ignore_index=True), cfg)
    written = []
    comp = result.comparison
    for name, table in (
        ("metrics.csv", comp),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table[table["model"] == a.model].to_csv(path, index=False)
        written.append(path)
    ref_model, ref_fs = a.paired_reference
    is_ref = (comp["model"] == ref_model) & (comp["feature_set"] == ref_fs)
    path = out / "references.csv"
    comp[is_ref & (comp["analysis"] == a.analysis)].to_csv(path, index=False)
    written.append(path)
    row = {
        "role": "descriptive",
        "model": "/".join(headline_key(cfg)),
        "reference": "/".join(a.paired_reference),
        "delta_macro_f1": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "note": "",
    }
    head = result.groups.get((a.analysis, *headline_key(cfg)))
    if head is None:
        raise ValueError("the v12 headline was not evaluated")
    other = result.groups.get((a.analysis, *a.paired_reference))
    if other is None:
        row["note"] = v9.NO_REFERENCE
    else:
        row["delta_macro_f1"], row["ci_low"], row["ci_high"] = evaluator.paired_diff_ci(
            head, other, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
        )
    path = out / "paired.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _plan(ctx, cfg=config) -> list:
    """Per fold: (fold, X_train, X_test, y_train, y_test) of the headline."""
    head = cfg.adapt_v12.headline
    plan = []
    for fold in range(cfg.cv.n_splits):
        mats, train, test = fold_matrices(fold, ctx, cfg)
        X = mats[head]
        plan.append(
            (
                fold,
                X.loc[train],
                X.loc[test],
                ctx.is_sad(train, cfg).astype(int),
                ctx.is_sad(test, cfg).astype(int),
            )
        )
    return plan


def null_draw(perm: int, plan: list, cfg=config) -> tuple:
    """(macro-F1, accuracy) of the headline in one draw: outer-train labels
    shuffled per fold with permutation_seed(seed, perm, fold); inner folds
    stratified on the true labels; test labels true."""
    probs, truth = [], []
    for fold, X_train, X_test, y_train, y_test in plan:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        shuffled = y_train[rng.permutation(len(y_train))]
        X = pd.concat([X_train, X_test])
        probs.append(
            lr_prob(
                X,
                list(X_train.index),
                list(X_test.index),
                shuffled,
                fold,
                cfg,
                y_true=y_train,
            )
        )
        truth.append(y_test)
    return v9._scores(np.concatenate(truth).astype(bool), np.concatenate(probs), cfg)


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def null_distribution(ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy; chunked, resumable."""
    a = cfg.adapt_v12
    final, n = null_path(cfg), a.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    plan = _plan(ctx, cfg)
    step, total_began = a.permutation_chunk, time.perf_counter()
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
    model, row = headline_key(cfg)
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
    """Accuracy with bootstrap CI per row; majority and target dashed."""
    labels = [f"{m}/{f}" for m, f in zip(table["model"], table["feature_set"])]
    y = np.arange(len(table))[::-1]
    acc = table["accuracy"].to_numpy()
    err = np.vstack([acc - table["accuracy_ci_low"], table["accuracy_ci_high"] - acc])
    fig, ax = plt.subplots(figsize=(7.0, 0.6 * len(table) + 1.4))
    ax.errorbar(acc, y, xerr=err, fmt="o", color="#2a6fbb", capsize=3)
    ax.axvline(majority, color="#888888", ls="--", lw=1)
    ax.text(majority, y.max() + 0.6, " majority", color="#666666", fontsize=8)
    target = cfg.adapt_v12.target_accuracy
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


def _adaptation_lines(cfg=config) -> list:
    lines = []
    for fold in range(cfg.cv.n_splits):
        path = adapt.record_path(fold, cfg)
        r = json.loads(path.read_text(encoding="utf-8"))
        loss = r["loss_per_epoch"]
        lines.append(
            f"  fold {fold}: {len(r['adaptation_ids'])} respondents, "
            f"{r['n_crops']} crops; NT-Xent loss {loss[0]:.3f} (epoch 1) -> "
            f"{loss[-1]:.3f} (epoch {len(loss)})"
        )
    return lines


def step_report(cfg=config) -> Path:
    """results/final/EXPLORATORY_v12.txt and fig_v12_rows.png."""
    out = _start(cfg)
    a = cfg.adapt_v12
    names = (
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "references.csv",
        "paired.csv",
        "permutation.csv",
    )
    for name in names:
        if not (out / name).is_file():
            raise FileNotFoundError(f"{out / name} not found; run the earlier steps")
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    refs = pd.read_csv(out / "references.csv")
    paired = pd.read_csv(out / "paired.csv").iloc[0]
    perm = pd.read_csv(out / "permutation.csv").iloc[0]

    def row_of(model, fs):
        hit = metrics[(metrics["model"] == model) & (metrics["feature_set"] == fs)]
        if hit.empty:
            raise ValueError(f"{model}/{fs} missing from metrics.csv")
        return hit.iloc[0]

    order = v12_rows(cfg)
    table = pd.DataFrame([row_of(m, f) for m, f in order])
    head = row_of(*headline_key(cfg))
    majority = float(head["majority_baseline"])
    lines = [
        REPORT_HEADER,
        "EMHA v12 -- label-free handwriting adaptation of the v1 backbone",
        "",
        "1. Data and setting",
        f" primary set n = {int(head['n_participants'])} (SAD "
        f"{int(head['n_sad'])}, HAPPY {int(head['n_happy'])}); folds.csv unchanged",
        f" adaptation: SimCLR (NT-Xent, temperature {a.temperature}), "
        f"{a.epochs} epochs, batch {a.batch_size}, "
        f"trainable {', '.join(a.trainable_layers)}; label-free, on the crops of "
        "respondents outside each fold (middle band included)",
        *_adaptation_lines(cfg),
        " classifier: the v1 lr_embeddings/concat recipe unchanged",
        "",
        f"2. Pre-declared headline: {'/'.join(headline_key(cfg))}",
        f" {_metric_line(head)}; majority baseline {majority:.3f}",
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
    lines += ["", "3. All v12 rows (descriptive except the headline)"]
    for (m, f), (_, r) in zip(order, table.iterrows()):
        tag = " HEADLINE" if (m, f) == headline_key(cfg) else ""
        lines.append(f" {m}/{f}: {_metric_line(r)}{tag}")
    lines += ["", "4. v1 reference (saved predictions, read only)"]
    if refs.empty:
        lines.append(f" {'/'.join(a.paired_reference)}: {v9.NO_REFERENCE}")
    else:
        lines.append(f" {'/'.join(a.paired_reference)}: {_metric_line(refs.iloc[0])}")
    if pd.isna(paired["delta_macro_f1"]):
        lines.append(f" paired macro-F1 difference: {v9.NO_REFERENCE}")
    else:
        lines.append(
            f" paired macro-F1 difference {paired['model']} - "
            f"{paired['reference']}: {paired['delta_macro_f1']:+.3f} "
            f"[{paired['ci_low']:+.3f}, {paired['ci_high']:+.3f}] (descriptive)"
        )
    lines += [
        "",
        "5. How to read it (plan, written before any v12 number)",
        " Compare with the majority baseline and with v1 on the same respondents.",
        " A paired difference whose CI includes 0 means adaptation did not change",
        f" v1's result measurably. The {a.target_accuracy:.0%} figure is the "
        "brief's target, not a decision rule.",
        "",
        f"6. Limitations. {LIMITATIONS}",
    ]
    final = final_dir(cfg)
    final.mkdir(parents=True, exist_ok=True)
    path = final / a.report_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_rows(table, majority, final / a.figure_rows, cfg)
    print(f"Written: {path}")
    print(f"Written: {final / a.figure_rows}")
    return path


# ---------------------------------------------------------------- snapshot


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.adapt_v12.snapshot_tops)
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
        list(cfg.adapt_v12.snapshot_tops),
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


class _Tee(v9._Tee):
    """v9's tee, but silent once the log is closed (its __del__ flushes at
    interpreter exit, after the log file is gone)."""

    def flush(self):
        for s in self.streams:
            if not s.closed:
                s.flush()


def run_step(step: str, cfg=config, n_jobs: int = 1, folds=None, device=None):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "preflight":
        return preflight(cfg)
    if step == "adapt":
        return step_adapt(cfg, folds, device)
    if step == "embed":
        return step_embed(cfg, device)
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
    parser.add_argument("--folds", default=None, help="adapt only, e.g. 0,1")
    parser.add_argument("--device", default=None, help="cpu | cuda (default auto)")
    args = parser.parse_args(argv)
    folds = None if args.folds is None else args.folds.split(",")
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v12 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, args.n_jobs, folds, args.device)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
