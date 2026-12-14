"""
v11 -- extreme groups (20% per tail) with the two-level CNN-HMM. EXPLORATORY,
post hoc, pre-registered (EVALUATION_PROTOCOL.md section 9, Deviation 13;
DOCS/plans/v11_plan.txt). Never part of the primary claim; the primary
model stays CNN-HMM v1 (run_hybrid.py). v1-v10 outputs are only read.

Extreme set E (label-free selection by score): all labeled respondents with
total_score at or below the V11Config.tail_fraction quantile (numpy
"lower") or at or above the 1 - tail_fraction quantile ("higher"), ties
included. Every low respondent must be SAD, every high respondent HAPPY,
and no respondent of E may be in the middle band (so E is a subset of the
primary set and the predictions carry analysis "primary").

Per outer fold f (folds.csv unchanged; assert_no_leakage every fold):
  train = every labeled respondent with outer_fold != f (middle band and
          non-extreme respondents included)
  test  = the respondents of E with outer_fold == f
Rows:
  cnn_hmm_v11/combined  HEADLINE (the only test): the v9 recipe unchanged
                        (run_v9.compute_features, HMMV9Config, residual
                        variant; fit_lr without PCA per part; within =
                        mean(word, cursive), combined = mean(within, across))
  cnn_hmm_v11/within, cnn_hmm_v11/across   descriptive
  lr_v11/emb_concat     descriptive: the v1 lr_embeddings/concat recipe
                        (fit_lr with PCA) on the same respondents
SAD when P(SAD) >= AggregateConfig.threshold. Everything before the
logistic regressions is label-free, so a permutation draw refits only the
three CNN-HMM regressions on the cached features (training labels shuffled
with permutation_seed(seed, draw, fold); inner folds stratified on the true
labels; test labels true).

    python -m src.analysis.run_v11 --step snapshot
    python -m src.analysis.run_v11 --step preflight
    python -m src.analysis.run_v11 --step fit [--n-jobs -1]
    python -m src.analysis.run_v11 --step evaluate
    python -m src.analysis.run_v11 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v11 --step report
    python -m src.analysis.run_v11 --step compare

Outputs (v11 paths only): results/extreme_v11/primary/ (run_config.json,
selection.csv, features/*.npz + .json, predictions.csv, metrics.csv,
per_fold.csv, confusion.csv, paired.csv, permutation/, permutation.csv);
results/final/EXPLORATORY_v11.txt, fig_v11_rows.png;
<output_root>/logs/v11_<step>_<UTC>.log; <output_root>/v11_checksums_before.txt.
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
from src.analysis import run_v9 as v9
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import labels_csv_path
from src.features import columns_v9
from src.models import hmm_v9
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
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
PARTS = v9.PARTS
SAD, HAPPY = "SAD", "HAPPY"
EXECUTION_KEYS = ("permutation_chunk",)
REPORT_HEADER = (
    "EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 13). Not part of the "
    "primary claim; the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). "
    "One pre-declared headline (cnn_hmm_v11/combined); every other row is "
    "descriptive."
)
LIMITATIONS = (
    "v11 is post hoc (Deviation 13), decided after the v1-v10 results were "
    "known; it is the eleventh look at the same respondents and the second "
    "extreme-groups analysis (v5 H2 was the first). Its design was fixed and "
    "pushed before any v11 code or number existed. Accuracy on E describes "
    "clearly happy and clearly sad respondents only, not the whole sample; "
    "selecting the extremes of the score makes the two groups easier to "
    "separate than respondents near the cutoff, so it overstates how the "
    "model would do on everyone. The 0.70 target (Deviation 1) was set for "
    "the primary set. Only the headline is a test; within, across and "
    "lr_v11/emb_concat are descriptive. The label is a concurrent "
    "self-report, not a diagnosis."
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    e = cfg.extreme_v11
    return cfg.paths.results_dir / e.output_subdir / e.analysis


def features_path(part: str, fold: int, cfg=config) -> Path:
    return output_dir(cfg) / "features" / f"{part}_res_fold{fold}.npz"


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.extreme_v11.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.extreme_v11.log_subdir
        / f"v11_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v11 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    e = cfg.extreme_v11
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / e.report_name),
        rel(final_dir(cfg) / e.figure_rows),
    ]


def headline_key(cfg=config) -> tuple:
    return (cfg.extreme_v11.model, cfg.extreme_v11.headline)


def lr_key(cfg=config) -> tuple:
    return (cfg.extreme_v11.lr_model, cfg.extreme_v11.lr_feature_set)


def v11_rows(cfg=config) -> list:
    e = cfg.extreme_v11
    return [(e.model, r) for r in e.rows] + [lr_key(cfg)]


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    e = cfg.extreme_v11
    if not 0.0 < e.tail_fraction < 0.5:
        raise ValueError("V11Config.tail_fraction must be in (0, 0.5)")
    if set(e.rows) != {"combined", "within", "across"} or len(e.rows) != 3:
        raise ValueError("V11Config.rows must be combined, within and across")
    if e.headline not in e.rows:
        raise ValueError(f"headline {e.headline!r} is not a v11 row")
    if e.embedding_prefix != cfg.hmm_v9.embedding_prefix:
        raise ValueError("v11 reads v9's embedding caches: prefixes must match")
    if e.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V11Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if e.seed != cfg.training.seed:
        raise ValueError("V11Config.seed must equal TrainingConfig.seed")
    if e.analysis not in cfg.evaluation.analyses:
        raise ValueError(f"analysis {e.analysis!r} is not an evaluator analysis")
    v9.check_config(cfg)


# ---------------------------------------------------------------- settings


def _input_files(cfg=config) -> list:
    emb = cfg.paths.results_dir / cfg.embedding.output_subdir
    files = [emb / f"{cfg.extreme_v11.embedding_prefix}_{f}.npz" for f in rb.FAMILIES]
    files += [columns_v9.columns_path(f, cfg) for f in cfg.hmm_v9.column_families]
    return files


def settings(cfg=config) -> dict:
    e = asdict(cfg.extreme_v11)
    for key in EXECUTION_KEYS:
        e.pop(key)
    h = asdict(cfg.hmm_v9)
    for key in v9.EXECUTION_KEYS:
        h.pop(key)
    return json.loads(
        json.dumps(
            {
                "extreme_v11": e,
                "hmm_v9": h,
                "hmm_config": asdict(hmm_v9.hmm_config(cfg)),
                "baselines": asdict(cfg.baselines),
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
                f"{path} records different settings ({changed}); v11 runs once "
                "(Deviation 13). Log an addendum under Deviation 13 before any "
                "rerun; never delete the existing v11 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v11")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- selection


def extreme_groups(ctx, cfg=config) -> tuple:
    """(low ids, high ids) of E from labels.csv total_score only (no model
    output); ties at a boundary are included."""
    q = cfg.extreme_v11.tail_fraction
    scores = pd.Series(
        ctx.column(v5.SCORE_COLUMN, ctx.full).astype(float), index=list(ctx.full)
    )
    lo = np.quantile(scores.to_numpy(), q, method="lower")
    hi = np.quantile(scores.to_numpy(), 1 - q, method="higher")
    low = sorted(scores.index[scores <= lo])
    high = sorted(scores.index[scores >= hi])
    if set(low) & set(high):
        raise ValueError("the low and high tails overlap; too few distinct scores")
    label = ctx.labels[cfg.labeling.label_column]
    if (label.loc[low] != SAD).any() or (label.loc[high] != HAPPY).any():
        raise ValueError(
            "an extreme tail crosses the label cutoff: every low respondent must "
            "be SAD and every high respondent HAPPY (Deviation 13)"
        )
    if set(low + high) & ctx.middle():
        raise ValueError("the extreme set contains middle-band respondents")
    return low, high


def selection_table(ctx, cfg=config) -> pd.DataFrame:
    low, high = extreme_groups(ctx, cfg)
    ids = sorted(low + high)
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    return pd.DataFrame(
        {
            "participant_id": ids,
            "tail": ["low" if p in set(low) else "high" for p in ids],
            "total_score": ctx.column(v5.SCORE_COLUMN, ids),
            "label": ctx.column(cfg.labeling.label_column, ids),
            "outer_fold": fold_of.loc[ids].to_numpy(),
        }
    )


def fold_sets(fold: int, ctx, extreme: list) -> tuple:
    """(train, test) of an outer fold: every labeled respondent outside the
    fold trains; the fold's extreme respondents test. Never overlapping."""
    train, _ = fold_ids(ctx.folds, fold, ctx.full)
    _, test = fold_ids(ctx.folds, fold, extreme)
    assert_no_leakage(train, test)
    if not set(test) <= set(extreme):
        raise ValueError(f"fold {fold}: a test respondent is not in E")
    return list(train), list(test)


# ---------------------------------------------------------------- features


def fold_features(part, fold, train, test, data, cfg=config, n_jobs=1) -> dict:
    """Cached label-free features of one part (resume); computed with the v9
    recipe on this fold's training respondents only."""
    path = features_path(part, fold, cfg)
    if path.is_file():
        feats = v9.load_features(path)
        if list(feats["X_train"].index) != [str(p) for p in train] or list(
            feats["X_test"].index
        ) != [str(p) for p in test]:
            raise RuntimeError(f"{path}: respondents differ from the v11 fold")
        return feats
    began = time.perf_counter()
    feats = v9.compute_features(part, "res", fold, train, test, data, cfg, n_jobs)
    v9.save_features(feats, path)
    print(
        f"  features {part} fold {fold}: {time.perf_counter() - began:.1f} s",
        flush=True,
    )
    return feats


def embedding_matrix(ids: list, cfg=config) -> pd.DataFrame:
    """The v1 lr_embeddings/concat matrix for ids."""
    emb = rb._embedding_sets(cfg, cfg.extreme_v11.embedding_prefix, rb.FAMILIES)
    if emb is None:
        raise FileNotFoundError(
            f"{cfg.extreme_v11.embedding_prefix}_*.npz missing; "
            "run src.features.embeddings"
        )
    X = emb["concat"]
    missing = sorted(set(ids) - set(X.index))
    if missing:
        raise ValueError(f"no embeddings for {len(missing)} respondents: {missing[:5]}")
    X = X.loc[list(ids)]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("non-finite embedding values")
    return X


def lr_embeddings_prob(X, train, test, y, fold, cfg=config) -> np.ndarray:
    pipe = rb.fit_lr(
        X.loc[train].to_numpy(dtype=float),
        y,
        cfg,
        pca=True,
        seed=cfg.training.seed + fold,
        cv_labels=y,
    )
    col = list(pipe.classes_).index(1)
    return pipe.predict_proba(X.loc[test].to_numpy(dtype=float))[:, col]


def _pred_rows(model, fs, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    return _rows(
        cfg.extreme_v11.analysis, model, fs, fold, list(ids), labels, prob, ctx.middle()
    )[list(PRED_COLUMNS)]


# ---------------------------------------------------------------- preflight


def preflight(cfg=config) -> dict:
    """Check every v11 input before anything is fit; print and return a
    summary (counts only, no metric)."""
    require_frozen_or_synthetic(cfg, "run_v11")
    check_config(cfg)
    e = cfg.extreme_v11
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
    sel = selection_table(ctx, cfg)
    extreme = list(sel["participant_id"])
    folds = {}
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx, extreme)
        folds[fold] = {
            "n_train": len(train),
            "n_train_middle_band": len(set(train) & ctx.middle()),
            "n_test": len(test),
            "n_test_sad": int(ctx.is_sad(test, cfg).sum()),
        }
        if not test:
            raise ValueError(f"fold {fold} has no extreme respondent")
    data = v9.load_data(ctx.full, cfg)
    lengths = {}
    for part in PARTS:
        lens = np.array([len(s) for s in data[part].values()])
        lengths[part] = {
            "n_sequences": int(len(lens)),
            "length_min": int(lens.min()),
            "length_max": int(lens.max()),
        }
        if lens.min() < cfg.hmm_v9.n_states:
            raise ValueError(f"{part}: a sequence is shorter than n_states")
    embedding_matrix(ctx.full, cfg)
    n_e = len(extreme)
    e_sad = int((sel["label"] == SAD).sum())
    summary = {
        "analysis": e.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_labeled": len(ctx.full),
        "n_primary": n,
        "n_middle_band": len(ctx.middle()),
        "tail_fraction": e.tail_fraction,
        "n_extreme": n_e,
        "n_low_sad": int((sel["tail"] == "low").sum()),
        "n_high_happy": int((sel["tail"] == "high").sum()),
        "low_scores": [
            float(sel.loc[sel["tail"] == "low", "total_score"].min()),
            float(sel.loc[sel["tail"] == "low", "total_score"].max()),
        ],
        "high_scores": [
            float(sel.loc[sel["tail"] == "high", "total_score"].min()),
            float(sel.loc[sel["tail"] == "high", "total_score"].max()),
        ],
        "extreme_majority": round(max(e_sad, n_e - e_sad) / n_e, 4),
        "folds": folds,
        "sequences": lengths,
        "headline": "/".join(headline_key(cfg)),
        "n_permutations": e.n_permutations,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


# ---------------------------------------------------------------- fit


def fold_probs(fold, ctx, extreme, data, X_emb, cfg=config, n_jobs=1) -> tuple:
    """({row: test P(SAD)}, test ids) of one outer fold."""
    train, test = fold_sets(fold, ctx, extreme)
    y = ctx.is_sad(train, cfg).astype(int)
    probs = {}
    for part in PARTS:
        feats = fold_features(part, fold, train, test, data, cfg, n_jobs)
        pipe = v9.lr_fit(feats["X_train"], y, fold, cfg)
        probs[part] = v9.prob_sad(pipe, feats["X_test"])
    fused = v9.combine(probs)
    rows = {"combined": fused["combined"], "within": fused["within"]}
    rows["across"] = probs["across"]
    rows["lr"] = lr_embeddings_prob(X_emb, train, test, y, fold, cfg)
    return rows, test


def step_fit(cfg=config, n_jobs: int = 1) -> Path:
    """selection.csv and predictions.csv (4 rows). No metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    sel = selection_table(ctx, cfg)
    v3.write_part(sel, out / "selection.csv")
    extreme = list(sel["participant_id"])
    data = v9.load_data(ctx.full, cfg)
    X_emb = embedding_matrix(ctx.full, cfg)
    e = cfg.extreme_v11
    frames = []
    for fold in range(cfg.cv.n_splits):
        began = time.perf_counter()
        rows, test = fold_probs(fold, ctx, extreme, data, X_emb, cfg, n_jobs)
        for row in e.rows:
            frames.append(_pred_rows(e.model, row, fold, test, rows[row], ctx, cfg))
        frames.append(_pred_rows(*lr_key(cfg), fold, test, rows["lr"], ctx, cfg))
        print(f"fit fold {fold}: {time.perf_counter() - began:.1f} s", flush=True)
    preds = v9._sorted_rows(pd.concat(frames, ignore_index=True))
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    read_predictions(cfg)
    print(f"fit: {len(v11_rows(cfg))} v11 rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.extreme_v11.analysis,
        str(path),
        cfg,
    )


def read_selection(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "selection.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return pd.read_csv(path, dtype={"participant_id": str})


# ---------------------------------------------------------------- evaluate


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion, paired; no metric printed."""
    out = _start(cfg)
    e = cfg.extreme_v11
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
    a = result.groups[(e.analysis, *headline_key(cfg))]
    b = result.groups[(e.analysis, *lr_key(cfg))]
    delta, lo, hi = evaluator.paired_diff_ci(
        a, b, "macro_f1", cfg.evaluation.n_bootstrap, cfg.training.seed
    )
    path = out / "paired.csv"
    pd.DataFrame(
        [
            {
                "role": "descriptive",
                "model": "/".join(headline_key(cfg)),
                "reference": "/".join(lr_key(cfg)),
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


def _plan(ctx, extreme: list, cfg=config) -> list:
    """Per fold: (fold, {part: cached features}, y_train, y_test)."""
    plan = []
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx, extreme)
        feats = {}
        for part in PARTS:
            path = features_path(part, fold, cfg)
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found; run --step fit first")
            feats[part] = v9.load_features(path)
            if list(feats[part]["X_train"].index) != [str(p) for p in train]:
                raise RuntimeError(f"{path}: respondents differ from the v11 fold")
        plan.append(
            (
                fold,
                feats,
                ctx.is_sad(train, cfg).astype(int),
                ctx.is_sad(test, cfg).astype(int),
            )
        )
    return plan


def null_draw(perm: int, plan: list, cfg=config) -> tuple:
    """(macro-F1, accuracy) of the headline in one draw: training labels
    shuffled per fold with permutation_seed(seed, perm, fold), the same for
    all three parts; inner folds stratified on the true labels; test labels
    true."""
    head = cfg.extreme_v11.headline
    probs, truth = [], []
    for fold, feats, y_train, y_test in plan:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        shuffled = y_train[rng.permutation(len(y_train))]
        part_probs = {
            part: v9.prob_sad(
                v9.lr_fit(f["X_train"], shuffled, fold, cfg, y_true=y_train),
                f["X_test"],
            )
            for part, f in feats.items()
        }
        fused = v9.combine(part_probs)
        probs.append(fused[head] if head in fused else part_probs[head])
        truth.append(y_test)
    return v9._scores(np.concatenate(truth).astype(bool), np.concatenate(probs), cfg)


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def null_distribution(ctx, extreme, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy; chunked, resumable."""
    e = cfg.extreme_v11
    final, n = null_path(cfg), e.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    plan = _plan(ctx, extreme, cfg)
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
    extreme = list(read_selection(cfg)["participant_id"])
    model, row = headline_key(cfg)
    preds = read_predictions(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == row)]
    obs_f1, obs_acc = v9._scores(
        (part["label"] == SAD).to_numpy(), part["prob_sad"].to_numpy(), cfg
    )
    null = null_distribution(ctx, extreme, cfg, n_jobs)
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
    """Accuracy with bootstrap CI per v11 row; majority of E and target dashed."""
    labels = [f"{m}/{f}" for m, f in zip(table["model"], table["feature_set"])]
    y = np.arange(len(table))[::-1]
    acc = table["accuracy"].to_numpy()
    err = np.vstack([acc - table["accuracy_ci_low"], table["accuracy_ci_high"] - acc])
    fig, ax = plt.subplots(figsize=(7.0, 0.6 * len(table) + 1.4))
    ax.errorbar(acc, y, xerr=err, fmt="o", color="#2a6fbb", capsize=3)
    ax.axvline(majority, color="#888888", ls="--", lw=1)
    ax.text(majority, y.max() + 0.6, " majority of E", color="#666666", fontsize=8)
    target = cfg.extreme_v11.target_accuracy
    ax.axvline(target, color="#bb3a2a", ls=":", lw=1)
    ax.text(target, y.max() + 0.6, " brief target", color="#bb3a2a", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.3, 0.9)
    ax.set_xlabel("accuracy on the extreme set E (95% bootstrap CI)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def step_report(cfg=config) -> Path:
    """results/final/EXPLORATORY_v11.txt and fig_v11_rows.png."""
    out = _start(cfg)
    e, h = cfg.extreme_v11, cfg.hmm_v9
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
    paired = pd.read_csv(out / "paired.csv").iloc[0]
    perm = pd.read_csv(out / "permutation.csv").iloc[0]
    sel = read_selection(cfg)
    n_e = len(sel)
    n_sad = int((sel["label"] == SAD).sum())
    majority = max(n_sad, n_e - n_sad) / n_e
    low = sel[sel["tail"] == "low"]
    high = sel[sel["tail"] == "high"]

    def row_of(model, fs):
        hit = metrics[(metrics["model"] == model) & (metrics["feature_set"] == fs)]
        if hit.empty:
            raise ValueError(f"{model}/{fs} missing from metrics.csv")
        return hit.iloc[0]

    order = v11_rows(cfg)
    table = pd.DataFrame([row_of(m, f) for m, f in order])
    head = row_of(*headline_key(cfg))
    names = {
        "combined": "mean of within and across",
        "within": "mean of word and cursive",
        "across": "24 task embeddings in form order",
        e.lr_feature_set: "v1 lr_embeddings/concat recipe",
    }
    lines = [
        REPORT_HEADER,
        f"EMHA v11 -- extreme groups ({e.tail_fraction:.0%} per tail) with the "
        "two-level CNN-HMM",
        "",
        "1. Data and setting",
        f" extreme set E: {n_e} respondents (low tail {len(low)} SAD, total_score "
        f"{low['total_score'].min():g}-{low['total_score'].max():g}; high tail "
        f"{len(high)} HAPPY, total_score {high['total_score'].min():g}-"
        f"{high['total_score'].max():g}); tail_fraction {e.tail_fraction}",
        f" majority rate of E {majority:.3f} (the baseline to beat here, not 0.544)",
        " training per fold: every labeled respondent outside the fold (middle "
        "band and non-extreme respondents included); test: E in the fold",
        f" CNN-HMM: the v9 recipe unchanged (residual frames, {h.n_states} "
        f"states, {h.pca_components} PCA components, {h.covariance_type}, "
        f"{h.topology}, {h.n_restarts} restarts, fit_lr per part)",
        "",
        f"2. Pre-declared headline: {'/'.join(headline_key(cfg))}",
        f" n = {int(head['n_participants'])} (SAD {int(head['n_sad'])}, "
        f"HAPPY {int(head['n_happy'])})",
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
            f"{r['macro_f1']:.3f} / "
            f"{r['accuracy']:.3f}"
        )
    cm = confusion[(confusion["model"] == hm) & (confusion["feature_set"] == hf)]
    if not cm.empty:
        c = cm.iloc[0]
        lines.append(
            " confusion (SAD positive): "
            + ", ".join(f"{k} {int(c[k])}" for k in ("tp", "fn", "fp", "tn") if k in c)
        )
    lines += [
        "",
        "3. All v11 rows on E (descriptive except the headline)",
    ]
    for (m, f), (_, r) in zip(order, table.iterrows()):
        tag = " HEADLINE" if (m, f) == headline_key(cfg) else ""
        lines.append(f" {m}/{f} ({names.get(f, f)}): {_metric_line(r)}{tag}")
    lines += [
        "",
        "4. Paired macro-F1 difference (descriptive)",
        f" {paired['model']} - {paired['reference']}: {paired['delta_macro_f1']:+.3f} "
        f"[{paired['ci_low']:+.3f}, {paired['ci_high']:+.3f}]",
        "",
        "5. Earlier extreme-groups analysis (quoted, not recomputed)",
        f" {e.earlier_extreme}",
        "",
        "6. How to read it (plan section 4, written before any v11 number)",
        " Compare accuracy with the majority rate of E, not with 0.544. Quote v5 H2",
        " beside it. A p below 0.05 shows a signal on extreme respondents; it does",
        f" not show {e.target_accuracy:.0%} on everyone.",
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
    tops = list(cfg.extreme_v11.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v11 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
        list(cfg.extreme_v11.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError(
            "compare FAILED: v11 changed or added files outside v11 paths"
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
        return step_fit(cfg, n_jobs)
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
            print(f"v11 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
