"""
v9 -- two-level CNN-HMM: v1 and v2 improved, then combined. EXPLORATORY,
post hoc (EVALUATION_PROTOCOL.md section 9, Deviation 11). Never part of the
primary claim; the primary model stays CNN-HMM v1 (run_hybrid.py). v1-v8
outputs are only read.

Parts (per outer fold, primary set only; the middle band is never used;
assert_no_leakage every fold):
  across   improved v2: each respondent's 24 frozen ResNet18 embeddings in
           ALL_CELLS order (results/embeddings/resnet18_<family>.npz)
  word     improved v1: left-to-right layer3 column sequences of each word
           crop from the frozen ImageNet ResNet18 (src.features.columns_v9)
  cursive  the same for the cursive crops
Each part: per-cell z-scoring with outer-train statistics (variant "res";
"raw" skips it) -> one label-free SharedHMM fit on the outer-train
sequences (src.models.hmm_v9; fixed setting, HMMV9Config) -> 75 values per
sequence (crop values averaged per respondent) -> run_baselines.fit_lr
without PCA (C by inner CV on outer-train respondents; inner folds
stratified on the true labels, also in permutation draws) -> P(SAD).
within = mean(word, cursive); combined = mean(within, across); a
respondent is SAD when P(SAD) >= AggregateConfig.threshold.

Rows: combined (HEADLINE, the only test), within, across from "res";
combined_raw from "raw". Everything up to the LR is label-free, so the
cached features are identical under any label shuffle and a permutation
draw refits the three LRs (same shuffled outer-train labels for all three,
permutation_seed(seed, draw, fold); test labels true).

    python -m src.analysis.run_v9 --step snapshot
    python -m src.analysis.run_v9 --step columns [--device cuda]
    python -m src.analysis.run_v9 --step preflight
    python -m src.analysis.run_v9 --step fit [--n-jobs -1]
    python -m src.analysis.run_v9 --step evaluate
    python -m src.analysis.run_v9 --step permutation [--n-jobs -1]
    python -m src.analysis.run_v9 --step report
    python -m src.analysis.run_v9 --step compare

Outputs (v9 paths only): results/embeddings_v9/columns_<family>.npz;
results/hmm_v9/primary/ (run_config.json, features/*.npz + .json,
predictions.csv, parts.csv, content_share.csv, coefficients.csv,
metrics.csv, per_fold.csv, confusion.csv, paired.csv, permutation/,
permutation.csv); results/final/EXPLORATORY_v9.txt, fig_v9_rows.png;
<output_root>/logs/v9_<step>_<UTC>.log; <output_root>/v9_checksums_before.txt.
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
from sklearn.metrics import accuracy_score, f1_score

from scripts import hash_tree
from src.analysis.permutation import p_value, permutation_seed
from src.data.crop_manifest import ALL_CELLS, CURSIVE_CELLS, WORD_CELLS
from src.data.dataloader import labels_csv_path
from src.features import columns_v9
from src.models import hmm_v9
from src.training import evaluator
from src.training import run_hybrid_v2 as v2
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training.run_baselines import PRED_COLUMNS, _rows, fit_lr
from src.training.splits import assert_no_leakage, fold_ids
from src.utils.config import config
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic

STEPS = (
    "snapshot",
    "columns",
    "preflight",
    "fit",
    "evaluate",
    "permutation",
    "report",
    "compare",
)
PARTS = ("across", "word", "cursive")
VARIANTS = ("res", "raw")
CELLS = {"across": ALL_CELLS, "word": WORD_CELLS, "cursive": CURSIVE_CELLS}
ROWS = {
    "combined": "res",
    "within": "res",
    "across": "res",
    "combined_raw": "raw",
}
FEATURE_GROUPS = ("occupancy", "stay", "move", "mean")
EXECUTION_KEYS = ("permutation_chunk", "column_batch_size", "compare_other_runs")
SAD, HAPPY = "SAD", "HAPPY"
NO_REFERENCE = "reference not found"
REPORT_HEADER = (
    "EXPLORATORY, POST HOC (Deviation 11). Not part of the primary claim; "
    "the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused)."
)
LIMITATIONS = (
    "Limitations. v9 is post hoc (Deviation 11), decided after v1-v7 results "
    "were known; it is the ninth model version on the same respondents. "
    "About 256 primary training respondents per fold. Only the headline is a "
    "test; within, across and combined_raw are descriptive. The HMM settings "
    "are fixed (no grid) and the combination is an equal-weight mean, so "
    "nothing was chosen on test respondents, but the design itself was "
    "informed by v1-v7. The label is a concurrent self-report, not a "
    "diagnosis."
)
SERIES, REFERENCE, MUTED, GRID = "#2a78d6", "#898781", "#898781", "#e1e0d9"


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    h = cfg.hmm_v9
    return cfg.paths.results_dir / h.output_subdir / h.analysis


def features_path(part: str, variant: str, fold: int, cfg=config) -> Path:
    return output_dir(cfg) / "features" / f"{part}_{variant}_fold{fold}.npz"


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.hmm_v9.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root) / cfg.hmm_v9.log_subdir / f"v9_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    """Output prefixes (relative to output_root) v9 may create."""
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    h = cfg.hmm_v9
    return [
        rel(columns_v9.columns_dir(cfg)) + "/",
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / h.report_name),
        rel(final_dir(cfg) / h.figure_rows),
    ]


def headline_key(cfg=config) -> tuple:
    return (cfg.hmm_v9.model, cfg.hmm_v9.headline)


def v9_rows(cfg=config) -> list:
    return [(cfg.hmm_v9.model, r) for r in cfg.hmm_v9.rows]


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    h = cfg.hmm_v9
    if tuple(h.parts) != PARTS:
        raise ValueError(f"HMMV9Config.parts must be {PARTS}")
    if tuple(h.column_families) != ("word", "cursive"):
        raise ValueError("HMMV9Config.column_families must be (word, cursive)")
    if set(h.rows) != set(ROWS) or len(h.rows) != len(ROWS):
        raise ValueError(f"HMMV9Config.rows must be {tuple(ROWS)} in some order")
    if h.headline not in h.rows:
        raise ValueError(f"headline {h.headline!r} is not a v9 row")
    if h.topology not in ("left_right", "ergodic"):
        raise ValueError("topology must be left_right or ergodic")
    if h.n_states < 2 or h.pca_components < 1:
        raise ValueError("n_states >= 2 and pca_components >= 1")
    if h.embedding_prefix != cfg.hybrid_v2.embedding_prefix:
        raise ValueError("v9 reads v2's embedding caches: prefixes must match")
    if h.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("HMMV9Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if h.seed != cfg.training.seed:
        raise ValueError("HMMV9Config.seed must equal TrainingConfig.seed")
    for model, _ in h.paired_references:
        if model not in v3.REFERENCE_SOURCES:
            raise ValueError(f"no reference source for {model}")
    for prefix in h.compare_other_runs:
        parts = prefix.rstrip("/").split("/")
        if (
            not prefix.endswith("/")
            or len(parts) < 2
            or parts[0] not in h.snapshot_tops
        ):
            raise ValueError(
                f"compare_other_runs entry {prefix!r} must be a sub-folder of "
                f"{h.snapshot_tops}, ending in '/'"
            )


# ---------------------------------------------------------------- settings


def _input_files(cfg=config) -> list:
    emb = cfg.paths.results_dir / cfg.embedding.output_subdir
    files = [emb / f"{cfg.hmm_v9.embedding_prefix}_{f}.npz" for f in v2.FAMILIES]
    files += [columns_v9.columns_path(f, cfg) for f in cfg.hmm_v9.column_families]
    return files


def _file_hashes(cfg=config) -> dict:
    out = {}
    for p in _input_files(cfg):
        out[p.name] = v3._sha256(p) if p.is_file() else None
    for model, _ in cfg.hmm_v9.paired_references:
        p = reference_path(model, cfg)
        out[f"{v3.REFERENCE_SOURCES[model]}/predictions.csv"] = (
            v3._sha256(p) if p.is_file() else None
        )
    return out


def settings(cfg=config) -> dict:
    h = asdict(cfg.hmm_v9)
    for key in EXECUTION_KEYS:
        h.pop(key)
    return json.loads(
        json.dumps(
            {
                "hmm_v9": h,
                "hmm_config": asdict(hmm_v9.hmm_config(cfg)),
                "baselines": asdict(cfg.baselines),
                "cnn_columns": asdict(columns_v9.cnn_config(cfg)),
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
                f"{path} records different settings ({changed}); v9 runs once "
                "(Deviation 11, R17). Log an addendum under Deviation 11 before "
                "any rerun; never delete the existing v9 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v9")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- references


def reference_path(model: str, cfg=config) -> Path:
    source = v3.REFERENCE_SOURCES[model]
    return cfg.paths.results_dir / source / cfg.hmm_v9.analysis / "predictions.csv"


def reference_rows(model: str, fs: str, cfg=config) -> pd.DataFrame | None:
    """Earlier primary-set rows of (model, fs), middle band dropped (read only)."""
    path = reference_path(model, cfg)
    if not path.is_file():
        return None
    analysis = cfg.hmm_v9.analysis
    frame = evaluator.analysis_frame(
        evaluator.validate(
            pd.read_csv(path, dtype={"participant_id": str}), analysis, str(path), cfg
        ),
        analysis,
    )
    rows = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
    return None if rows.empty else rows


def _reference_keys(cfg=config) -> list:
    keys = [tuple(r) for r in cfg.hmm_v9.paired_references]
    for _, ref in cfg.hmm_v9.descriptive_pairs:
        if tuple(ref) not in keys:
            keys.append(tuple(ref))
    return keys


# ---------------------------------------------------------------- data


def fold_sets(fold: int, ctx) -> tuple:
    """(train, test) primary ids of an outer fold; never overlapping."""
    train, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if (set(train) | set(test)) & ctx.middle():
        raise ValueError(f"fold {fold}: middle-band respondent in a v9 fold")
    return list(train), list(test)


def load_data(ids: list, cfg=config) -> dict:
    """{part: {key: (T, F) array}}: across keyed by participant_id, word and
    cursive by (participant_id, cell). Missing sequences stop the run."""
    ids = [str(p) for p in ids]
    pids, array = v2.load_sequences(ids, cfg)
    data = {"across": {p: array[i] for i, p in enumerate(pids)}}
    for family in cfg.hmm_v9.column_families:
        cols = columns_v9.load_columns(family, cfg)
        missing = [(p, c) for p in ids for c in CELLS[family] if (p, c) not in cols]
        if missing:
            raise ValueError(
                f"{len(missing)} {family} column sequences missing (not imputed), "
                f"e.g. {missing[:5]}"
            )
        data[family] = {(p, c): cols[(p, c)] for p in ids for c in CELLS[family]}
    return data


def _sequences(part: str, ids: list, data: dict) -> tuple:
    """(seqs, cells, owner ids) of one part for the given respondents."""
    if part == "across":
        return (
            [data["across"][p] for p in ids],
            [ALL_CELLS] * len(ids),
            list(ids),
        )
    keys = [(p, c) for p in ids for c in CELLS[part]]
    return [data[part][k] for k in keys], [c for _, c in keys], [p for p, _ in keys]


def compute_features(
    part: str, variant: str, fold: int, train, test, data, cfg=config, n_jobs=1
) -> dict:
    """Label-free features of one part: residual stats, scaler, PCA and the
    SharedHMM are fit on outer-train respondents only; test is transformed."""
    seqs_tr, cells_tr, own_tr = _sequences(part, train, data)
    seqs_te, cells_te, own_te = _sequences(part, test, data)
    if variant == "res":
        stats = hmm_v9.cell_stats(seqs_tr, cells_tr, cfg.hmm_v9.sd_floor)
        seqs_tr = hmm_v9.residualize(seqs_tr, cells_tr, stats)
        seqs_te = hmm_v9.residualize(seqs_te, cells_te, stats)
    elif variant != "raw":
        raise ValueError(f"unknown variant {variant!r}")
    model = hmm_v9.SharedHMM(
        hmm_v9.hmm_config(cfg), seed=cfg.training.seed + fold, n_jobs=n_jobs
    ).fit(seqs_tr)
    cols = model.columns
    X_tr = hmm_v9.respondent_means(model.features(seqs_tr), own_tr, cols)
    X_te = hmm_v9.respondent_means(model.features(seqs_te), own_te, cols)
    return {
        "X_train": X_tr.loc[[str(p) for p in train]],
        "X_test": X_te.loc[[str(p) for p in test]],
        "restart_log": model.restart_log,
        "transmat": model.model.transmat_.tolist(),
    }


def save_features(feats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        X_train=feats["X_train"].to_numpy(),
        X_test=feats["X_test"].to_numpy(),
        train_ids=feats["X_train"].index.to_numpy(dtype=str),
        test_ids=feats["X_test"].index.to_numpy(dtype=str),
        columns=np.array(list(feats["X_train"].columns), dtype=str),
    )
    tmp.replace(path)
    v3._write_json(
        {"restart_log": feats["restart_log"], "transmat": feats["transmat"]},
        path.with_suffix(".json"),
    )


def load_features(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        cols = list(z["columns"].astype(str))
        return {
            "X_train": pd.DataFrame(
                z["X_train"], index=z["train_ids"].astype(str), columns=cols
            ),
            "X_test": pd.DataFrame(
                z["X_test"], index=z["test_ids"].astype(str), columns=cols
            ),
        }


def fold_features(part, variant, fold, train, test, data, cfg=config, n_jobs=1) -> dict:
    """Cached features (resume); recomputed only when no cache exists."""
    path = features_path(part, variant, fold, cfg)
    if path.is_file():
        feats = load_features(path)
        if list(feats["X_train"].index) != [str(p) for p in train] or list(
            feats["X_test"].index
        ) != [str(p) for p in test]:
            raise RuntimeError(f"{path}: respondents differ from folds.csv")
        return feats
    began = time.perf_counter()
    feats = compute_features(part, variant, fold, train, test, data, cfg, n_jobs)
    save_features(feats, path)
    print(
        f"  features {part}/{variant} fold {fold}: "
        f"{time.perf_counter() - began:.1f} s",
        flush=True,
    )
    return feats


# ---------------------------------------------------------------- models


def lr_fit(X_train: pd.DataFrame, y, fold: int, cfg=config, y_true=None):
    return fit_lr(
        X_train.to_numpy(dtype=float),
        y,
        cfg,
        pca=False,
        seed=cfg.training.seed + fold,
        cv_labels=y if y_true is None else y_true,
    )


def prob_sad(model, X: pd.DataFrame) -> np.ndarray:
    col = list(model.classes_).index(1)
    return model.predict_proba(X.to_numpy(dtype=float))[:, col]


def combine(probs: dict) -> dict:
    """within = mean(word, cursive); combined = mean(within, across)."""
    within = 0.5 * (probs["word"] + probs["cursive"])
    return {"within": within, "combined": 0.5 * (within + probs["across"])}


def _coef_groups(pipe, columns) -> dict:
    coef = np.abs(pipe.named_steps["lr"].coef_.ravel())
    return {
        g: float(coef[[c.startswith(g + "_") for c in columns]].mean())
        for g in FEATURE_GROUPS
    }


def _pred_rows(row, fold, ids, prob, ctx, cfg=config) -> pd.DataFrame:
    labels = ctx.labels[cfg.labeling.label_column]
    return _rows(
        cfg.hmm_v9.analysis,
        cfg.hmm_v9.model,
        row,
        fold,
        list(ids),
        labels,
        prob,
        ctx.middle(),
    )[list(PRED_COLUMNS)]


def _sorted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["model", "feature_set", "fold", "participant_id"], kind="mergesort"
    ).reset_index(drop=True)


def fold_probs(fold: int, ctx, data, cfg=config, n_jobs: int = 1) -> tuple:
    """({variant: {part: test P(SAD)}}, coefficient records, test ids)."""
    train, test = fold_sets(fold, ctx)
    y = ctx.is_sad(train, cfg).astype(int)
    probs, coefs = {}, []
    for variant in VARIANTS:
        probs[variant] = {}
        for part in PARTS:
            feats = fold_features(part, variant, fold, train, test, data, cfg, n_jobs)
            pipe = lr_fit(feats["X_train"], y, fold, cfg)
            probs[variant][part] = prob_sad(pipe, feats["X_test"])
            if variant == "res":
                groups = _coef_groups(pipe, list(feats["X_train"].columns))
                coefs += [
                    {"fold": fold, "part": part, "group": g, "mean_abs_coef": v}
                    for g, v in groups.items()
                ]
    return probs, coefs, test


# ---------------------------------------------------------------- preflight


def preflight(cfg=config) -> dict:
    """Check every v9 input before anything is fit; print and return a summary."""
    require_frozen_or_synthetic(cfg, "run_v9")
    check_config(cfg)
    h = cfg.hmm_v9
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
        want = (h.expected_n_primary, h.expected_n_happy, h.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != h.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{h.expected_majority}. Stop."
            )
    data = load_data(ctx.primary, cfg)
    lengths = {}
    for part in PARTS:
        lens = np.array([len(s) for s in data[part].values()])
        lengths[part] = {
            "n_sequences": int(len(lens)),
            "length_min": int(lens.min()),
            "length_median": float(np.median(lens)),
            "length_max": int(lens.max()),
            "frame_dim": int(next(iter(data[part].values())).shape[1]),
        }
        if lens.min() < h.n_states:
            raise ValueError(f"{part}: a sequence is shorter than {h.n_states}")
    references = {}
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    for model, fs in _reference_keys(cfg):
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
        "analysis": h.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "n_primary": n,
        "n_happy": n_happy,
        "n_sad": n_sad,
        "majority": round(majority, 4),
        "n_middle_band_unused": len(ctx.middle()),
        "sequences": lengths,
        "column_weights": str(h.column_weights),
        "hmm": {
            "n_states": h.n_states,
            "pca_components": h.pca_components,
            "topology": h.topology,
            "n_restarts": h.n_restarts,
        },
        "references": references,
        "headline": "/".join(headline_key(cfg)),
        "n_permutations": h.n_permutations,
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- fit


def step_fit(cfg=config, n_jobs: int = 1) -> Path:
    """predictions.csv (4 rows), parts.csv, content_share.csv,
    coefficients.csv. No metric is printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    data = load_data(ctx.primary, cfg)
    frames, parts, coefs, shares = [], [], [], []
    for fold in range(cfg.cv.n_splits):
        began = time.perf_counter()
        probs, fold_coefs, test = fold_probs(fold, ctx, data, cfg, n_jobs)
        coefs += fold_coefs
        rows = {}
        for variant, suffix in (("res", ""), ("raw", "_raw")):
            fused = combine(probs[variant])
            rows[f"combined{suffix}"] = fused["combined"]
            if variant == "res":
                rows["within"] = fused["within"]
                rows["across"] = probs["res"]["across"]
            for part in PARTS:
                parts.append(
                    pd.DataFrame(
                        {
                            "fold": fold,
                            "participant_id": test,
                            "variant": variant,
                            "part": part,
                            "prob_sad": probs[variant][part],
                        }
                    )
                )
        for row in cfg.hmm_v9.rows:
            frames.append(_pred_rows(row, fold, test, rows[row], ctx, cfg))
        train, _ = fold_sets(fold, ctx)
        for part in PARTS:
            seqs, cells, _ = _sequences(part, train, data)
            shares.append(
                {
                    "fold": fold,
                    "part": part,
                    "content_share": hmm_v9.content_share(seqs, cells),
                }
            )
        print(f"fit fold {fold}: {time.perf_counter() - began:.1f} s", flush=True)
    preds = _sorted_rows(pd.concat(frames, ignore_index=True))
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    v3.write_part(pd.concat(parts, ignore_index=True), out / "parts.csv")
    v3.write_part(pd.DataFrame(shares), out / "content_share.csv")
    v3.write_part(pd.DataFrame(coefs), out / "coefficients.csv")
    evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.hmm_v9.analysis,
        str(path),
        cfg,
    )
    print(f"fit: {len(cfg.hmm_v9.rows)} v9 rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.hmm_v9.analysis,
        str(path),
        cfg,
    )


# ---------------------------------------------------------------- evaluate


def _paired(result, key_a: tuple, key_b: tuple, role: str, cfg=config) -> dict:
    analysis = cfg.hmm_v9.analysis
    row = {
        "role": role,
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
        raise ValueError(f"v9 row {row['model']} was not evaluated")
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
        for m, fs in _reference_keys(cfg)
        if (r := reference_rows(m, fs, cfg)) is not None
    ]


def step_evaluate(cfg=config) -> Path:
    """metrics, per_fold, confusion, paired (+ references.csv); no metric printed."""
    out = _start(cfg)
    h = cfg.hmm_v9
    preds = evaluator.analysis_frame(read_predictions(cfg), h.analysis)
    refs = _references(cfg)
    result = evaluator.evaluate(pd.concat([preds, *refs], ignore_index=True), cfg)
    written = []
    for name, table in (
        ("metrics.csv", result.comparison),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table[table["model"] == h.model].to_csv(path, index=False)
        written.append(path)
    comp = result.comparison
    keys = set(_reference_keys(cfg))
    is_ref = np.array(
        [(m, f) in keys for m, f in zip(comp["model"], comp["feature_set"])],
        dtype=bool,
    )
    ref_metrics = comp[is_ref & (comp["analysis"] == h.analysis).to_numpy()]
    path = out / "references.csv"
    ref_metrics.to_csv(path, index=False)
    written.append(path)
    paired = [
        _paired(result, headline_key(cfg), tuple(r), "headline", cfg)
        for r in h.paired_references
    ] + [
        _paired(result, tuple(a), tuple(b), "descriptive", cfg)
        for a, b in h.descriptive_pairs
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


def _plan(ctx, cfg=config) -> list:
    """Per fold: (fold, {part: cached residual features}, y_train, y_test)."""
    plan = []
    for fold in range(cfg.cv.n_splits):
        train, test = fold_sets(fold, ctx)
        feats = {}
        for part in PARTS:
            path = features_path(part, "res", fold, cfg)
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found; run --step fit first")
            feats[part] = load_features(path)
            if list(feats[part]["X_train"].index) != [str(p) for p in train]:
                raise RuntimeError(f"{path}: respondents differ from folds.csv")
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
    """(macro-F1, accuracy) of the headline in one draw: outer-train labels
    shuffled per fold with permutation_seed(seed, perm, fold), the same for
    all three parts; inner folds stratified and test labels true."""
    head = cfg.hmm_v9.headline
    probs, truth = [], []
    for fold, feats, y_train, y_test in plan:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        shuffled = y_train[rng.permutation(len(y_train))]
        part_probs = {
            part: prob_sad(
                lr_fit(f["X_train"], shuffled, fold, cfg, y_true=y_train),
                f["X_test"],
            )
            for part, f in feats.items()
        }
        fused = combine(part_probs)
        probs.append(fused[head] if head in fused else part_probs[head])
        truth.append(y_test)
    return _scores(np.concatenate(truth).astype(bool), np.concatenate(probs), cfg)


def chunk_path(start: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "headline" / f"draws_{start:05d}.npy"


def null_path(cfg=config) -> Path:
    return permutation_dir(cfg) / "headline.npy"


def _save_npy(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def null_distribution(ctx, cfg=config, n_jobs: int = 1) -> np.ndarray:
    """(n_permutations, 2) macro-F1 and accuracy; chunked, resumable."""
    h = cfg.hmm_v9
    final, n = null_path(cfg), h.n_permutations
    if final.is_file():
        null = np.load(final)
        if null.shape == (n, 2):
            return null
        raise RuntimeError(f"{final} holds {null.shape[0]} draws, config says {n}")
    plan = _plan(ctx, cfg)
    step, total_began = h.permutation_chunk, time.perf_counter()
    for start in range(0, n, step):
        path = chunk_path(start, cfg)
        if path.is_file():
            continue
        began = time.perf_counter()
        draws = range(start, min(start + step, n))
        values = Parallel(n_jobs=n_jobs)(
            delayed(null_draw)(k, plan, cfg) for k in draws
        )
        _save_npy(np.asarray(values, dtype=float), path)
        took = time.perf_counter() - began
        left = (n - draws[-1] - 1) / max(len(draws), 1) * took
        print(
            f"draws {start}-{draws[-1]} in {took:.1f} s; about {left / 60:.1f} "
            f"min left ({(time.perf_counter() - total_began) / 60:.1f} min so far)",
            flush=True,
        )
    null = np.concatenate([np.load(chunk_path(s, cfg)) for s in range(0, n, step)])
    _save_npy(null, final)
    return null


def step_permutation(cfg=config, n_jobs: int = 1) -> Path:
    """Null distribution of the headline only; p for macro-F1 and accuracy."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    model, row = headline_key(cfg)
    preds = read_predictions(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == row)]
    obs_f1, obs_acc = _scores(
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


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors="#333333", labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rows(table: pd.DataFrame, majority: float, path: Path, cfg=config) -> None:
    """Forest plot: macro-F1 [95% CI] of v1, v2 and the four v9 rows."""
    n = len(table)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * n + 1.4))
    labels, ys = [], []
    for i, (_, r) in enumerate(table.iterrows()):
        y = n - 1 - i
        is_ref = r["model"] != cfg.hmm_v9.model
        head = (r["model"], r["feature_set"]) == headline_key(cfg)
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
        labels.append(r["name"] + ("  HEADLINE" if head else ""))
        ys.append(y)
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.set_yticks(ys, labels)
    ax.set_xlabel(
        "participant macro-F1 [95% bootstrap CI]\n"
        f"primary set; majority-class accuracy {majority:.3f}"
    )
    ax.set_title(
        "v9 two-level CNN-HMM (exploratory; only the headline is a test)", fontsize=10
    )
    _style(ax)
    evaluator._save(fig, path, cfg)


def _metric_line(row) -> str:
    return v5._metric_line(row)


REF_NAMES = {
    ("cnn_hmm_fused", "fused"): "v1 cnn_hmm_fused/fused (primary)",
    ("cnn_hmm_v2", "task_order"): "v2 cnn_hmm_v2/task_order",
    ("lr_embeddings", "concat"): "v1 lr_embeddings/concat",
}


def step_report(cfg=config) -> Path:
    """EXPLORATORY_v9.txt and fig_v9_rows.png (needs fit and evaluate)."""
    out = _start(cfg)
    h = cfg.hmm_v9
    ctx = v5.context(cfg)
    metrics = pd.read_csv(out / "metrics.csv")
    refs = pd.read_csv(out / "references.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv")
    shares = pd.read_csv(out / "content_share.csv")
    coefs = pd.read_csv(out / "coefficients.csv")
    parts = pd.read_csv(out / "parts.csv", dtype={"participant_id": str})
    perm_path = out / "permutation.csv"
    perm = pd.read_csv(perm_path) if perm_path.is_file() else None
    by_key = metrics.set_index(["model", "feature_set"])
    ref_key = refs.set_index(["model", "feature_set"])
    head = headline_key(cfg)
    hl = by_key.loc[head]
    sad = ctx.is_sad(ctx.primary, cfg)

    lines = [
        "EMHA v9 -- two-level CNN-HMM (v1 and v2 improved, then combined)",
        REPORT_HEADER,
        "",
        "1. Data and setting",
        f"  primary set {len(ctx.primary)} (HAPPY {int((~sad).sum())}, SAD "
        f"{int(sad.sum())}); middle band {len(ctx.middle())} not used",
        f"  HMM (fixed, no grid): {h.n_states} states, {h.pca_components} PCA "
        f"components, {h.covariance_type} covariance, {h.topology}, "
        f"{h.n_restarts} restarts; column backbone {h.column_weights} "
        f"{h.column_layer} (frozen)",
        "  parts: across (24 task embeddings in form order), word and cursive "
        "(left-to-right columns); within = mean(word, cursive); combined = "
        "mean(within, across)",
        "",
        "2. v1, v2 and v9 side by side (primary set)",
    ]
    for key in REF_NAMES:
        if key in ref_key.index:
            lines.append(f"  {REF_NAMES[key]:<34} {_metric_line(ref_key.loc[key])}")
        else:
            lines.append(f"  {REF_NAMES[key]:<34} {NO_REFERENCE}")
    for key in v9_rows(cfg):
        tag = "  HEADLINE" if key == head else ""
        lines.append(f"  {'/'.join(key):<34} {_metric_line(by_key.loc[key])}{tag}")
    lines += [
        "",
        f"3. Pre-declared headline: {'/'.join(head)}",
        f"  n = {int(hl['n_participants'])} (SAD {int(hl['n_sad'])}, HAPPY "
        f"{int(hl['n_happy'])})",
        f"  {_metric_line(hl)}",
    ]
    if perm is not None:
        r = perm.iloc[0]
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
    for _, r in paired[paired["role"] == "headline"].iterrows():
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
    lines += ["", "4. Did each fix work on its own level? (descriptive, no test)"]
    for _, r in paired[paired["role"] == "descriptive"].iterrows():
        lines.append(f"  {r['model']} - {r['reference']}: {v5._paired_text(r)}")
    lines += [
        "",
        "5. Part probabilities (test respondents, mean P(SAD) by true label)",
    ]
    truth = ctx.labels[cfg.labeling.label_column]
    parts["label"] = truth.loc[parts["participant_id"]].to_numpy()
    for (variant, part), g in parts.groupby(["variant", "part"], sort=False):
        means = g.groupby("label")["prob_sad"].mean()
        lines.append(
            f"  {part:<8} {variant}: HAPPY {means.get(HAPPY, np.nan):.3f}, "
            f"SAD {means.get(SAD, np.nan):.3f}, share predicted SAD "
            f"{float((g['prob_sad'] >= cfg.aggregate.threshold).mean()):.3f}"
        )
    lines += [
        "",
        "6. D1 content share: between-cell share of the variance of the raw "
        "training frames (mean over folds; high = the frames mostly say which "
        "task it is)",
    ]
    for part, g in shares.groupby("part", sort=False):
        lines.append(
            f"  {part:<8} {g['content_share'].mean():.3f} (folds "
            f"{g['content_share'].min():.3f}-{g['content_share'].max():.3f})"
        )
    lines += ["", "7. D2 mean |standardized LR coefficient| by feature group"]
    table = coefs.groupby(["part", "group"], sort=False)["mean_abs_coef"].mean()
    for part in PARTS:
        lines.append(
            f"  {part:<8} "
            + ", ".join(f"{g} {table.loc[(part, g)]:.3f}" for g in FEATURE_GROUPS)
        )
    lines += ["", "8. " + LIMITATIONS]
    path = final_dir(cfg) / h.report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot = []
    for key in REF_NAMES:
        if key in ref_key.index:
            plot.append({**ref_key.loc[key].to_dict(), "name": REF_NAMES[key]})
            plot[-1].update(model=key[0], feature_set=key[1])
    for key in v9_rows(cfg):
        plot.append(
            {
                **by_key.loc[key].to_dict(),
                "model": key[0],
                "feature_set": key[1],
                "name": "v9 " + "/".join(key),
            }
        )
    majority = max(int(sad.sum()), int((~sad).sum())) / len(sad)
    figure = final_dir(cfg) / h.figure_rows
    plot_rows(pd.DataFrame(plot), majority, figure, cfg)
    for p in (path, figure):
        print(f"Written: {p}")
    return path


# ---------------------------------------------------------------- snapshot


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.hmm_v9.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v9 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
    other = tuple(cfg.hmm_v9.compare_other_runs)
    own = tuple(allowed_new(cfg))
    if any(o.startswith(own) or a.startswith(other) for o in other for a in own):
        raise ValueError("compare_other_runs overlaps a v9 output path")
    diff = hash_tree.compare(
        Path(cfg.paths.output_root),
        path,
        list(cfg.hmm_v9.snapshot_tops),
        allowed_new(cfg),
    )
    diff["other_runs"] = []
    for key in ("changed", "missing", "new_outside_allowed"):
        mine = [p for p in diff[key] if not p.startswith(other)]
        diff["other_runs"] += [f"{key}: {p}" for p in diff[key] if p.startswith(other)]
        diff[key] = mine
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if diff["other_runs"]:
        print(
            "other_runs: written by another run under "
            f"{', '.join(other)} (v9 has no path there); listed, not a failure:"
        )
        for p in diff["other_runs"]:
            print(f"  {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError("compare FAILED: v9 changed or added files outside v9 paths")
    print("OK")
    return diff


def step_columns(cfg=config, device: str | None = None) -> list:
    require_frozen_or_synthetic(cfg, "run_v9")
    check_config(cfg)
    if not snapshot_path(cfg).is_file():
        raise RuntimeError("run --step snapshot first (before any v9 output exists)")
    return columns_v9.run(device=device, cfg=cfg)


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
    if step == "columns":
        return step_columns(cfg, device)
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
    parser.add_argument("--device", default=None, help="columns only: cpu | cuda")
    args = parser.parse_args(argv)
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v9 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, n_jobs=args.n_jobs, device=args.device)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
