"""
Label-strength subset v6 (EXPLORATORY, post hoc): the v1 CNN and CNN-HMM
trained and tested only on respondents whose answers lean at least
StrengthV6Config.min_label_pct (60%) toward their own label.

Nothing about the models changes. The analysis set StrengthV6Config.analysis
("strength60", splits.analysis_ids) is passed to the unchanged v1 runners:

    preflight  counts of the analysis set vs StrengthV6Config.expected_counts
               (the "self-report 60%+" tab of the tabulation sheet), majority
               baseline, subset.csv
    cnn        src.training.run_cnn  --analysis strength60, per family
               (word, cursive, and drawing when include_drawing)
    hybrid     src.training.run_hybrid --analysis strength60
               [--include-drawing]  (needs the cnn step's checkpoints)
    report     participant-level metrics with bootstrap CIs and the majority
               baseline for cnn_hmm (per family), cnn_hmm_fused (headline),
               cnn_head and cnn_head_fused (reference)
    permutation  (Deviation 14; not part of "all") the EVALUATION_PROTOCOL.md
               section 4 CNN-path permutation test of the headline on this
               set: N = PermutationConfig.n_cnn full retrains of the word and
               cursive CNNs and the CNN-HMM on shuffled outer-train labels
               (permutation.permutation_seed), test participants on true
               labels, p of the pooled macro-F1. Each finished (family,
               fold) of a draw is saved and each finished draw is cached, so
               a stopped session resumes where it stopped (--draws A-B
               caches a range and stops); the test runs once all exist.

Folds come from the v1 folds.csv filtered to the subset, so every respondent
keeps the outer fold it had in v1; inner splits, seeds, early stopping, HMM
selection and calibration are the v1 rules. Participant-level splitting and
assert_no_leakage are inherited from run_cnn / run_hybrid.

Outputs: results/cnn/strength60/, models/cnn/strength60/,
results/hybrid/strength60/, models/hmm/strength60/ (written by the v1
runners), and results/strength_v6/{subset.csv, metrics.csv,
EXPLORATORY_v6_cnn_hmm.txt}. No v1 output is touched.

Both training steps resume: finished (family, fold) pairs are skipped, so a
dropped Colab session can simply be re-run.

    python -m src.training.run_strength_v6 --step preflight|cnn|hybrid|report|all
        [--device auto|cuda|cpu]
    python -m src.training.run_strength_v6 --step permutation [--draws 0-4]
        [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import permutation as perm_mod
from src.data.dataloader import labels_csv_path, load_tables
from src.features.embeddings import resolve_device
from src.training import run_cnn, run_hybrid
from src.training.evaluator import bootstrap_ci, metrics
from src.training.splits import analysis_ids, label_pct
from src.utils.config import config
from src.utils.protocol_guard import require_frozen_or_synthetic

STEPS = ("preflight", "cnn", "hybrid", "report")
PERMUTATION = "permutation"
HEADLINE = ("cnn_hmm_fused", "fused")
REPORT_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc")


def _cfg():
    return config.strength_v6


def out_dir() -> Path:
    path = config.paths.results_dir / _cfg().output_subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _families() -> list:
    fams = list(config.hybrid.families)
    if _cfg().include_drawing:
        fams.append(config.hybrid.secondary_family)
    return fams


def subset_table() -> pd.DataFrame:
    """The analysis set: participant_id, label, total_score, label_pct."""
    labels = pd.read_csv(labels_csv_path(config), dtype={"participant_id": str})
    participants = pd.read_csv(
        config.paths.metadata_dir / "participants.csv", dtype={"participant_id": str}
    )
    ids = analysis_ids(labels, participants, _cfg().analysis)
    pct = label_pct(labels)
    table = labels.assign(participant_id=labels["participant_id"].astype(str))
    table = table[table["participant_id"].isin(ids)].copy()
    table["label_pct"] = table["participant_id"].map(pct)
    cols = ["participant_id", config.labeling.label_column, "total_score", "label_pct"]
    return table[cols].sort_values("participant_id").reset_index(drop=True)


def preflight(strict: bool = True) -> pd.DataFrame:
    """Check the subset against the sheet's counts; write subset.csv."""
    table = subset_table()
    counts = table[config.labeling.label_column].value_counts().to_dict()
    n = len(table)
    if not n:
        raise ValueError(f"analysis {_cfg().analysis!r} has no participants")
    majority = max(counts.values()) / n
    print(f"analysis      : {_cfg().analysis} (label_pct >= {_cfg().min_label_pct})")
    print(f"participants  : {n}  {counts}")
    print(f"majority base : {majority:.3f}")
    expected = dict(_cfg().expected_counts)
    if counts != expected:
        msg = f"subset counts {counts} differ from the sheet's {expected}"
        if strict:
            raise ValueError(msg + " (check labels.csv against the tabulation)")
        print("WARNING:", msg)
    table.to_csv(out_dir() / "subset.csv", index=False)
    return table


def train_cnn(device: str = "auto") -> None:
    for family in _families():
        run_cnn.run(task_family=family, analysis=_cfg().analysis, device=device)


def train_hybrid(device: str = "auto") -> None:
    run_hybrid.run(
        analysis=_cfg().analysis,
        include_drawing=_cfg().include_drawing,
        device=device,
    )


def _load(kind: str) -> pd.DataFrame:
    name = run_cnn.run_name(_cfg().analysis, None, "resnet18")
    subdir = config.hybrid.output_subdir if kind == "hybrid" else "cnn"
    path = config.paths.results_dir / subdir / name / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the {kind} step first")
    return pd.read_csv(path, dtype={"participant_id": str})


def metrics_table(preds: pd.DataFrame, seed: int | None = None) -> pd.DataFrame:
    """One row per (model, feature_set): point metrics, CIs, majority baseline."""
    seed = config.training.seed if seed is None else seed
    rows = []
    for (model, fset), group in preds.groupby(["model", "feature_set"], sort=True):
        point = metrics(group)
        row = {"model": model, "feature_set": fset, "n": len(group)}
        row["n_sad"] = int((group["label"] == "SAD").sum())
        row["majority_baseline"] = max(row["n_sad"], row["n"] - row["n_sad"]) / row["n"]
        for m in REPORT_METRICS:
            lo, hi = bootstrap_ci(group, m, _cfg().n_bootstrap, seed)
            row.update({m: point[m], f"{m}_lo": lo, f"{m}_hi": hi})
        row["recall_sad"] = point["recall_sad"]
        row["recall_happy"] = point["recall_happy"]
        rows.append(row)
    return pd.DataFrame(rows)


def _line(row) -> str:
    def fmt(m):
        return f"{row[m]:.3f} [{row[m + '_lo']:.3f}, {row[m + '_hi']:.3f}]"

    return (
        f"  {row['model']}/{row['feature_set']} (n = {row['n']}, "
        f"{row['n_sad']} SAD)\n"
        f"    accuracy {fmt('accuracy')}; balanced acc {fmt('balanced_accuracy')}\n"
        f"    macro-F1 {fmt('macro_f1')}; ROC-AUC {fmt('roc_auc')}\n"
        f"    recall SAD {row['recall_sad']:.3f}, recall HAPPY "
        f"{row['recall_happy']:.3f}; majority baseline "
        f"{row['majority_baseline']:.3f}"
    )


def report() -> Path:
    preds = pd.concat([_load("hybrid"), _load("cnn")], ignore_index=True)
    table = metrics_table(preds)
    table.to_csv(out_dir() / "metrics.csv", index=False)
    head = table[
        (table["model"] == HEADLINE[0]) & (table["feature_set"] == HEADLINE[1])
    ]
    lines = [
        "EMHA v6 -- CNN-HMM ON THE LABEL-STRENGTH SUBSET (EXPLORATORY)",
        f"Analysis set: {_cfg().analysis} = respondents with label_pct >= "
        f"{_cfg().min_label_pct:.2f} (Moderate + Strong bands).",
        "Models, folds, seeds and selection rules are the v1 ones; only the",
        "participant set changed. 95% CIs: participant bootstrap "
        f"(n = {_cfg().n_bootstrap}).",
        "",
        "HEADLINE (fixed before the run)",
    ]
    lines += [_line(r) for _, r in head.iterrows()] or ["  (missing)"]
    lines += ["", "ALL ROWS"]
    lines += [_line(r) for _, r in table.iterrows()]
    if not head.empty:
        r = head.iloc[0]
        lines += [
            "",
            "READING IT",
            f"  Accuracy {r['accuracy']:.3f} vs majority baseline "
            f"{r['majority_baseline']:.3f}; balanced accuracy "
            f"{r['balanced_accuracy']:.3f} (0.5 = chance).",
            "  Accuracy above the majority baseline only counts as signal if",
            "  balanced accuracy and ROC-AUC are also above 0.5 with CIs that",
            "  exclude it.",
        ]
    path = out_dir() / _cfg().report_name
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())
    return path


# --- Deviation 14: permutation test of the headline ------------------------


def perm_dir(seed: int, cfg=config) -> Path:
    return out_dir() / cfg.strength_v6.permutation_subdir / f"seed_{seed}"


def _perm_settings(seed: int, cfg=config) -> dict:
    base = perm_mod._settings(cfg.strength_v6.analysis, seed, cfg)
    base["families"] = list(cfg.hybrid.families)
    base["headline"] = list(HEADLINE)
    return base


def parts_dir(seed: int, perm: int, cfg=config) -> Path:
    """Per-fold results of one draw that is not finished yet."""
    return perm_dir(seed, cfg) / "parts" / f"perm_{perm:04d}"


def null_draw(
    ctx, perm: int, seed: int, device: str, cfg=config, parts: Path | None = None
) -> pd.DataFrame:
    """One full-retrain draw: participant predictions of the CNN-HMM rows.

    Per outer fold, the outer-train labels are shuffled with
    permutation_seed(seed, perm, fold); the word and cursive CNNs are
    retrained (run_cnn._fit_fold) and the CNN-HMM refit on them
    (run_hybrid._fold, save=False). Test participants keep true labels.

    With `parts`, every finished (family, fold) is saved there as
    <family>_fold<k>.csv and skipped on the next call, so a session that
    stops mid-draw loses at most one (family, fold). Each (family, fold)
    is seeded only by (seed, perm, fold) and its own fold seed, so a
    resumed draw is the same draw.
    """
    manifest, _, dropped = load_tables(cfg)
    crops = []
    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    if parts is not None:
        parts.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.paths.models_dir) as tmp:
        for fold in range(cfg.cv.n_splits):
            shuffle_seed = perm_mod.permutation_seed(seed, perm, fold)
            for family in cfg.hybrid.families:
                part_path = (
                    None if parts is None else parts / f"{family}_fold{fold}.csv"
                )
                if part_path is not None and part_path.is_file():
                    print(f"resume: permutation {perm} {family} fold {fold} done")
                    crops.append(pd.read_csv(part_path, dtype={"participant_id": str}))
                    continue
                print(f"permutation {perm}: {family} fold {fold} ({device})")
                ckpt = Path(tmp) / family / f"fold_{fold}.pth"
                run_cnn._fit_fold(
                    family,
                    fold,
                    ctx.ids,
                    [],
                    ctx.folds,
                    ctx.labels,
                    manifest,
                    dropped,
                    cfg.cnn,
                    shuffle_seed,
                    device,
                    ckpt,
                )
                part, _ = run_hybrid._fold(
                    family,
                    fold,
                    ctx.ids,
                    [],
                    ctx.folds,
                    ctx.labels,
                    manifest,
                    dropped,
                    f"v6_perm_{perm}",
                    device,
                    ckpt=ckpt,
                    shuffle_seed=shuffle_seed,
                    save=False,
                )
                part = part.assign(analysis=ctx.analysis, model=run_hybrid.MODEL)
                if part_path is not None:
                    tmp_path = part_path.with_suffix(".tmp")
                    part.to_csv(tmp_path, index=False)
                    tmp_path.replace(part_path)
                    part = pd.read_csv(part_path, dtype={"participant_id": str})
                crops.append(part)
    preds = run_hybrid._predictions(pd.concat(crops, ignore_index=True), ctx.analysis)
    return preds.assign(perm=perm)


def cache_draws(perms, seed: int, device: str, cfg=config) -> Path:
    """Compute and cache draws `perms` (perm_<k>.csv); cached ones are skipped."""
    ctx = perm_mod._context(cfg.strength_v6.analysis, cfg)
    out = perm_dir(seed, cfg)
    run_cnn.check_resume(out, _perm_settings(seed, cfg))
    perms = list(perms)
    for i, perm in enumerate(perms, start=1):
        path = out / f"perm_{perm:04d}.csv"
        if path.is_file():
            print(f"resume: permutation {perm} already done")
            continue
        print(f"permutation {perm} ({i}/{len(perms)}): full retrain ({device})")
        frame = null_draw(ctx, perm, seed, device, cfg, parts_dir(seed, perm, cfg))
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    return out


def _headline_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        (frame["model"] == HEADLINE[0]) & (frame["feature_set"] == HEADLINE[1])
    ]


def permutation_test(
    n: int | None = None,
    seed: int | None = None,
    device: str = "auto",
    draws: str | None = None,
    cfg=config,
) -> dict | None:
    """Cache the draws, then (once all n exist) write the p-value outputs.

    draws "A-B" caches only that range and returns None, so the draws can be
    split across sessions; the test itself runs on a call without draws.
    """
    require_frozen_or_synthetic(cfg, "v6 permutation")
    n = n or cfg.permutation.n_cnn
    seed = cfg.training.seed if seed is None else seed
    device = resolve_device(device)
    perms = perm_mod.parse_draws(draws, n) if draws else range(n)
    out = cache_draws(perms, seed, device, cfg)
    done = sorted(int(p.stem.split("_")[1]) for p in out.glob("perm_*.csv"))
    print(f"{len(done)}/{n} draws cached in {out}")
    if draws:
        return None

    observed_rows = _headline_rows(_load("hybrid"))
    if observed_rows.empty:
        raise ValueError(f"no {HEADLINE[0]}/{HEADLINE[1]} rows in the v6 predictions")
    observed = metrics(observed_rows)
    null_f1, null_acc = [], []
    for perm in range(n):
        frame = pd.read_csv(out / f"perm_{perm:04d}.csv", dtype={"participant_id": str})
        rows = _headline_rows(frame)
        if set(rows["participant_id"]) != set(observed_rows["participant_id"]):
            raise ValueError(f"draw {perm} does not cover the observed participants")
        m = metrics(rows)
        null_f1.append(m["macro_f1"])
        null_acc.append(m["accuracy"])
    null_f1, null_acc = np.asarray(null_f1), np.asarray(null_acc)
    p_f1 = perm_mod.p_value(null_f1, observed["macro_f1"])
    p_acc = perm_mod.p_value(null_acc, observed["accuracy"])
    n_sad = int((observed_rows["label"] == perm_mod.SAD).sum())
    majority = max(n_sad, len(observed_rows) - n_sad) / len(observed_rows)

    stem = f"permutation_{HEADLINE[0]}_{cfg.strength_v6.analysis}"
    null_path = out_dir() / f"{stem}_null.npy"
    np.save(null_path, null_f1)
    perm_mod._plot(
        null_f1,
        observed["macro_f1"],
        p_f1,
        f"v6 permutation test, {HEADLINE[0]}/{HEADLINE[1]} "
        f"({cfg.strength_v6.analysis}, N = {n}; EXPLORATORY)",
        out_dir() / f"{stem}.png",
        cfg,
    )
    result = {
        "model": HEADLINE[0],
        "feature_set": HEADLINE[1],
        "analysis": cfg.strength_v6.analysis,
        "n": int(n),
        "seed": int(seed),
        "n_participants": int(len(observed_rows)),
        "n_sad": n_sad,
        "majority_baseline": majority,
        "observed_macro_f1": float(observed["macro_f1"]),
        "observed_accuracy": float(observed["accuracy"]),
        "p_macro_f1": p_f1,
        "p_accuracy": p_acc,
        "null_mean_macro_f1": float(null_f1.mean()),
        "null_mean_accuracy": float(null_acc.mean()),
        "significant": bool(p_f1 <= cfg.permutation.alpha),
        "null_path": str(null_path),
        "deviation": "Deviation 14 (EXPLORATORY)",
    }
    result["summary"] = (
        f"v6 permutation test (EXPLORATORY), {HEADLINE[0]}/{HEADLINE[1]} on "
        f"{result['analysis']}: observed macro-F1 {result['observed_macro_f1']:.3f}, "
        f"p = {p_f1:.4f} (null mean {result['null_mean_macro_f1']:.3f}); accuracy "
        f"{result['observed_accuracy']:.3f} vs majority {majority:.3f}, "
        f"p = {p_acc:.4f}; N = {n} full retrains, seed {seed}"
    )
    path = out_dir() / f"{stem}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["summary"])
    return {**result, "json_path": str(path)}


def run(
    step: str = "all",
    device: str = "auto",
    strict: bool = True,
    draws: str | None = None,
) -> None:
    if step == PERMUTATION:
        print("== v6 step: permutation (Deviation 14)")
        permutation_test(device=device, draws=draws)
        return
    steps = STEPS if step == "all" else (step,)
    for s in steps:
        print(f"== v6 step: {s}")
        if s == "preflight":
            preflight(strict=strict)
        elif s == "cnn":
            train_cnn(device)
        elif s == "hybrid":
            train_hybrid(device)
        elif s == "report":
            report()
        else:
            raise ValueError(f"step must be one of {STEPS} or 'all', got {s!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="v6: CNN-HMM on the 60%+ subset.")
    parser.add_argument("--step", choices=STEPS + ("all", PERMUTATION), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="warn instead of stopping when subset counts differ from the sheet",
    )
    parser.add_argument(
        "--draws",
        default=None,
        help="permutation step only: cache draws START-END (inclusive) and stop",
    )
    args = parser.parse_args()
    if args.draws is not None and args.step != PERMUTATION:
        parser.error("--draws applies to --step permutation only")
    try:
        run(args.step, args.device, strict=not args.no_strict, draws=args.draws)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
