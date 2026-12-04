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
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data.dataloader import labels_csv_path
from src.training import run_cnn, run_hybrid
from src.training.evaluator import bootstrap_ci, metrics
from src.training.splits import analysis_ids, label_pct
from src.utils.config import config

STEPS = ("preflight", "cnn", "hybrid", "report")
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


def run(step: str = "all", device: str = "auto", strict: bool = True) -> None:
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
    parser.add_argument("--step", choices=STEPS + ("all",), default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="warn instead of stopping when subset counts differ from the sheet",
    )
    args = parser.parse_args()
    try:
        run(args.step, args.device, strict=not args.no_strict)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
