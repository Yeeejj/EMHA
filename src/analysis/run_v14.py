"""
v14 -- ConvNeXt-Tiny fine-tuned end to end on the questionnaire score.
EXPLORATORY, post hoc, pre-registered (EVALUATION_PROTOCOL.md section 9,
Deviation 17; DOCS/plans/v14_plan.txt). Never part of the primary claim;
the primary model stays CNN-HMM v1 (run_hybrid.py). v1-v13 outputs are only
read.

Per outer fold f (folds.csv unchanged):
  train = every labeled respondent with outer_fold != f (middle band
          included); test = the primary-set respondents with outer_fold == f
  inner_train, inner_val = splits.inner_split(train, inner_val_fraction,
          seed + f)                 assert_no_leakage(outer) and (inner)
  one src.models.score_v14.ScoreConvNeXt for all task families, trained on
  every inner-train crop (target: the respondent's total_score,
  standardized with the inner-train mean/SD; Huber loss; batches of one
  family); AdamW + cosine; early stopping on inner-val participant
  macro-F1 (SAD when the mean predicted score <= cutoff); best epoch kept.
Participant score_hat = mean + SD x mean predicted z over crops;
prob_sad = 1 / (1 + exp((score_hat - cutoff) / SD)).
Rows: score_v14/convnext_ft (HEADLINE, all crops) and score_v14/<family>.
Permutation: N = V14Config.n_permutations full retrains; in draw k, fold f
the training respondents' (score, label) pairs are shuffled with
permutation_seed(seed, k, f) before the inner split's targets are read, so
training and early stopping see only shuffled targets; test labels true.
Every (draw, fold) is saved as it finishes and skipped on resume.

    python -m src.analysis.run_v14 --step snapshot
    python -m src.analysis.run_v14 --step preflight [--device cuda]
    python -m src.analysis.run_v14 --step fit [--device cuda]
    python -m src.analysis.run_v14 --step evaluate
    python -m src.analysis.run_v14 --step permutation [--draws 0-4] [--device cuda]
    python -m src.analysis.run_v14 --step report
    python -m src.analysis.run_v14 --step compare

Outputs (v14 paths only): results/score_v14/primary/ (run_config.json,
parts/fold<k>.csv, training.csv, predictions.csv, metrics.csv, per_fold.csv,
confusion.csv, paired.csv, permutation/, permutation.csv);
results/final/EXPLORATORY_v14.txt, fig_v14_rows.png;
<output_root>/logs/v14_<step>_<UTC>.log; <output_root>/v14_checksums_before.txt.
No checkpoints are written.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Sampler

from scripts import hash_tree
from src.analysis.permutation import p_value, permutation_seed
from src.data.dataloader import CropDataset, labels_csv_path, load_tables
from src.data.transforms import get_eval_transform, get_train_transform
from src.features.embeddings import resolve_device
from src.models.score_v14 import ScoreConvNeXt
from src.training import evaluator
from src.training import run_per_task_v3 as v3
from src.training import run_signal_v5 as v5
from src.training.run_baselines import PRED_COLUMNS, _rows
from src.training.splits import assert_no_leakage, fold_ids, inner_split
from src.utils.config import config
from src.utils.protocol_guard import is_synthetic_root, require_frozen_or_synthetic
from src.utils.seed import set_seed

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
EXECUTION_KEYS = ("amp", "batch_size")
PART_COLUMNS = ("participant_id", "cell", "task_family", "z_hat")
REPORT_HEADER = (
    "EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 17). Not part of the "
    "primary claim; the primary model remains CNN-HMM v1 (cnn_hmm_fused/fused). "
    "One pre-declared headline (score_v14/convnext_ft); every other row is "
    "descriptive."
)
LIMITATIONS = (
    "v14 is post hoc (Deviation 17), decided after the v1-v13 results were "
    "known; it is the fourteenth look at the same respondents, and v1-v13 "
    "all reached 0.57-0.58 accuracy. Its design was fixed and pushed before "
    "any v14 code or number existed. With N = 20 permutation draws the "
    "smallest possible p is 0.048. Fine-tuning about 300 respondents per "
    "fold is prone to over-fitting; early stopping uses about 45 inner-"
    "validation respondents, so the chosen epoch is noisy. Training "
    "includes the middle band. GPU training is not bit-for-bit "
    "reproducible. The label is a concurrent self-report, not a diagnosis."
)


# ---------------------------------------------------------------- paths


def output_dir(cfg=config) -> Path:
    v = cfg.score_v14
    return cfg.paths.results_dir / v.output_subdir / v.analysis


def part_path(fold: int, cfg=config) -> Path:
    return output_dir(cfg) / "parts" / f"fold{fold}.csv"


def info_path(fold: int, cfg=config) -> Path:
    return output_dir(cfg) / "parts" / f"fold{fold}.json"


def permutation_dir(cfg=config) -> Path:
    return output_dir(cfg) / "permutation"


def draw_part_path(perm: int, fold: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "parts" / f"perm_{perm:04d}" / f"fold{fold}.csv"


def draw_path(perm: int, cfg=config) -> Path:
    return permutation_dir(cfg) / "draws" / f"perm_{perm:04d}.json"


def final_dir(cfg=config) -> Path:
    return evaluator.output_dir(None, cfg)


def snapshot_path(cfg=config) -> Path:
    return Path(cfg.paths.output_root) / cfg.score_v14.snapshot_name


def log_path(step: str, cfg=config) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(cfg.paths.output_root)
        / cfg.score_v14.log_subdir
        / f"v14_{step}_{stamp}.log"
    )


def allowed_new(cfg=config) -> list:
    root = Path(cfg.paths.output_root).resolve()

    def rel(p: Path) -> str:
        return Path(p).resolve().relative_to(root).as_posix()

    v = cfg.score_v14
    return [
        rel(output_dir(cfg)) + "/",
        rel(final_dir(cfg) / v.report_name),
        rel(final_dir(cfg) / v.figure_rows),
    ]


def headline_key(cfg=config) -> tuple:
    return (cfg.score_v14.model, cfg.score_v14.headline_feature_set)


def v14_rows(cfg=config) -> list:
    v = cfg.score_v14
    return [headline_key(cfg)] + [(v.model, f) for f in v.families]


def reference_keys(cfg=config) -> list:
    return [(m, f) for m, f, _ in cfg.score_v14.references]


# ---------------------------------------------------------------- config


def check_config(cfg=config) -> None:
    v = cfg.score_v14
    if set(v.families) != {"drawing", "word", "cursive"}:
        raise ValueError("V14Config.families must be drawing, word and cursive")
    if v.headline_feature_set in v.families:
        raise ValueError("the headline feature set must differ from the families")
    if v.max_epochs < 1 or v.patience < 1 or v.n_permutations < 1:
        raise ValueError("max_epochs, patience and n_permutations must be >= 1")
    if v.n_bootstrap != cfg.evaluation.n_bootstrap:
        raise ValueError("V14Config.n_bootstrap must equal EvalConfig.n_bootstrap")
    if v.seed != cfg.training.seed:
        raise ValueError("V14Config.seed must equal TrainingConfig.seed")
    if v.analysis not in cfg.evaluation.analyses:
        raise ValueError(f"analysis {v.analysis!r} is not an evaluator analysis")


def settings(cfg=config) -> dict:
    v = asdict(cfg.score_v14)
    for key in EXECUTION_KEYS:
        v.pop(key)
    return json.loads(
        json.dumps(
            {
                "score_v14": v,
                "augment": asdict(cfg.augment),
                "inner_val_fraction": cfg.cv.inner_val_fraction,
                "cutoff": cfg.labeling.cutoff,
                "threshold": cfg.aggregate.threshold,
                "seed": cfg.training.seed,
                "n_splits": cfg.cv.n_splits,
                "folds_sha256": v3._sha256(v3.folds_path(cfg)),
                "labels_sha256": v3._sha256(labels_csv_path(cfg)),
                "manifest_sha256": v3._sha256(
                    cfg.paths.metadata_dir / "processed_manifest.csv"
                ),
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
                f"{path} records different settings ({changed}); v14 runs once "
                "(Deviation 17). Log an addendum under Deviation 17 before any "
                "rerun; never delete the existing v14 outputs."
            )
        return
    v3._write_json(want, path)


def _start(cfg=config) -> Path:
    require_frozen_or_synthetic(cfg, "run_v14")
    check_config(cfg)
    out = output_dir(cfg)
    check_settings(out / "run_config.json", settings(cfg))
    return out


# ---------------------------------------------------------------- data


def fold_sets(fold: int, ctx, cfg=config, sad: dict | None = None) -> tuple:
    """(inner_train, inner_val, test): every labeled respondent outside the
    fold trains (split once more for early stopping); the fold's primary
    respondents test. sad ({id: is_sad} of the training respondents, e.g.
    shuffled in a permutation draw) replaces their labels in the inner
    split's stratification."""
    train, _ = fold_ids(ctx.folds, fold, ctx.full)
    _, test = fold_ids(ctx.folds, fold, ctx.primary)
    assert_no_leakage(train, test)
    if set(test) & ctx.middle():
        raise ValueError(f"fold {fold}: a test respondent is in the middle band")
    table = ctx.labels.reset_index()
    if sad is not None:
        col = cfg.labeling.label_column
        table = table[table["participant_id"].isin(train)].copy()
        table[col] = [SAD if sad[p] else HAPPY for p in table["participant_id"]]
    inner_train, inner_val = inner_split(
        train, table, cfg.cv.inner_val_fraction, cfg.training.seed + fold
    )
    assert_no_leakage(inner_train, inner_val, test)
    return list(inner_train), list(inner_val), list(test)


def targets(ctx, train: list, fold: int, perm: int | None, cfg=config) -> tuple:
    """({id: score}, {id: is_sad}) for the training respondents; in a
    permutation draw their (score, label) pairs are shuffled together with
    permutation_seed(seed, perm, fold)."""
    ids = sorted(train)
    s = ctx.column(cfg.score_v14.score_column, ids).astype(float)
    sad = ctx.is_sad(ids, cfg)
    if not np.isfinite(s).all():
        raise ValueError("missing total_score among the training respondents")
    if perm is not None:
        rng = np.random.default_rng(permutation_seed(cfg.training.seed, perm, fold))
        order = rng.permutation(len(ids))
        s, sad = s[order], sad[order]
    return dict(zip(ids, s)), dict(zip(ids, sad))


class ScoreCrops(Dataset):
    """CropDataset items with a standardized score target."""

    def __init__(self, crops: CropDataset, z: dict):
        self.crops = crops
        self.z = z
        table = crops.table
        self.families = table["task_family"].to_numpy()

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, idx: int) -> dict:
        item = self.crops[idx]
        item["z"] = np.float32(self.z.get(item["participant_id"], np.nan))
        return item


class FamilyBatches(Sampler):
    """Batches that each hold one task family (canvases differ); shuffled
    within and across families with a seeded generator when shuffle."""

    def __init__(self, families, batch_size: int, shuffle: bool, seed: int):
        self.families = np.asarray(families)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def _batches(self) -> list:
        out = []
        for fam in sorted(set(self.families)):
            idx = np.flatnonzero(self.families == fam)
            if self.shuffle:
                idx = self.rng.permutation(idx)
            out += [
                idx[i : i + self.batch_size].tolist()
                for i in range(0, len(idx), self.batch_size)
            ]
        if self.shuffle:
            out = [out[i] for i in self.rng.permutation(len(out))]
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        return sum(
            -(-int((self.families == f).sum()) // self.batch_size)
            for f in set(self.families)
        )


def _crops(tables, ids, train: bool, cfg=config) -> CropDataset:
    manifest, labels, dropped = tables
    # one transform for every family: the project transforms have no
    # family-specific step (task_family is accepted for interface symmetry)
    transform = (get_train_transform if train else get_eval_transform)(
        cfg, cfg.score_v14.families[0]
    )
    return CropDataset(
        manifest,
        labels,
        list(ids),
        list(cfg.score_v14.families),
        transform=transform,
        dropped=dropped,
    )


def _loader(ds: ScoreCrops, shuffle: bool, seed: int, cfg=config) -> DataLoader:
    return DataLoader(
        ds,
        batch_sampler=FamilyBatches(
            ds.families, cfg.score_v14.batch_size, shuffle, seed
        ),
        num_workers=cfg.data.num_workers,
    )


# ---------------------------------------------------------------- training


def _macro_f1(y_sad, pred_sad) -> float:
    return float(
        f1_score(
            y_sad, pred_sad, labels=[False, True], average="macro", zero_division=0
        )
    )


def predict_crops(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            z = model(batch["image"].to(device)).float().cpu().numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "participant_id": list(batch["participant_id"]),
                        "cell": list(batch["cell"]),
                        "task_family": list(batch["task_family"]),
                        "z_hat": z,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def participant_scores(crops: pd.DataFrame, mean: float, sd: float, families=None):
    """Series participant_id -> score_hat (mean z over the given families)."""
    part = crops if families is None else crops[crops["task_family"].isin(families)]
    return mean + sd * part.groupby("participant_id")["z_hat"].mean()


def train_fold(fold, ctx, tables, device, cfg=config, perm=None) -> tuple:
    """(test crop predictions, info) of one outer fold, never touching a test
    label. perm None trains on the true targets."""
    v = cfg.score_v14
    train, _ = fold_ids(ctx.folds, fold, ctx.full)
    score, sad = targets(ctx, list(train), fold, perm, cfg)
    inner_train, inner_val, test = fold_sets(
        fold, ctx, cfg, sad=None if perm is None else sad
    )
    s_tr = np.array([score[p] for p in inner_train])
    mean, sd = float(s_tr.mean()), float(s_tr.std())
    if not sd > 0:
        raise ValueError(f"fold {fold}: inner-train scores have zero spread")
    z = {p: (score[p] - mean) / sd for p in inner_train}
    seed = cfg.training.seed + fold + (0 if perm is None else 1000 * (perm + 1))
    set_seed(seed, deterministic=False)
    train_ds = ScoreCrops(_crops(tables, inner_train, True, cfg), z)
    val_ds = ScoreCrops(_crops(tables, inner_val, False, cfg), {})
    test_ds = ScoreCrops(_crops(tables, test, False, cfg), {})
    train_loader = _loader(train_ds, True, seed, cfg)
    val_loader = _loader(val_ds, False, seed, cfg)

    model = ScoreConvNeXt(cfg).to(device)
    opt = torch.optim.AdamW(model.param_groups(cfg), weight_decay=v.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=v.max_epochs)
    use_amp = bool(v.amp) and device.startswith("cuda")
    scaler = torch.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.HuberLoss(delta=v.huber_delta)
    val_truth = pd.Series({p: sad[p] for p in inner_val})

    best, best_f1, best_epoch, waited, history = None, -1.0, -1, 0, []
    began = time.perf_counter()
    for epoch in range(v.max_epochs):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["z"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss = loss_fn(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(y)
            n += len(y)
        sched.step()
        val_hat = participant_scores(predict_crops(model, val_loader, device), mean, sd)
        f1 = _macro_f1(
            val_truth.loc[val_hat.index].to_numpy(bool),
            (val_hat <= cfg.labeling.cutoff).to_numpy(),
        )
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_f1": f1})
        if f1 > best_f1:
            best, best_f1, best_epoch, waited = (
                copy.deepcopy(model.state_dict()),
                f1,
                epoch,
                0,
            )
        else:
            waited += 1
            if waited >= v.patience:
                break
    model.load_state_dict(best)
    crops = predict_crops(model, _loader(test_ds, False, seed, cfg), device)
    info = {
        "fold": fold,
        "perm": perm,
        "n_inner_train": len(inner_train),
        "n_inner_val": len(inner_val),
        "n_test": len(test),
        "mean": mean,
        "sd": sd,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "epochs_run": len(history),
        "minutes": (time.perf_counter() - began) / 60,
        "history": history,
    }
    return crops, info


def _write_atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read_part(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"participant_id": str, "cell": str})


def fold_rows(crops, info, ctx, cfg=config) -> pd.DataFrame:
    """Prediction rows (headline + one per family) of one fold."""
    v = cfg.score_v14
    labels = ctx.labels[cfg.labeling.label_column]
    frames = []
    for fs, fams in [(v.headline_feature_set, None)] + [(f, [f]) for f in v.families]:
        hat = participant_scores(crops, info["mean"], info["sd"], fams)
        ids = sorted(hat.index)
        prob = 1.0 / (
            1.0 + np.exp((hat.loc[ids].to_numpy() - cfg.labeling.cutoff) / info["sd"])
        )
        frames.append(
            _rows(
                v.analysis, v.model, fs, info["fold"], ids, labels, prob, ctx.middle()
            )[list(PRED_COLUMNS)]
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- steps


def preflight(cfg=config, device: str | None = None) -> dict:
    """Counts, fold and inner-split sizes, canvas sizes, and one forward
    pass per family. No training, no metric."""
    require_frozen_or_synthetic(cfg, "run_v14")
    check_config(cfg)
    v = cfg.score_v14
    hashes = v3._check_hashes(cfg)
    ctx = v5.context(cfg)
    sad = ctx.is_sad(ctx.primary, cfg)
    n, n_sad = len(ctx.primary), int(sad.sum())
    n_happy = n - n_sad
    majority = max(n_sad, n_happy) / n
    synthetic = is_synthetic_root(cfg.paths.data_root)
    if not synthetic:
        want = (v.expected_n_primary, v.expected_n_happy, v.expected_n_sad)
        if (n, n_happy, n_sad) != want or round(majority, 3) != v.expected_majority:
            raise RuntimeError(
                f"primary set n = {n} ({n_happy}/{n_sad}), majority "
                f"{majority:.3f}; expected {want[0]} ({want[1]}/{want[2]}), "
                f"{v.expected_majority}. Stop."
            )
    s_all = ctx.column(v.score_column, ctx.full).astype(float)
    lab = ctx.is_sad(ctx.full, cfg)
    wrong = int(((s_all > cfg.labeling.cutoff) & lab).sum()) + int(
        ((s_all < cfg.labeling.cutoff) & ~lab).sum()
    )
    if wrong:
        raise ValueError(f"{wrong} labels disagree with total_score vs the cutoff")
    folds = {}
    for fold in range(cfg.cv.n_splits):
        tr, va, te = fold_sets(fold, ctx, cfg)
        folds[fold] = {
            "n_inner_train": len(tr),
            "n_inner_val": len(va),
            "n_test": len(te),
            "n_test_sad": int(ctx.is_sad(te, cfg).sum()),
        }
    tables = load_tables(cfg)
    device = resolve_device(device)
    model = ScoreConvNeXt(cfg).to(device).eval()
    ds = _crops(tables, ctx.full, False, cfg)
    canvases, n_crops = {}, {}
    for fam in v.families:
        idx = np.flatnonzero(ds.table["task_family"].to_numpy() == fam)
        if len(idx) == 0:
            raise ValueError(f"no {fam} crops")
        n_crops[fam] = int(len(idx))
        x = ds[int(idx[0])]["image"].unsqueeze(0).to(device)
        canvases[fam] = list(x.shape[-2:])
        with torch.no_grad():
            out = model(x)
        if out.shape != (1,) or not torch.isfinite(out).all():
            raise ValueError(f"{fam}: bad forward output {tuple(out.shape)}")
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    refs = {}
    for m, f, rel in v.references:
        path = cfg.paths.results_dir / rel
        refs[f"{m}/{f}"] = path.is_file()
        if not path.is_file() and not synthetic:
            raise FileNotFoundError(f"reference {m}/{f} not found at {path}")
    summary = {
        "analysis": v.analysis,
        "synthetic_root": synthetic,
        **hashes,
        "device": device,
        "n_labeled": len(ctx.full),
        "n_primary": n,
        "n_primary_happy": n_happy,
        "n_primary_sad": n_sad,
        "majority": round(majority, 4),
        "canvas_hw": canvases,
        "n_crops": n_crops,
        "parameters": {"total": n_params, "trained": n_train},
        "folds": folds,
        "references_found": refs,
        "headline": "/".join(headline_key(cfg)),
        "n_permutations": v.n_permutations,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


def step_fit(cfg=config, device: str | None = None) -> Path:
    """parts/fold<k>.csv per finished fold (resume), then predictions.csv
    and training.csv. No metric printed."""
    out = _start(cfg)
    ctx = v5.context(cfg)
    tables = load_tables(cfg)
    device = resolve_device(device)
    frames, infos = [], []
    for fold in range(cfg.cv.n_splits):
        part, ipath = part_path(fold, cfg), info_path(fold, cfg)
        if part.is_file() and ipath.is_file():
            print(f"resume: fold {fold} done", flush=True)
            crops = _read_part(part)
            info = json.loads(ipath.read_text(encoding="utf-8"))
        else:
            crops, info = train_fold(fold, ctx, tables, device, cfg)
            _write_atomic_csv(crops[list(PART_COLUMNS)], part)
            _write_atomic_json(info, ipath)
            print(
                f"fit fold {fold}: {info['minutes']:.1f} min, best epoch "
                f"{info['best_epoch']} of {info['epochs_run']}",
                flush=True,
            )
        frames.append(fold_rows(crops, info, ctx, cfg))
        infos.append({k: x for k, x in info.items() if k != "history"})
    preds = pd.concat(frames, ignore_index=True).sort_values(
        ["model", "feature_set", "fold", "participant_id"], ignore_index=True
    )
    v3.write_part(pd.DataFrame(infos), out / "training.csv")
    path = out / "predictions.csv"
    v3.write_part(preds, path)
    read_predictions(cfg)
    print(f"fit: {len(v14_rows(cfg))} v14 rows, {len(preds)} predictions -> {path}")
    return path


def read_predictions(cfg=config) -> pd.DataFrame:
    path = output_dir(cfg) / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step fit first")
    return evaluator.validate(
        pd.read_csv(path, dtype={"participant_id": str}),
        cfg.score_v14.analysis,
        str(path),
        cfg,
    )


def reference_predictions(ids: list, cfg=config) -> pd.DataFrame:
    """The descriptive reference rows on the same respondents (empty for a
    reference that does not exist, synthetic roots only)."""
    frames = []
    for m, f, rel in cfg.score_v14.references:
        path = cfg.paths.results_dir / rel
        if not path.is_file():
            if is_synthetic_root(cfg.paths.data_root):
                continue
            raise FileNotFoundError(f"reference {m}/{f} not found at {path}")
        frame = pd.read_csv(path, dtype={"participant_id": str})
        part = frame[(frame["model"] == m) & (frame["feature_set"] == f)]
        part = part[part["analysis"] == cfg.score_v14.analysis]
        if sorted(part["participant_id"]) != sorted(ids):
            raise ValueError(f"reference {m}/{f} covers other respondents")
        frames.append(part[list(PRED_COLUMNS)])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def step_evaluate(cfg=config) -> Path:
    out = _start(cfg)
    v = cfg.score_v14
    preds = read_predictions(cfg)
    head = preds[
        (preds["model"] == headline_key(cfg)[0])
        & (preds["feature_set"] == headline_key(cfg)[1])
    ]
    refs = reference_predictions(sorted(head["participant_id"]), cfg)
    frame = pd.concat([preds, refs], ignore_index=True) if len(refs) else preds
    result = evaluator.evaluate(evaluator.analysis_frame(frame, v.analysis), cfg)
    written = []
    for name, table in (
        ("metrics.csv", result.comparison),
        ("per_fold.csv", result.per_fold),
        ("confusion.csv", result.confusion),
    ):
        path = out / name
        table.to_csv(path, index=False)
        written.append(path)
    a = result.groups[(v.analysis, *headline_key(cfg))]
    rows = []
    for key in reference_keys(cfg):
        if (v.analysis, *key) not in result.groups:
            continue
        delta, lo, hi = evaluator.paired_diff_ci(
            a,
            result.groups[(v.analysis, *key)],
            "macro_f1",
            cfg.evaluation.n_bootstrap,
            cfg.training.seed,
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
    pd.DataFrame(
        rows,
        columns=["role", "model", "reference", "delta_macro_f1", "ci_low", "ci_high"],
    ).to_csv(path, index=False)
    written.append(path)
    for path in written:
        print(f"Written: {path}")
    return out


# ---------------------------------------------------------------- permutation


def _scores(y_sad: np.ndarray, prob: np.ndarray, cfg=config) -> tuple:
    pred = prob >= cfg.aggregate.threshold
    return _macro_f1(y_sad, pred), float(accuracy_score(y_sad, pred))


def null_draw(perm: int, ctx, tables, device, cfg=config) -> dict:
    """One full retrain with shuffled training targets; per-fold parts
    resume. Returns {macro_f1, accuracy} of the headline on the true test
    labels."""
    path = draw_path(perm, cfg)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for fold in range(cfg.cv.n_splits):
        part = draw_part_path(perm, fold, cfg)
        ipath = part.with_suffix(".json")
        if part.is_file() and ipath.is_file():
            print(f"resume: permutation {perm} fold {fold} done", flush=True)
            crops = _read_part(part)
            info = json.loads(ipath.read_text(encoding="utf-8"))
        else:
            crops, info = train_fold(fold, ctx, tables, device, cfg, perm=perm)
            _write_atomic_csv(crops[list(PART_COLUMNS)], part)
            _write_atomic_json({k: x for k, x in info.items() if k != "history"}, ipath)
            print(
                f"permutation {perm} fold {fold}: {info['minutes']:.1f} min",
                flush=True,
            )
        frames.append(fold_rows(crops, info, ctx, cfg))
    preds = pd.concat(frames, ignore_index=True)
    head = preds[preds["feature_set"] == cfg.score_v14.headline_feature_set]
    f1, acc = _scores(
        (head["label"] == SAD).to_numpy(), head["prob_sad"].to_numpy(), cfg
    )
    result = {"perm": perm, "macro_f1": f1, "accuracy": acc}
    _write_atomic_json(result, path)
    return result


def parse_draws(text: str | None, n: int) -> range:
    if text is None:
        return range(n)
    lo, _, hi = text.partition("-")
    a, b = int(lo), int(hi or lo)
    if not 0 <= a <= b < n:
        raise ValueError(f"--draws must lie within 0-{n - 1}")
    return range(a, b + 1)


def step_permutation(
    cfg=config, device: str | None = None, draws: str | None = None
) -> Path | None:
    """Run the draws given (all by default); write permutation.csv once all
    N draws exist."""
    out = _start(cfg)
    v = cfg.score_v14
    ctx = v5.context(cfg)
    tables = load_tables(cfg)
    device = resolve_device(device)
    for perm in parse_draws(draws, v.n_permutations):
        began = time.perf_counter()
        res = null_draw(perm, ctx, tables, device, cfg)
        saved = sum(draw_path(k, cfg).is_file() for k in range(v.n_permutations))
        print(
            f"draw {perm} done ({(time.perf_counter() - began) / 60:.1f} min this "
            f"session); {saved} of {v.n_permutations} draws saved; null "
            f"macro-F1 {res['macro_f1']:.3f}",
            flush=True,
        )
    done = [k for k in range(v.n_permutations) if draw_path(k, cfg).is_file()]
    if len(done) < v.n_permutations:
        print(f"{len(done)} of {v.n_permutations} draws saved; run the rest next")
        return None
    null = np.array(
        [
            [d["macro_f1"], d["accuracy"]]
            for d in (
                json.loads(draw_path(k, cfg).read_text(encoding="utf-8"))
                for k in range(v.n_permutations)
            )
        ]
    )
    preds = read_predictions(cfg)
    model, fs = headline_key(cfg)
    part = preds[(preds["model"] == model) & (preds["feature_set"] == fs)]
    obs_f1, obs_acc = _scores(
        (part["label"] == SAD).to_numpy(), part["prob_sad"].to_numpy(), cfg
    )
    table = pd.DataFrame(
        [
            {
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
    target = cfg.score_v14.target_accuracy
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
    v = cfg.score_v14
    for name in (
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "training.csv",
    ):
        if not (out / name).is_file():
            raise FileNotFoundError(f"{out / name} not found; run the earlier steps")
    metrics = pd.read_csv(out / "metrics.csv")
    per_fold = pd.read_csv(out / "per_fold.csv")
    confusion = pd.read_csv(out / "confusion.csv")
    paired = pd.read_csv(out / "paired.csv")
    training = pd.read_csv(out / "training.csv")
    perm_file = out / "permutation.csv"
    perm = pd.read_csv(perm_file).iloc[0] if perm_file.is_file() else None

    def row_of(model, fs):
        hit = metrics[(metrics["model"] == model) & (metrics["feature_set"] == fs)]
        if hit.empty:
            raise ValueError(f"{model}/{fs} missing from metrics.csv")
        return hit.iloc[0]

    order = v14_rows(cfg) + [
        k
        for k in reference_keys(cfg)
        if ((metrics["model"] == k[0]) & (metrics["feature_set"] == k[1])).any()
    ]
    table = pd.DataFrame([row_of(m, f) for m, f in order])
    head = row_of(*headline_key(cfg))
    n, n_sad = int(head["n_participants"]), int(head["n_sad"])
    majority = max(n_sad, n - n_sad) / n
    lines = [
        REPORT_HEADER,
        "EMHA v14 -- ConvNeXt-Tiny fine-tuned end to end on the score",
        "",
        "1. Data and setting",
        f" test: the primary set, n = {n} (SAD {n_sad}, HAPPY {n - n_sad}); "
        f"majority {majority:.3f}",
        " training per fold: every labeled respondent outside the fold (middle "
        "band included), split again for early stopping",
        f" trained stages {list(v.trainable_stages)}; at most {v.max_epochs} "
        f"epochs, patience {v.patience}; SAD when predicted score <= "
        f"{cfg.labeling.cutoff:g}",
        " best epoch per fold: "
        + ", ".join(
            f"{int(r['best_epoch'])}/{int(r['epochs_run'])}"
            for _, r in training.sort_values("fold").iterrows()
        )
        + "; minutes per fold: "
        + ", ".join(f"{m:.0f}" for m in training.sort_values("fold")["minutes"]),
        "",
        f"2. Pre-declared headline: {'/'.join(headline_key(cfg))}",
        f" {_metric_line(head)}; majority (evaluator, training-fold) "
        f"{head['majority_baseline']:.3f}",
    ]
    if perm is None:
        n_done = sum(draw_path(k, cfg).is_file() for k in range(v.n_permutations))
        lines.append(
            f" permutation test: NOT COMPLETE ({n_done} of {v.n_permutations} "
            "draws); no p is reported (plan section 5)"
        )
    else:
        lines += [
            f" permutation test (N = {int(perm['n'])} full retrains, seed "
            f"{int(perm['seed'])}; smallest possible p "
            f"{1 / (int(perm['n']) + 1):.3f}):",
            f"  macro-F1 p = {perm['p_macro_f1']:.4f} (null mean "
            f"{perm['null_mean_macro_f1']:.3f})",
            f"  accuracy p = {perm['p_accuracy']:.4f} (null mean "
            f"{perm['null_mean_accuracy']:.3f})",
        ]
    lines.append(" per fold (macro-F1 / accuracy / n):")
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
    lines += ["", "3. All rows (descriptive except the headline; references quoted)"]
    for (m, f), (_, r) in zip(order, table.iterrows()):
        tag = " HEADLINE" if (m, f) == headline_key(cfg) else ""
        tag = " REFERENCE" if (m, f) in reference_keys(cfg) else tag
        lines.append(f" {m}/{f}: {_metric_line(r)}{tag}")
    lines += ["", "4. Paired macro-F1 differences (descriptive)"]
    for _, r in paired.iterrows():
        lines.append(
            f" {r['model']} - {r['reference']}: {r['delta_macro_f1']:+.3f} "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        )
    lines += [
        "",
        "5. How to read it (plan section 6, written before any v14 number)",
        f" Compare with the majority baseline {majority:.3f}, v13 and v12. With",
        " N = 20 the smallest p is 0.048. A p below 0.05 shows a signal; it does",
        f" not show the {v.target_accuracy:.0%} target.",
        "",
        f"6. Limitations. {LIMITATIONS}",
    ]
    final = final_dir(cfg)
    final.mkdir(parents=True, exist_ok=True)
    path = final / v.report_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_rows(table, majority, final / v.figure_rows, cfg)
    print(f"Written: {path}")
    print(f"Written: {final / v.figure_rows}")
    return path


# ---------------------------------------------------------------- snapshot


def step_snapshot(cfg=config) -> Path:
    path = snapshot_path(cfg)
    if path.exists():
        raise RuntimeError(f"{path} already exists; snapshots are never overwritten")
    tops = list(cfg.score_v14.snapshot_tops)
    rows = hash_tree.snapshot(Path(cfg.paths.output_root), tops)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"v14 hash_tree snapshot of {Path(cfg.paths.output_root).as_posix()}\n"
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
        list(cfg.score_v14.snapshot_tops),
        allowed_new(cfg),
    )
    for key, paths in diff.items():
        print(f"{key}: {len(paths)}")
    for key in ("changed", "missing", "new_outside_allowed"):
        for p in diff[key]:
            print(f"  {key}: {p}")
    if any(diff[k] for k in ("changed", "missing", "new_outside_allowed")):
        raise RuntimeError(
            "compare FAILED: files changed or appeared outside v14 paths since "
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


def run_step(step: str, cfg=config, device=None, draws=None):
    if step == "snapshot":
        return step_snapshot(cfg)
    if step == "preflight":
        return preflight(cfg, device)
    if step == "fit":
        return step_fit(cfg, device)
    if step == "evaluate":
        return step_evaluate(cfg)
    if step == "permutation":
        return step_permutation(cfg, device, draws)
    if step == "report":
        return step_report(cfg)
    if step == "compare":
        return step_compare(cfg)
    raise ValueError(f"unknown step {step!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step", choices=STEPS, required=True)
    parser.add_argument("--device", default=None, help="cpu | cuda (default auto)")
    parser.add_argument("--draws", default=None, help="permutation draws, e.g. 0-4")
    args = parser.parse_args(argv)
    if args.draws is not None and args.step != "permutation":
        parser.error("--draws only applies to --step permutation")
    path = log_path(args.step, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        with contextlib.redirect_stdout(tee):
            print(f"v14 --step {args.step} | log {path}")
            try:
                run_step(args.step, config, device=args.device, draws=args.draws)
            except Exception as exc:  # logged, then re-raised for a non-zero exit
                print(f"ERROR: {type(exc).__name__}: {exc}")
                raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
