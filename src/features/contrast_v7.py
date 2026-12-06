"""
B2 contrast: within-person contrasts of the handcrafted crop features --
v7, EXPLORATORY (EVALUATION_PROTOCOL.md section 9, Deviation 9).

Input: results/features/handcrafted_crop.csv (one row per crop, written by
src/features/handcrafted.py), the word and cursive feature columns
(handcrafted.features_for_family("word"), the per-crop columns behind
lr_handcrafted). Cell groups come from src/data/crop_manifest.ALL_CELLS:

  rh_minus_lh    mean over word tasks k with both cells of
                 feature(W<k>_RH) - feature(W<k>_LH)
  uc_minus_rh    the same with _UC minus _RH
  cs_slope       least-squares slope of the feature over CS1..CS5 against
                 form order (the cell number)
  word_rh_slope  the same over the _RH word cells
Fewer than 2 pairs (differences) or points (slopes) with a value -> NaN.
Each contrast cancels part of a participant's own writing style; nothing is
fit across participants. Output: results/features/contrast_v7.csv, columns
<contrast>__<feature>.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.features.handcrafted import features_for_family

CONTRASTS = ("rh_minus_lh", "uc_minus_rh", "cs_slope", "word_rh_slope")
DIFFERENCES = {"rh_minus_lh": ("RH", "LH"), "uc_minus_rh": ("UC", "RH")}
SLOPES = {"cs_slope": "cursive", "word_rh_slope": "RH"}
MIN_POINTS = 2
_WORD = re.compile(r"^W(\d+)_([A-Z]+)$")
_CURSIVE = re.compile(r"^CS(\d+)$")


def feature_columns(crop_df: pd.DataFrame) -> list:
    """Numeric word/cursive handcrafted features present in crop_df."""
    return [
        c
        for c in features_for_family("word")
        if c in crop_df.columns and pd.api.types.is_numeric_dtype(crop_df[c])
    ]


def word_cells(all_cells) -> dict:
    """{(task number, suffix): cell} for W<k>_<suffix> cells."""
    out = {}
    for cell in all_cells:
        m = _WORD.match(cell)
        if m:
            out[(int(m.group(1)), m.group(2))] = cell
    return out


def slope_cells(all_cells, kind: str) -> dict:
    """{form order: cell} for the cursive cells or the word cells of a suffix."""
    if kind == "cursive":
        return {
            int(m.group(1)): cell for cell in all_cells if (m := _CURSIVE.match(cell))
        }
    return {k: c for (k, s), c in word_cells(all_cells).items() if s == kind}


def _slope(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Least-squares slope of every column of Y against x, NaN-aware."""
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, j])
        if ok.sum() < MIN_POINTS or np.ptp(x[ok]) == 0:
            continue
        xc = x[ok] - x[ok].mean()
        out[j] = float((xc * (Y[ok, j] - Y[ok, j].mean())).sum() / (xc * xc).sum())
    return out


def _difference(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Mean over tasks of A - B per feature; NaN if < MIN_POINTS pairs."""
    diff = A - B
    count = (~np.isnan(diff)).sum(axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(diff, axis=0) / np.where(count > 0, count, 1)
    return np.where(count >= MIN_POINTS, mean, np.nan)


def participant_contrasts(rows: pd.DataFrame, feats: list, all_cells) -> dict:
    """The four contrasts of one participant's crops (indexed by cell)."""
    values = rows.set_index("cell")[feats]
    nan = np.full(len(feats), np.nan)

    def get(cell):
        return values.loc[cell].to_numpy(dtype=float) if cell in values.index else nan

    words = word_cells(all_cells)
    out = {}
    for name, (a, b) in DIFFERENCES.items():
        tasks = sorted(
            {k for k, s in words if s == a} & {k for k, s in words if s == b}
        )
        A = np.array([get(words[(k, a)]) for k in tasks]).reshape(-1, len(feats))
        B = np.array([get(words[(k, b)]) for k in tasks]).reshape(-1, len(feats))
        out[name] = _difference(A, B)
    for name, kind in SLOPES.items():
        cells = slope_cells(all_cells, kind)
        order = sorted(cells)
        Y = np.array([get(cells[k]) for k in order]).reshape(-1, len(feats))
        out[name] = _slope(np.asarray(order, dtype=float), Y)
    return out


def build_table(crop_df: pd.DataFrame, all_cells) -> pd.DataFrame:
    """Participants x (4 x features) contrast table (NaN where undefined)."""
    feats = feature_columns(crop_df)
    if not feats:
        raise ValueError("handcrafted crop table has no word/cursive feature columns")
    df = crop_df.copy()
    df["participant_id"] = df["participant_id"].astype(str)
    columns = [f"{c}__{f}" for c in CONTRASTS for f in feats]
    records = {}
    for pid, rows in df.groupby("participant_id", sort=True):
        con = participant_contrasts(rows, feats, all_cells)
        records[pid] = np.concatenate([con[c] for c in CONTRASTS])
    table = pd.DataFrame.from_dict(records, orient="index", columns=columns)
    table.index.name = "participant_id"
    return table.reset_index()
