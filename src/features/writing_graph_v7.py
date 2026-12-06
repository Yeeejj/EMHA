"""
B3 writing_graph: graphological traits of the word and cursive crops --
v7, EXPLORATORY (EVALUATION_PROTOCOL.md section 9, Deviation 9).

Input: the raw manual crops listed in DATASET/metadata/crop_manifest.csv
(path column), under raw-4Page. They are opened read-only and never
written; the image is never rotated, deskewed or resized. Its background is
flattened with src.preprocessing.pipeline.flatten_background (as in
handcrafted.py) and the ink mask is src/features/ink_v7.ink_mask. A
manifest path outside raw-4Page (e.g. a processed crop) stops the build
(WritingPathError); there is no fallback.

Text lines (build note N10): a crop is split into text lines from its
smoothed row profile (text_lines); each ink component goes to the line
holding its centre row. A word crop is one line; a cursive sentence that
wraps is two. Baseline and gaps are measured per line.

9 features per crop:
  baseline_slope_deg  per line: lowest ink pixel of every ink column; the
                      baseline_trim share of the lowest and of the highest
                      of those y values dropped; least-squares line through
                      the rest, refit once without points farther than
                      baseline_outlier_frac x height from it; degrees,
                      positive = rising to the right.
                      Lines are averaged, weighted by fitted columns
  baseline_resid      std of each line's residuals / crop height, averaged
                      the same way
  slant_deg           shear angle in -slant_range..slant_range (slant_step)
                      maximising the sum of squared column counts of the
                      sheared mask; positive = right slant
  size_med, size_iqr  median and IQR of component heights / crop height
  gap_med             median width of empty column runs between the first
                      and last ink column of each line, pooled over lines
                      (runs < min_gap_px ignored) / crop width
  left_margin         first ink column / crop width
  ink_dark_mean       mean (255 - gray) over ink pixels
  stroke_width        2 x median distance transform on the skeleton
Per participant: the mean of each feature over four cell groups taken from
ALL_CELLS: word_RH, word_LH, word_UC (word cells by suffix) and cursive
(CS cells) -> 36 columns <group>__<feature> in
results/features/writing_graph_v7.csv.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from src.data.crop_manifest import ALL_CELLS
from src.features import ink_v7
from src.preprocessing.pipeline import flatten_background

FEATURES = (
    "baseline_slope_deg",
    "baseline_resid",
    "slant_deg",
    "size_med",
    "size_iqr",
    "gap_med",
    "left_margin",
    "ink_dark_mean",
    "stroke_width",
)
CURSIVE_GROUP = "cursive"


class WritingPathError(RuntimeError):
    """A manifest path does not point at a raw manual crop."""


def cell_groups(all_cells=ALL_CELLS) -> dict:
    """{group: cells}: word_<suffix> for W<k>_<suffix> cells, cursive for CS."""
    groups: dict = {}
    for cell in all_cells:
        if cell.startswith("CS"):
            groups.setdefault(CURSIVE_GROUP, []).append(cell)
        elif cell.startswith("W") and "_" in cell:
            groups.setdefault(f"word_{cell.split('_', 1)[1]}", []).append(cell)
    return {g: tuple(c) for g, c in groups.items()}


def writing_cells(all_cells=ALL_CELLS) -> tuple:
    return tuple(c for cells in cell_groups(all_cells).values() for c in cells)


def baseline_fit(mask: np.ndarray, cfg) -> tuple | None:
    """(slope, intercept, x, y) of the least-squares baseline in image
    coordinates (y down), or None when it is undefined."""
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size < 2:
        return None
    H = mask.shape[0]
    lowest = H - 1 - np.argmax(mask[::-1, cols], axis=0)
    n = lowest.size
    k = int(math.floor(cfg.drawing_v7.baseline_trim * n))
    keep = np.argsort(lowest, kind="mergesort")[k : n - k]
    x, y = cols[keep].astype(float), lowest[keep].astype(float)
    if keep.size < 2 or np.ptp(x) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    # One robust refit (build note N10): drop points farther than
    # baseline_outlier_frac x height from the first line (a short wrapped
    # word below the line, deep descenders) and fit again.
    near = (
        np.abs(y - (slope * x + intercept)) <= cfg.drawing_v7.baseline_outlier_frac * H
    )
    if 2 <= near.sum() < near.size and np.ptp(x[near]) > 0:
        x, y = x[near], y[near]
        slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), x, y


def baseline(mask: np.ndarray, cfg) -> tuple:
    """(slope in degrees, positive = rising to the right; residual std / height)."""
    fit = baseline_fit(mask, cfg)
    if fit is None:
        return math.nan, math.nan
    slope, intercept, x, y = fit
    resid = y - (slope * x + intercept)
    return float(math.degrees(math.atan(-slope))), float(resid.std() / mask.shape[0])


def slant(mask: np.ndarray, cfg) -> float:
    """Vertical-projection shear search; positive = right slant (degrees).

    For angle a, each ink pixel moves left by (height above the bottom row)
    x tan(a); the angle whose sheared columns are most concentrated (largest
    sum of squared column counts) is the slant. Ties go to the smallest |a|.
    """
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return math.nan
    v7 = cfg.drawing_v7
    height = (mask.shape[0] - 1 - rows).astype(float)
    best, best_score = math.nan, -1.0
    angles = np.arange(-v7.slant_range_deg, v7.slant_range_deg + 1, v7.slant_step_deg)
    for a in sorted(angles, key=lambda t: (abs(t), t)):
        x = np.rint(cols - height * math.tan(math.radians(a))).astype(np.int64)
        score = float(np.square(np.bincount(x - x.min())).sum())
        if score > best_score:
            best, best_score = float(a), score
    return best


def component_heights(mask: np.ndarray) -> np.ndarray:
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return stats[1:, cv2.CC_STAT_HEIGHT].astype(float)


def gap_runs(mask: np.ndarray, min_gap: int) -> np.ndarray:
    """Widths of empty column runs (>= min_gap) between the first and last
    ink column."""
    has_ink = mask.any(axis=0)
    cols = np.flatnonzero(has_ink)
    if cols.size < 2:
        return np.array([], dtype=float)
    inner = ~has_ink[cols[0] : cols[-1] + 1]
    edges = np.diff(np.concatenate(([0], inner.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return (ends - starts)[(ends - starts) >= min_gap].astype(float)


def gap_median(mask: np.ndarray, min_gap: int) -> float:
    """Median width of empty column runs between the first and last ink column."""
    runs = gap_runs(mask, min_gap)
    return float(np.median(runs)) if runs.size else math.nan


def line_bounds(mask: np.ndarray, cfg) -> list:
    """Rows separating text lines (empty for one line).

    The row profile (ink pixels per row) is smoothed over line_smooth_px
    rows. Peaks at least line_min_sep_frac x height apart with prominence
    >= line_prominence_frac x the profile maximum are line candidates; two
    neighbouring candidates are separate lines only when the lowest point
    between them is <= line_valley_frac x the smaller peak, otherwise they
    merge (ascenders, capitals). Fixed constants, nothing fit on the data.
    """
    v7 = cfg.drawing_v7
    profile = mask.sum(axis=1).astype(float)
    if profile.max() <= 0:
        return []
    smooth = uniform_filter1d(profile, size=max(1, v7.line_smooth_px), mode="constant")
    distance = max(1, int(round(v7.line_min_sep_frac * mask.shape[0])))
    peaks, _ = find_peaks(
        smooth, distance=distance, prominence=v7.line_prominence_frac * smooth.max()
    )
    if peaks.size < 2:
        return []
    bounds, last = [], int(peaks[0])
    for p in peaks[1:]:
        p = int(p)
        valley = last + int(np.argmin(smooth[last : p + 1]))
        if smooth[valley] <= v7.line_valley_frac * min(smooth[last], smooth[p]):
            bounds.append(valley)
            last = p
        elif smooth[p] > smooth[last]:
            last = p
    return bounds


def text_lines(mask: np.ndarray, cfg) -> list:
    """One mask per text line (top to bottom); each ink component goes to
    the line holding its centre row. A one-line crop returns [mask]."""
    bounds = line_bounds(mask, cfg)
    if not bounds:
        return [mask]
    n, labels, _, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    line_of = np.searchsorted(np.asarray(bounds), centroids[1:, 1], side="right")
    lines = []
    for k in range(len(bounds) + 1):
        ids = np.flatnonzero(line_of == k) + 1
        part = np.isin(labels, ids)
        if part.any():
            lines.append(part)
    return lines or [mask]


def lines_baseline(lines: list, cfg) -> tuple:
    """(slope degrees, residual std / height) over text lines, each line
    weighted by its fitted columns; (nan, nan) when no line has a baseline."""
    angles, resids, weights = [], [], []
    for line in lines:
        fit = baseline_fit(line, cfg)
        if fit is None:
            continue
        slope, intercept, x, y = fit
        resid = y - (slope * x + intercept)
        angles.append(math.degrees(math.atan(-slope)))
        resids.append(resid.std() / line.shape[0])
        weights.append(x.size)
    if not weights:
        return math.nan, math.nan
    w = np.asarray(weights, dtype=float)
    return (
        float(np.average(angles, weights=w)),
        float(np.average(resids, weights=w)),
    )


def prepared(gray: np.ndarray, cfg) -> tuple:
    """(flattened image, ink mask) of one raw word or cursive crop."""
    flat = flatten_background(
        np.asarray(gray, dtype=np.uint8), cfg.preprocessing.background_blur_ksize
    )
    return flat, ink_v7.ink_mask(flat, cfg)


def writing_features(gray: np.ndarray, cfg) -> dict:
    """The 9 B3 features of one raw (dark-on-white) word or cursive crop."""
    flat, mask = prepared(gray, cfg)
    if not mask.any():
        return {name: math.nan for name in FEATURES}
    H, W = mask.shape
    lines = text_lines(mask, cfg)
    slope, resid = lines_baseline(lines, cfg)
    heights = component_heights(mask)
    q75, q25 = np.percentile(heights, [75, 25])
    cols = np.flatnonzero(mask.any(axis=0))
    runs = np.concatenate([gap_runs(line, cfg.drawing_v7.min_gap_px) for line in lines])
    gap = float(np.median(runs)) if runs.size else math.nan
    return {
        "baseline_slope_deg": slope,
        "baseline_resid": resid,
        "slant_deg": slant(mask, cfg),
        "size_med": float(np.median(heights) / H),
        "size_iqr": float((q75 - q25) / H),
        "gap_med": gap / W if not math.isnan(gap) else math.nan,
        "left_margin": float(cols[0] / W),
        "ink_dark_mean": float((255.0 - flat[mask].astype(np.float64)).mean()),
        "stroke_width": ink_v7.stroke_width(mask),
    }


def check_raw_path(path, cfg) -> Path:
    """path, resolved, if it lies under raw-4Page and not under processed/."""
    resolved = Path(path).resolve()
    raw = Path(cfg.paths.raw4_dir).resolve()
    processed = Path(cfg.paths.processed_dir).resolve()
    if processed in resolved.parents or raw not in resolved.parents:
        raise WritingPathError(
            f"{path} is not a raw manual crop under {cfg.paths.raw4_dir}; B3 "
            "reads only the un-deskewed raw crops (Deviation 9) and has no "
            "fallback. Point crop_manifest.csv at raw-4Page."
        )
    return resolved


def _crop_row(pid: str, cell: str, path: str, cfg) -> dict:
    resolved = check_raw_path(path, cfg)
    with open(resolved, "rb") as handle, Image.open(handle) as im:
        gray = np.array(im.convert("L"))
    return {"participant_id": pid, "cell": cell, **writing_features(gray, cfg)}


def columns(all_cells=ALL_CELLS) -> list:
    return [f"{g}__{f}" for g in cell_groups(all_cells) for f in FEATURES]


def participant_table(crops: pd.DataFrame, pids, all_cells=ALL_CELLS) -> pd.DataFrame:
    """Mean of each feature per (participant, cell group); NaN-aware."""
    parts = []
    for group, cells in cell_groups(all_cells).items():
        part = crops[crops["cell"].isin(cells)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = part.groupby("participant_id")[list(FEATURES)].mean()
        parts.append(means.add_prefix(f"{group}__"))
    table = pd.concat(parts, axis=1).reindex(index=sorted(pids), columns=columns())
    table.index.name = "participant_id"
    return table.reset_index()


def build_table(manifest: pd.DataFrame, cfg, n_jobs: int = 1) -> tuple:
    """(participants x 36 table, per-crop table) from crop_manifest rows."""
    from joblib import Parallel, delayed

    rows = manifest[manifest["cell"].isin(writing_cells())]
    for path in rows["path"]:
        check_raw_path(path, cfg)
    records = Parallel(n_jobs=n_jobs)(
        delayed(_crop_row)(pid, cell, path, cfg)
        for pid, cell, path in zip(rows["participant_id"], rows["cell"], rows["path"])
    )
    crops = pd.DataFrame(records, columns=["participant_id", "cell", *FEATURES])
    pids = manifest["participant_id"].astype(str).unique()
    return participant_table(crops, pids), crops
