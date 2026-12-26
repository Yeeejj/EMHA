"""
B1 drawing_proj: projective-drawing traits of D1-D4 -- v7, EXPLORATORY
(EVALUATION_PROTOCOL.md section 9, Deviation 9).

Input (V7Config.drawing_source = "raw", the default since 2026-12-06,
Deviation 9): the raw drawing crops listed in
DATASET/metadata/crop_manifest.csv (path column), under raw-3Page. They are
opened read-only and never written; the image is never rotated, deskewed or
resized. Its background is flattened as in handcrafted.py and the whole crop
is measured. At the processed 0.44x scale small marks (D2's dots) fall under
min_component_px and are erased, which is why raw replaced the plan's first
choice. drawing_source = "processed" (still supported) reads
processed_manifest.csv instead: each crop is un-inverted to dark-on-white
and measured inside the region where the resized crop sits on the canvas,
so the white padding is not counted as margin. A manifest path outside the
chosen source stops the build (DrawingPathError). Ink mask:
src/features/ink_v7.ink_mask (Otsu per image).

20 features per drawing (fractions are of the drawing region):
  size        bbox_area_frac, bbox_w_frac, bbox_h_frac
  placement   centroid_x, centroid_y, margin_left, margin_right,
              margin_top, margin_bottom
  pressure    ink_dark_mean, ink_dark_std, stroke_width
  detail      skel_len_norm, n_components, n_junctions
  empty space fill_ratio
  line        tremor (outer-contour length / convex-hull perimeter)
  symmetry    mirror_iou (ink bbox vs its left-right mirror)
  orientation principal_angle (main axis of ink coordinates, degrees from
              horizontal, counter-clockwise positive)
  shading     dense_frac (ink pixels whose shading_window x shading_window
              neighbourhood is more than shading_min_ink ink)
A crop with no ink gives NaN for all 20. Output, one row per participant:
results/features/drawing_proj_v7.csv with columns <cell>__<feature>.

    python -m src.analysis.run_v7 --step features
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from src.data.crop_manifest import DRAWING_CELLS
from src.features import ink_v7
from src.preprocessing.pipeline import flatten_background

FEATURES = (
    "bbox_area_frac",
    "bbox_w_frac",
    "bbox_h_frac",
    "centroid_x",
    "centroid_y",
    "margin_left",
    "margin_right",
    "margin_top",
    "margin_bottom",
    "ink_dark_mean",
    "ink_dark_std",
    "stroke_width",
    "skel_len_norm",
    "n_components",
    "n_junctions",
    "fill_ratio",
    "tremor",
    "mirror_iou",
    "principal_angle",
    "dense_frac",
)
FAMILY = "drawing"


def content_box(shape: tuple, cell: str, cfg) -> tuple:
    """(y0, y1, x0, x1) of the resized crop on a processed canvas of shape.

    Mirrors src/preprocessing/pipeline.preprocess_crop: the raw crop
    (CropConfig.expected_size_px, width x height) is resized by
    PreprocessingConfig.scale_factor, clipped to the canvas and centred.
    """
    canvas_h, canvas_w = shape[:2]
    raw_w, raw_h = cfg.crop.expected_size_px[cell]
    scale = cfg.preprocessing.scale_factor[FAMILY]
    h = min(max(1, round(raw_h * scale)), canvas_h)
    w = min(max(1, round(raw_w * scale)), canvas_w)
    y0, x0 = (canvas_h - h) // 2, (canvas_w - w) // 2
    return y0, y0 + h, x0, x0 + w


def principal_angle(rows: np.ndarray, cols: np.ndarray) -> float:
    """Main-axis angle of ink coordinates in degrees, (-90, 90]."""
    if rows.size < 2:
        return float("nan")
    x = cols.astype(float) - cols.mean()
    y = -(rows.astype(float) - rows.mean())
    cxx, cyy, cxy = float((x * x).mean()), float((y * y).mean()), float((x * y).mean())
    if cxx == cyy and cxy == 0.0:
        return float("nan")
    angle = 0.5 * math.degrees(math.atan2(2.0 * cxy, cxx - cyy))
    return 90.0 if angle == -90.0 else angle


def dense_fraction(mask: np.ndarray, window: int, min_ink: float) -> float:
    """Share of ink pixels whose centred window is more than min_ink ink."""
    if not mask.any():
        return float("nan")
    local = ndimage.uniform_filter(
        mask.astype(float), size=window, mode="constant", cval=0.0
    )
    return float((local[mask] > min_ink).mean())


def mirror_iou(sub: np.ndarray) -> float:
    flipped = sub[:, ::-1]
    union = np.logical_or(sub, flipped).sum()
    return float(np.logical_and(sub, flipped).sum() / union) if union else math.nan


def prepared(gray: np.ndarray, cell: str, cfg) -> np.ndarray:
    """Dark-on-white drawing region measured by B1 (V7Config.drawing_source).

    processed: un-invert, keep the placed-crop region (no canvas padding).
    raw: flatten the background (handcrafted.py's rule), whole crop.
    """
    if cfg.drawing_v7.drawing_source == "raw":
        return flatten_background(
            np.asarray(gray, dtype=np.uint8), cfg.preprocessing.background_blur_ksize
        )
    img = ink_v7.dark_on_white(gray, cfg)
    y0, y1, x0, x1 = content_box(img.shape, cell, cfg)
    return img[y0:y1, x0:x1]


def path_column(cfg) -> tuple:
    """(manifest file, path column) B1 reads, by V7Config.drawing_source."""
    source = cfg.drawing_v7.drawing_source
    if source == "processed":
        return "processed_manifest.csv", "processed_path"
    if source == "raw":
        return "crop_manifest.csv", "path"
    raise ValueError(f"drawing_source must be processed or raw, not {source!r}")


def drawing_features(gray: np.ndarray, cell: str, cfg) -> dict:
    """The 20 B1 features of one drawing crop (dict, NaN if blank)."""
    img = prepared(gray, cell, cfg)
    mask = ink_v7.ink_mask(img, cfg)
    if not mask.any():
        return {name: math.nan for name in FEATURES}
    H, W = mask.shape
    rows, cols = np.nonzero(mask)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    bh, bw = bottom - top + 1, right - left + 1
    darkness = 255.0 - img[mask].astype(np.float64)
    skel = ink_v7.skeleton_stats(mask)
    v7 = cfg.drawing_v7
    return {
        "bbox_area_frac": float(bh * bw / (H * W)),
        "bbox_w_frac": float(bw / W),
        "bbox_h_frac": float(bh / H),
        "centroid_x": float((cols.mean() + 0.5) / W),
        "centroid_y": float((rows.mean() + 0.5) / H),
        "margin_left": float(left / W),
        "margin_right": float((W - 1 - right) / W),
        "margin_top": float(top / H),
        "margin_bottom": float((H - 1 - bottom) / H),
        "ink_dark_mean": float(darkness.mean()),
        "ink_dark_std": float(darkness.std()),
        "stroke_width": ink_v7.stroke_width(mask),
        "skel_len_norm": float(skel["skel_len"] / math.hypot(bw, bh)),
        "n_components": float(ink_v7.n_components(mask)),
        "n_junctions": skel["n_junctions"],
        "fill_ratio": float(mask.sum() / (bh * bw)),
        "tremor": ink_v7.contour_hull_ratio(mask),
        "mirror_iou": mirror_iou(mask[top : bottom + 1, left : right + 1]),
        "principal_angle": principal_angle(rows, cols),
        "dense_frac": dense_fraction(mask, v7.shading_window, v7.shading_min_ink),
    }


def columns() -> list:
    return [f"{cell}__{f}" for cell in DRAWING_CELLS for f in FEATURES]


class DrawingPathError(RuntimeError):
    """A manifest path does not match V7Config.drawing_source."""


def check_path(path, cfg) -> Path:
    """path, resolved, if it lies where drawing_source says B1 reads from:
    raw-3Page for "raw", processed/ for "processed"."""
    resolved = Path(path).resolve()
    raw = Path(cfg.paths.raw3_dir).resolve()
    processed = Path(cfg.paths.processed_dir).resolve()
    want = raw if cfg.drawing_v7.drawing_source == "raw" else processed
    other = processed if want == raw else raw
    if want not in resolved.parents or other in resolved.parents:
        raise DrawingPathError(
            f"{path} is not under {want}; B1 reads only "
            f"{cfg.drawing_v7.drawing_source} drawing crops (Deviation 9)."
        )
    return resolved


def _crop_row(pid: str, cell: str, path: str, cfg) -> dict:
    path = check_path(path, cfg)
    with open(path, "rb") as handle, Image.open(handle) as im:
        gray = np.array(im.convert("L"))
    return {"participant_id": pid, "cell": cell, **drawing_features(gray, cell, cfg)}


def build_table(manifest: pd.DataFrame, cfg, n_jobs: int = 1) -> tuple:
    """(participants x 80 table, per-crop table) from manifest rows
    (processed_manifest or crop_manifest, see path_column).

    Missing crops (e.g. QC-dropped) leave their 20 columns NaN.
    """
    from joblib import Parallel, delayed

    rows = manifest[manifest["cell"].isin(DRAWING_CELLS)]
    records = Parallel(n_jobs=n_jobs)(
        delayed(_crop_row)(pid, cell, path, cfg)
        for pid, cell, path in zip(
            rows["participant_id"], rows["cell"], rows[path_column(cfg)[1]]
        )
    )
    crops = pd.DataFrame(records, columns=["participant_id", "cell", *FEATURES])
    wide = crops.set_index(["participant_id", "cell"])[list(FEATURES)].unstack("cell")
    wide.columns = [f"{cell}__{feat}" for feat, cell in wide.columns]
    pids = sorted(manifest["participant_id"].astype(str).unique())
    table = wide.reindex(index=pids, columns=columns())
    table.index.name = "participant_id"
    return table.reset_index(), crops
