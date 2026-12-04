"""
Ink mask and stroke measurements shared by the v7 feature blocks
(drawing_proj_v7.py, writing_graph_v7.py) -- EXPLORATORY, Deviation 9.

Every function is pure and works on one image: nothing is fit on the
dataset. The mask is for measurement only; no image is ever written.

    dark_on_white(gray, cfg)      processed crops are stored inverted; undo it
                                  with embeddings_handwriting's rule
    ink_mask(gray, cfg)           Otsu (per image) -> clear pre-printed box
                                  rules near the edge (handcrafted's rule)
                                  -> drop components < min_component_px
    skeleton_stats(mask)          skeleton length and junction count
    stroke_width(mask)            2 x median distance transform on the skeleton
    contour_hull_ratio(mask)      outer-contour length / convex-hull perimeter
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from src.features.handcrafted import _remove_border_lines

# 8-neighbourhood without the centre pixel.
_NEIGHBOURS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
JUNCTION_MIN_NEIGHBOURS = 3


def dark_on_white(gray: np.ndarray, cfg) -> np.ndarray:
    """A processed crop as dark ink on white paper.

    Same rule as src/features/embeddings_handwriting._load_rgb: invert back
    only when processed crops are stored inverted.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    if cfg.handwriting_embedding.uninvert and cfg.preprocessing.invert:
        return 255 - gray
    return gray


def remove_small_components(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Keep 8-connected components with at least min_px pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_px) + 1
    return np.isin(labels, keep)


def ink_mask(gray: np.ndarray, cfg) -> np.ndarray:
    """Boolean ink mask of a dark-on-white uint8 image.

    Otsu's threshold is computed on this image alone; ink is the dark class.
    A flat image (no contrast) has no ink. Box rules within
    FeaturesConfig.border_band_px of an edge are cleared as in
    src/features/handcrafted.ink_mask, then components smaller than
    V7Config.min_component_px are removed.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.size == 0 or int(gray.max()) == int(gray.min()):
        return np.zeros(gray.shape, dtype=bool)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = gray <= thr
    fcfg = cfg.features
    mask = _remove_border_lines(mask, fcfg.border_band_px, fcfg.border_line_frac)
    return remove_small_components(mask, cfg.drawing_v7.min_component_px)


def skeleton(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask) if mask.any() else np.zeros(mask.shape, dtype=bool)


def skeleton_stats(mask: np.ndarray) -> dict:
    """{"skel_len": skeleton pixels, "n_junctions": pixels with >= 3
    skeleton neighbours (8-connectivity)}."""
    skel = skeleton(mask)
    if not skel.any():
        return {"skel_len": 0.0, "n_junctions": 0.0}
    neighbours = ndimage.convolve(
        skel.astype(np.uint8), _NEIGHBOURS, mode="constant", cval=0
    )
    junctions = skel & (neighbours >= JUNCTION_MIN_NEIGHBOURS)
    return {"skel_len": float(skel.sum()), "n_junctions": float(junctions.sum())}


def stroke_width(mask: np.ndarray) -> float:
    """2 x median Euclidean distance transform sampled on the skeleton (px)."""
    skel = skeleton(mask)
    if not skel.any():
        return float("nan")
    dist = ndimage.distance_transform_edt(mask)
    return float(2.0 * np.median(dist[skel]))


def contour_hull_ratio(mask: np.ndarray) -> float:
    """Total outer-contour length / total convex-hull perimeter of the ink
    components; 1 for convex blobs, larger for shaky or broken outlines."""
    if not mask.any():
        return float("nan")
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    outline = sum(cv2.arcLength(c, True) for c in contours)
    hull = sum(cv2.arcLength(cv2.convexHull(c), True) for c in contours)
    return float(outline / hull) if hull > 0 else float("nan")


def n_components(mask: np.ndarray) -> int:
    n, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return int(n - 1)
