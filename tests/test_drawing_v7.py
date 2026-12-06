"""Tests for v7 (drawing + writing traits + contrast, exploratory,
Deviation 9). Synthetic data only."""

import math

import cv2
import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v7 as v7
from src.data import crop_manifest
from src.data.crop_manifest import ALL_CELLS
from src.features import contrast_v7, drawing_proj_v7, ink_v7, writing_graph_v7
from src.features import handcrafted
from src.preprocessing import pipeline
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.training.splits import assert_no_leakage
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 40
N_DRAWS = 4
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("baselines", "pca_components"): 4,
    ("drawing_v7", "inner_cv"): 2,
    ("drawing_v7", "ridge_alphas"): (1.0, 100.0),
    ("drawing_v7", "rf_trees"): 20,
    ("drawing_v7", "n_permutations"): N_DRAWS,
    ("drawing_v7", "permutation_chunk"): 3,
    ("drawing_v7", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
WORD_SHAPE = (174, 1342)
CURSIVE_SHAPE = (174, 1342)


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- B1


@pytest.fixture
def processed_source(monkeypatch):
    """B1 on processed canvases (the plan's first choice, still supported)."""
    monkeypatch.setattr(config.drawing_v7, "drawing_source", "processed")


def _canvas(cell="D3"):
    w, h = config.preprocessing.canvas_size["drawing"]
    return np.zeros((h, w), dtype=np.uint8), drawing_proj_v7.content_box(
        (h, w), cell, config
    )


def _processed(draw, cell="D3"):
    """Inverted processed canvas (dark paper, bright ink) with draw(img, box)."""
    img, box = _canvas(cell)
    white = np.full(img.shape, 255, dtype=np.uint8)
    draw(white, box)
    return 255 - white


def test_content_box_matches_the_preprocessing_layout():
    w, h = config.preprocessing.canvas_size["drawing"]
    raw = np.full(config.crop.expected_size_px["D1"][::-1], 255, dtype=np.uint8)
    raw[0, :] = 0
    raw[-1, :] = 0
    out = 255 - pipeline.preprocess_crop(raw, "drawing", config.preprocessing)
    y0, y1, x0, x1 = drawing_proj_v7.content_box(out.shape, "D1", config)
    rows = np.flatnonzero((out < 200).any(axis=1))
    assert abs(rows[0] - y0) <= 1 and abs(rows[-1] - (y1 - 1)) <= 1
    assert (x0, x1) == (0, w) and out.shape == (h, w)


def test_centred_square_gives_known_size_placement_and_symmetry(processed_source):
    def square(img, box):
        y0, y1, x0, x1 = box
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        img[cy - 40 : cy + 40, cx - 40 : cx + 40] = 30

    f = drawing_proj_v7.drawing_features(_processed(square), "D3", config)
    y0, y1, x0, x1 = _canvas()[1]
    H, W = y1 - y0, x1 - x0
    assert f["centroid_x"] == pytest.approx(0.5, abs=0.01)
    assert f["centroid_y"] == pytest.approx(0.5, abs=0.01)
    assert f["bbox_w_frac"] == pytest.approx(80 / W)
    assert f["bbox_h_frac"] == pytest.approx(80 / H)
    assert f["bbox_area_frac"] == pytest.approx(6400 / (W * H))
    assert f["fill_ratio"] == pytest.approx(1.0)
    assert f["mirror_iou"] == pytest.approx(1.0)
    assert f["margin_left"] == pytest.approx(f["margin_right"], abs=0.01)
    assert f["ink_dark_mean"] == pytest.approx(225.0)
    assert f["n_components"] == 1
    assert f["dense_frac"] > 0.9


def test_blank_drawing_gives_nan(processed_source):
    f = drawing_proj_v7.drawing_features(
        _processed(lambda img, box: None), "D3", config
    )
    assert set(f) == set(drawing_proj_v7.FEATURES) and len(f) == 20
    assert all(math.isnan(v) for v in f.values())


def test_thicker_line_gives_larger_stroke_width(processed_source):
    def line(t):
        return lambda img, box: cv2.line(img, (60, 220), (240, 220), 0, t)

    thin = drawing_proj_v7.drawing_features(_processed(line(3)), "D3", config)
    thick = drawing_proj_v7.drawing_features(_processed(line(11)), "D3", config)
    assert thick["stroke_width"] > thin["stroke_width"] + 4


def test_jagged_outline_has_more_tremor_than_smooth():
    centre, radius = (148, 224), 70
    smooth = np.zeros((448, 297), dtype=bool)
    cv2.circle(smooth.view(np.uint8), centre, radius, 1, -1)
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    r = radius + np.where(np.arange(120) % 2 == 0, 8, -8)
    pts = np.stack([centre[0] + r * np.cos(angles), centre[1] + r * np.sin(angles)], 1)
    jagged = np.zeros((448, 297), dtype=np.uint8)
    cv2.fillPoly(jagged, [pts.astype(np.int32)], 1)
    assert ink_v7.contour_hull_ratio(smooth) == pytest.approx(1.0, abs=0.1)
    assert ink_v7.contour_hull_ratio(jagged.astype(bool)) > 1.5


def test_principal_angle_of_a_diagonal_line(processed_source):
    def diag(img, box):
        cv2.line(img, (60, 300), (240, 120), 0, 5)

    f = drawing_proj_v7.drawing_features(_processed(diag), "D3", config)
    assert f["principal_angle"] == pytest.approx(45.0, abs=2.0)


def test_default_source_is_raw_and_measures_the_whole_crop():
    assert config.drawing_v7.drawing_source == "raw"
    w, h = config.crop.expected_size_px["D3"]
    raw = np.full((h, w), 255, dtype=np.uint8)
    cy, cx = h // 2, w // 2
    raw[cy - 50 : cy + 50, cx - 50 : cx + 50] = 30
    raw[cy - 46 : cy + 46, cx - 46 : cx + 46] = 255  # outline, 4 px strokes
    f = drawing_proj_v7.drawing_features(raw, "D3", config)
    assert f["centroid_x"] == pytest.approx(0.5, abs=0.01)
    assert f["centroid_y"] == pytest.approx(0.5, abs=0.01)
    assert f["bbox_w_frac"] == pytest.approx(100 / w)
    assert f["bbox_h_frac"] == pytest.approx(100 / h)
    assert f["fill_ratio"] == pytest.approx(1 - 92**2 / 100**2)
    assert f["mirror_iou"] == pytest.approx(1.0)


def test_b1_reads_only_the_configured_source(tmp_path, monkeypatch):
    monkeypatch.setattr(config.paths, "data_root", tmp_path)
    raw = tmp_path / "raw-3Page" / "D1" / "x.png"
    proc = tmp_path / "processed" / "001" / "D1.png"
    assert drawing_proj_v7.check_path(raw, config) == raw.resolve()
    with pytest.raises(drawing_proj_v7.DrawingPathError):
        drawing_proj_v7.check_path(proc, config)
    monkeypatch.setattr(config.drawing_v7, "drawing_source", "processed")
    assert drawing_proj_v7.check_path(proc, config) == proc.resolve()
    with pytest.raises(drawing_proj_v7.DrawingPathError):
        drawing_proj_v7.check_path(raw, config)


def test_raw_drawing_source_keeps_small_dots(monkeypatch):
    """D2-like dots: 5 px wide in the raw crop survive the raw source; at the
    processed 0.44x scale they shrink below min_component_px."""
    w, h = config.crop.expected_size_px["D2"]
    raw = np.full((h, w), 255, dtype=np.uint8)
    for x in range(100, 600, 50):
        cv2.circle(raw, (x, 300), 2, 30, -1)
    processed = pipeline.preprocess_crop(raw, "drawing", config.preprocessing)
    monkeypatch.setattr(config.drawing_v7, "drawing_source", "raw")
    f_raw = drawing_proj_v7.drawing_features(raw, "D2", config)
    assert f_raw["n_components"] == 10
    assert drawing_proj_v7.path_column(config) == ("crop_manifest.csv", "path")
    monkeypatch.setattr(config.drawing_v7, "drawing_source", "processed")
    f_proc = drawing_proj_v7.drawing_features(processed, "D2", config)
    assert math.isnan(f_proc["n_components"]) or f_proc["n_components"] < 10


def test_ink_mask_clears_box_rules_and_small_specks():
    img = np.full((120, 300), 255, dtype=np.uint8)
    img[2:4, :] = 0  # box rule along the top edge
    img[50:53, 100:103] = 0  # 9 px speck < min_component_px
    img[40:80, 150:160] = 40  # a real stroke
    mask = ink_v7.ink_mask(img, config)
    assert not mask[:10].any() and not mask[50:53, 100:103].any()
    assert mask[40:80, 150:160].all()
    assert not ink_v7.ink_mask(np.full((50, 50), 255, np.uint8), config).any()


def test_clear_frame_removes_broken_border_but_keeps_strokes_at_the_edge():
    # Build note N10: a scanned border is broken, so its column is far less
    # than half ink and handcrafted's whole-column rule misses it.
    mask = np.zeros((400, 300), dtype=bool)
    mask[150:330, 1] = True  # broken left border piece (45% of the column)
    mask[0, 200:212] = True  # short top-border sliver, wholly in the band
    mask[300:400, 140:144] = True  # drawn stroke running off the bottom edge
    out = ink_v7.clear_frame(mask, band_px=8, run_px=20)
    assert not out[:, :8].any() and not out[0].any()
    assert out[300:400, 140:144].all()  # short runs across the edge stay
    assert ink_v7.clear_frame(mask, band_px=0, run_px=20).sum() == mask.sum()


def test_raw_drawing_bbox_ignores_a_broken_frame():
    img = np.full((1016, 675), 255, dtype=np.uint8)
    img[650:1010, 0:2] = 60  # left frame piece, 35% of the column
    img[1012:1016, 300:675] = 60  # bottom frame piece, 56% of the row
    cv2.circle(img, (250, 400), 60, 30, 3)  # the drawing
    f = drawing_proj_v7.drawing_features(img, "D3", config)
    assert f["bbox_area_frac"] == pytest.approx((123 * 123) / (1016 * 675), rel=0.05)
    assert f["centroid_x"] == pytest.approx(250.5 / 675, abs=0.01)
    assert f["margin_left"] == pytest.approx(189 / 675, abs=0.005)


# ---------------------------------------------------------------- B3


def _blob_line(angle_deg, shape=WORD_SHAPE):
    img = np.full(shape, 255, dtype=np.uint8)
    xs = np.arange(80, shape[1] - 120, 55)
    mid = xs.mean()
    for x in xs:
        base = shape[0] / 2 + 30 - math.tan(math.radians(angle_deg)) * (x - mid)
        cv2.rectangle(img, (int(x), int(base) - 35), (int(x) + 14, int(base)), 40, -1)
    return img


@pytest.mark.parametrize("angle", [5.0, -5.0, 0.0])
def test_baseline_slope_follows_a_rotated_line(angle):
    f = writing_graph_v7.writing_features(_blob_line(angle), config)
    assert f["baseline_slope_deg"] == pytest.approx(angle, abs=0.5)
    assert f["baseline_resid"] < 0.02


def test_ink_mask_clears_a_partial_guide_rule_away_from_the_edge_rule():
    img = _blob_line(0.0)
    img[0:2, : WORD_SHAPE[1] // 3] = 90  # partial top rule (a third of the row)
    f = writing_graph_v7.writing_features(img, config)
    assert f["baseline_slope_deg"] == pytest.approx(0.0, abs=0.5)


def _two_lines(second_from: int):
    """Blob text on two lines; line 2 starts at column second_from."""
    img = np.full(CURSIVE_SHAPE, 255, dtype=np.uint8)
    for x in range(40, CURSIVE_SHAPE[1] - 60, 50):
        cv2.rectangle(img, (x, 30), (x + 25, 70), 40, -1)
    for x in range(second_from, CURSIVE_SHAPE[1] - 60, 50):
        cv2.rectangle(img, (x, 110), (x + 25, 150), 40, -1)
    return img


def test_text_lines_splits_a_wrapped_sentence():
    _, mask = writing_graph_v7.prepared(_two_lines(40), config)
    lines = writing_graph_v7.text_lines(mask, config)
    assert len(lines) == 2
    assert np.nonzero(lines[0])[0].max() < np.nonzero(lines[1])[0].min()
    _, one = writing_graph_v7.prepared(_blob_line(0.0), config)
    assert len(writing_graph_v7.text_lines(one, config)) == 1


@pytest.mark.parametrize("second_from", [40, 900, CURSIVE_SHAPE[1] - 170])
def test_wrapped_text_gives_a_flat_baseline(second_from):
    # Two full lines, a half line and a single wrapped word at the right
    # end: each line is level, so the baseline is flat (build note N10).
    f = writing_graph_v7.writing_features(_two_lines(second_from), config)
    assert f["baseline_slope_deg"] == pytest.approx(0.0, abs=0.5)
    assert f["baseline_resid"] < 0.02
    assert f["gap_med"] == pytest.approx(24 / CURSIVE_SHAPE[1], abs=1e-6)


def test_slant_of_sheared_strokes():
    def strokes(shear_deg):
        mask = np.zeros(WORD_SHAPE, dtype=bool)
        for x0 in range(60, 1200, 60):
            for r in range(40, 140):
                h = WORD_SHAPE[0] - 1 - r
                x = int(round(x0 + h * math.tan(math.radians(shear_deg))))
                mask[r, x : x + 4] = True
        return mask

    assert writing_graph_v7.slant(strokes(15.0), config) == pytest.approx(15.0)
    assert writing_graph_v7.slant(strokes(-10.0), config) == pytest.approx(-10.0)
    assert writing_graph_v7.slant(strokes(0.0), config) == 0.0


def test_gap_median_counts_only_inner_runs_of_min_width():
    mask = np.zeros((20, 100), dtype=bool)
    for x0, x1 in ((10, 20), (30, 40), (41, 50), (60, 70)):
        mask[5:15, x0:x1] = True
    # inner empty runs: 10 (20-29), 1 (40, ignored), 10 (50-59)
    assert writing_graph_v7.gap_median(mask, 2) == 10.0
    assert math.isnan(writing_graph_v7.gap_median(np.zeros((5, 5), bool), 2))


def test_writing_features_size_margin_and_blank():
    img = np.full(WORD_SHAPE, 255, dtype=np.uint8)
    for x in range(100, 1000, 100):
        cv2.rectangle(img, (x, 60), (x + 20, 99), 40, -1)
    f = writing_graph_v7.writing_features(img, config)
    assert f["size_med"] == pytest.approx(40 / WORD_SHAPE[0], abs=1e-6)
    assert f["size_iqr"] == pytest.approx(0.0)
    assert f["left_margin"] == pytest.approx(100 / WORD_SHAPE[1])
    assert f["gap_med"] == pytest.approx(79 / WORD_SHAPE[1])
    assert f["slant_deg"] == 0.0
    blank = writing_graph_v7.writing_features(
        np.full(WORD_SHAPE, 255, np.uint8), config
    )
    assert all(math.isnan(v) for v in blank.values())


def test_cell_groups_come_from_all_cells():
    groups = writing_graph_v7.cell_groups()
    assert set(groups) == {"word_LH", "word_RH", "word_UC", "cursive"}
    assert groups["word_RH"] == tuple(f"W{k}_RH" for k in range(1, 6))
    assert groups["cursive"] == crop_manifest.CURSIVE_CELLS
    assert len(writing_graph_v7.columns()) == 36


def test_b3_refuses_processed_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config.paths, "data_root", tmp_path)
    good = tmp_path / "raw-4Page" / "CS1" / "x.png"
    bad = tmp_path / "processed" / "001" / "CS1.png"
    assert writing_graph_v7.check_raw_path(good, config) == good.resolve()
    with pytest.raises(writing_graph_v7.WritingPathError):
        writing_graph_v7.check_raw_path(bad, config)


# ---------------------------------------------------------------- B2


def _crop_table(values: dict) -> pd.DataFrame:
    """One participant; values maps cell -> ink_ratio (other features 0)."""
    feats = handcrafted.features_for_family("word")
    rows = []
    for cell, v in values.items():
        row = {"participant_id": "001", "cell": cell, "task_family": "word"}
        row.update({f: 0.0 for f in feats})
        row["ink_ratio"] = v
        row["imputed"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def test_contrast_differences_and_slopes():
    values = {}
    for k in range(1, 6):
        values[f"W{k}_LH"] = 1.0 * k
        values[f"W{k}_RH"] = 3.0 * k
        values[f"W{k}_UC"] = 3.0 * k + 2.0
        values[f"CS{k}"] = 10.0 - 0.5 * k
    table = contrast_v7.build_table(_crop_table(values), ALL_CELLS).set_index(
        "participant_id"
    )
    row = table.loc["001"]
    assert row["rh_minus_lh__ink_ratio"] == pytest.approx(
        np.mean([2 * k for k in range(1, 6)])
    )
    assert row["uc_minus_rh__ink_ratio"] == pytest.approx(2.0)
    assert row["cs_slope__ink_ratio"] == pytest.approx(-0.5)
    assert row["word_rh_slope__ink_ratio"] == pytest.approx(3.0)
    assert "imputed" not in "".join(table.columns)
    n_feats = len(handcrafted.features_for_family("word"))
    assert table.shape[1] == 4 * n_feats


def test_contrast_missing_cells_give_nan_not_errors():
    values = {"W1_RH": 1.0, "W1_LH": 0.0, "W2_RH": 5.0, "CS3": 1.0}
    row = contrast_v7.build_table(_crop_table(values), ALL_CELLS).iloc[0]
    assert math.isnan(row["rh_minus_lh__ink_ratio"])  # one pair only
    assert math.isnan(row["uc_minus_rh__ink_ratio"])
    assert math.isnan(row["cs_slope__ink_ratio"])  # one point only
    assert row["word_rh_slope__ink_ratio"] == pytest.approx(4.0)


# ---------------------------------------------------------------- config, fit_lr


def test_fused_weight_comes_from_config_and_is_half():
    assert config.drawing_v7.fused_weight == 0.5
    assert tuple(config.drawing_v7.fused_inputs[0]) == config.drawing_v7.headline


def test_v7_settings_leave_the_run_fingerprint_unchanged(monkeypatch):
    from src.pipeline_runner import config_fingerprint

    before = config_fingerprint()
    monkeypatch.setattr(config.drawing_v7, "fused_weight", 0.3)
    assert config_fingerprint() == before


@pytest.mark.parametrize(
    "key, value",
    [
        ("headline", ("lr_v7", "nope")),
        ("block_tests", (("rf_v7", "contrast"),)),
        ("fused_weight", 1.5),
        ("n_bootstrap", 7),
        ("drawing_source", "scan"),
        ("frame_band_px", -1),
        ("line_valley_frac", 1.5),
        ("baseline_outlier_frac", 0.0),
        ("feature_sets", (("a", ("contrast",)), ("a", ("contrast",)))),
    ],
)
def test_check_config_rejects_bad_settings(monkeypatch, key, value):
    monkeypatch.setattr(config.drawing_v7, key, value)
    with pytest.raises(ValueError):
        v7.check_config(config)


def test_v7_rows_are_the_16_in_order():
    rows = v7.v7_rows(config)
    assert len(rows) == 16 and rows[0] == ("lr_v7", "drawing_proj")
    assert rows[-1] == ("fused_v7", "v7_all_cnnhmm")


def test_fit_lr_without_new_arguments_is_unchanged():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + rng.normal(size=60) > 0).astype(int)
    a = run_baselines.fit_lr(X, y, config, seed=3)
    b = run_baselines.fit_lr(X, y, config, seed=3, cv_labels=y)
    assert [s for s, _ in a.steps] == ["scaler", "lr"]
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    X[::7, 1] = np.nan
    c = run_baselines.fit_lr(X, y, config, seed=3, impute="median")
    assert c.steps[0][0] == "imputer"
    assert np.isfinite(c.predict_proba(X)).all()


# ---------------------------------------------------------------- end to end


def _write_hybrid_reference(root):
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    rows = base[(base["model"] == "lr_handcrafted") & (base["feature_set"] == "all")]
    path = root / "results" / "hybrid" / "primary" / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.assign(model="cnn_hmm_fused", feature_set="fused").to_csv(path, index=False)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Raw synthetic crops -> manifest -> preprocessing -> handcrafted ->
    v1 stand-ins -> every v7 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v7") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
            raw=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        crop_manifest.build_manifest().to_csv(
            root / "metadata" / "crop_manifest.csv", index=False
        )
        pipeline.run()
        handcrafted.run()
        run_baselines.run("primary")
        _write_hybrid_reference(root)
        v7.step_snapshot(config)
        v7.step_features(config)
        summary = v7.preflight(config)
        v7.step_debug(config, n=2)
        v7.step_fit(config)
        v7.step_evaluate(config)
        v7.step_permutation(config)
        v7.step_report(config)
        diff = v7.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def test_features_have_the_planned_shapes(run_root):
    root, summary, _, _ = run_root
    feats = root / "results" / "features"
    b1 = _read(feats / "drawing_proj_v7.csv")
    b3 = _read(feats / "writing_graph_v7.csv")
    b2 = _read(feats / "contrast_v7.csv")
    assert b1.shape == (N_PARTICIPANTS, 81) and b3.shape == (N_PARTICIPANTS, 37)
    assert b2.shape[0] == N_PARTICIPANTS
    assert summary["feature_set_dims"]["drawing_proj"] == 80
    assert summary["feature_set_dims"]["writing_graph"] == 36
    assert "raw-4Page" in summary["example_paths"]["writing_graph"]
    assert "raw-3Page" in summary["example_paths"]["drawing_proj"]
    assert (feats / "v7_nan_log.csv").is_file()


def test_predictions_cover_16_rows_and_no_participant_crosses_folds(run_root):
    root, _, _, _ = run_root
    preds = _read(root / "results" / "drawing_v7" / "primary" / "predictions.csv")
    rows = set(map(tuple, preds[["model", "feature_set"]].drop_duplicates().to_numpy()))
    assert rows == set(v7.v7_rows(config))
    assert not preds["in_middle_band"].any()
    ctx = v5.context(config)
    assert set(preds["participant_id"]) == set(ctx.primary)
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    assert (
        preds["fold"].to_numpy() == fold_of.loc[preds["participant_id"]].to_numpy()
    ).all()
    for fold in range(config.cv.n_splits):
        train, test = v7.fold_sets(fold, ctx)
        assert_no_leakage(train, test)
        assert not set(train) & set(test)


def test_fused_v7_is_the_fixed_equal_weight_mean(run_root):
    root, _, _, _ = run_root
    preds = _read(root / "results" / "drawing_v7" / "primary" / "predictions.csv")
    fused = preds[preds["model"] == "fused_v7"].set_index("participant_id")
    lr = preds[(preds["model"] == "lr_v7") & (preds["feature_set"] == "v7_all")]
    ref = _read(root / "results" / "hybrid" / "primary" / "predictions.csv")
    ref = ref[~ref["in_middle_band"].astype(str).str.lower().eq("true")]
    want = (
        0.5 * lr.set_index("participant_id")["prob_sad"]
        + 0.5 * ref.set_index("participant_id")["prob_sad"]
    )
    assert np.allclose(fused["prob_sad"], want.loc[fused.index])


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = root / "results" / "drawing_v7" / "primary"
    for name in (
        "run_config.json",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "coefficients.csv",
        "group_means.csv",
        "permutation.csv",
        "debug_traits.png",
    ):
        assert (out / name).is_file(), name
    for row in v7.tested_rows(config):
        null = np.load(out / "permutation" / f"{v7.row_name(*row)}.npy")
        assert null.shape == (N_DRAWS, 2)
    final = root / "results" / "final"
    for name in ("EXPLORATORY_v7.txt", "fig_v7_rows.png", "fig_v7_traits.png"):
        assert (final / name).is_file()
    assert not diff["changed"] and not diff["missing"]
    assert not diff["new_outside_allowed"] and diff["new_allowed"]


def test_metrics_permutation_and_report_content(run_root):
    root, _, _, _ = run_root
    out = root / "results" / "drawing_v7" / "primary"
    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 16
    perm = pd.read_csv(out / "permutation.csv")
    assert list(perm["role"]) == ["headline"] + ["descriptive"] * 3
    assert perm.loc[0, "q_bh_macro_f1"] != perm.loc[0, "q_bh_macro_f1"]  # NaN
    assert perm["q_bh_macro_f1"].iloc[1:].notna().all()
    assert ((perm["p_macro_f1"] > 0) & (perm["p_macro_f1"] <= 1)).all()
    coefs = pd.read_csv(out / "coefficients.csv")
    assert set(coefs["feature_set"]) == {"drawing_proj", "writing_graph"}
    assert coefs.groupby("feature_set").size().max() <= 10
    means = pd.read_csv(out / "group_means.csv")
    assert set(means["block"]) == {"drawing_proj", "writing_graph"}
    assert len(means) == 80 + 36
    text = (root / "results" / "final" / "EXPLORATORY_v7.txt").read_text()
    assert "Pre-declared headline: lr_v7/v7_all" in text
    assert "EXPLORATORY, POST HOC (Deviation 9)" in text
    assert "majority" in text


def test_reruns_refuse_changed_settings_and_feature_recompute(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="frozen"):
        v7.step_features(config, force=True)
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.drawing_v7, "rf_trees", 21)
        with pytest.raises(RuntimeError, match="different settings"):
            v7.step_fit(config)
    with pytest.raises(RuntimeError, match="never overwritten"):
        v7.step_snapshot(config)


def _probs(model, X, ctx, fold):
    train, test = v7.fold_sets(fold, ctx)
    y = ctx.is_sad(train, config).astype(int)
    if model == "lr_v7":
        return v7.prob_sad(v7.lr_fit(X, train, y, fold, config), X.loc[test])
    if model == "ridge_v7":
        return v7.ridge_prob(X, train, test, ctx, fold, config)[0]
    return v7.prob_sad(v7.rf_fit(X, train, y, config), X.loc[test])


@pytest.mark.parametrize("model", ["lr_v7", "ridge_v7", "rf_v7"])
def test_fit_uses_no_outer_test_labels(run_root, model):
    ctx = v5.context(config)
    X = v7.feature_table("theory", ctx, config)
    fold = 0
    before = _probs(model, X, ctx, fold)
    _, test = v7.fold_sets(fold, ctx)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[test, col] = labels.loc[test, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    labels.loc[test, "total_score"] = -labels.loc[test, "total_score"]
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    after = _probs(model, X, flipped, fold)
    assert np.array_equal(before, after)
