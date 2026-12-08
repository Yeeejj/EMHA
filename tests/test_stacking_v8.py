"""Tests for v8 (block stacking + middle-band training data, exploratory,
Deviation 10). Synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v7 as v7
from src.analysis import run_v8 as v8
from src.features import drawing_proj_v7, writing_graph_v7
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 60
N_DRAWS = 3
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("baselines", "pca_components"): 4,
    ("stacking_v8", "inner_folds"): 2,
    ("stacking_v8", "n_permutations"): N_DRAWS,
    ("stacking_v8", "permutation_chunk"): 2,
    ("stacking_v8", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
N_CONTRAST = 12


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- config


def test_v8_settings_leave_the_run_fingerprint_unchanged(monkeypatch):
    from src.pipeline_runner import config_fingerprint

    before = config_fingerprint()
    monkeypatch.setattr(config.stacking_v8, "meta_C", 0.5)
    assert config_fingerprint() == before


def test_rows_and_headline_follow_the_plan():
    rows = [(m, label) for m, label, _, _ in v8.v8_rows(config)]
    assert rows == [
        ("stack_v8", "all7+mb"),
        ("stack_v8", "all7"),
        ("lr_v8", "emb_concat+mb"),
        ("stack_v8", "emb3+mb"),
    ]
    assert tuple(config.stacking_v8.headline) == rows[0]
    assert len(dict(config.stacking_v8.feature_sets)["all7"]) == 7
    assert config.stacking_v8.meta_C == 1.0 and config.stacking_v8.inner_folds == 5
    v8.check_config(config)


@pytest.mark.parametrize(
    "key, value",
    [
        ("headline", ("stack_v8", "nope")),
        ("meta_C", 0.0),
        ("meta_l1_ratio", 0.5),
        ("n_bootstrap", 7),
        ("inner_folds", 3),
        ("pca_min_dims", 100),
        ("blocks", ("emb_drawing", "mystery")),
        ("rows", (("stack_v8", "all7", True), ("stack_v8", "all7", True))),
        ("rows", (("rf_v8", "all7", True),)),
        ("paired_references", (("lr_unknown", "x"),)),
    ],
)
def test_check_config_rejects_bad_settings(monkeypatch, key, value):
    monkeypatch.setattr(config.stacking_v8, key, value)
    with pytest.raises(ValueError):
        v8.check_config(config)


# ---------------------------------------------------------------- stacking on toy data


def _toy(n=160, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"{i:03d}" for i in range(n)]
    y = np.tile([0, 1], n // 2)
    tables = {
        "label": pd.DataFrame(
            {"x": y + 0.3 * rng.normal(size=n), "x2": y + 0.3 * rng.normal(size=n)},
            index=ids,
        ),
        "noise": pd.DataFrame(rng.normal(size=(n, 5)), index=ids),
    }
    return ids, y, tables


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_meta_gives_noise_near_zero_and_label_the_largest_weight(seed):
    """Real-sized fold (256 training respondents): the label block gets the
    largest weight; the noise block's weight x OOF-logit SD stays near 0."""
    ids, y, tables = _toy(n=320, seed=seed)
    train, test = ids[:256], ids[256:]
    prob, meta = v8.stack_fold(
        tables, ("label", "noise"), train, test, y[:256], y[:256], 0, config
    )
    w_label, w_noise = meta.coef_[0]
    c_label, c_noise = meta.coef_[0] * meta.oof_sd_
    assert w_label > 0 and w_label == max(meta.coef_[0])
    assert abs(c_noise) < 0.15 * c_label
    assert ((prob >= 0.5).astype(int) == y[256:]).mean() > 0.9


def test_meta_inputs_are_inner_out_of_fold():
    """A respondent's own (possibly wrong) label never reaches its OOF logit."""
    ids, y, tables = _toy()
    strata = y.copy()
    before = v8.oof_logits(tables, ("label", "noise"), ids, y, strata, 0, config)
    for i in (0, 7, 100):
        changed = y.copy()
        changed[i] = 1 - changed[i]
        after = v8.oof_logits(
            tables, ("label", "noise"), ids, changed, strata, 0, config
        )
        assert np.array_equal(before[i], after[i])


def test_stack_refuses_overlapping_train_and_test():
    ids, y, tables = _toy()
    with pytest.raises(Exception, match="both id list"):
        v8.stack_fold(tables, ("label", "noise"), ids, ids[:5], y, y, 0, config)


def test_shuffled_labels_are_a_seeded_permutation_of_training_labels():
    y = np.array([0] * 30 + [1] * 20)
    a = v8.shuffled_labels(y, 3, 1, config)
    b = v8.shuffled_labels(y, 3, 1, config)
    c = v8.shuffled_labels(y, 4, 1, config)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(np.sort(a), np.sort(y))


# ---------------------------------------------------------------- end to end


def _write_reference(root, source, model, fs):
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    rows = base[(base["model"] == "lr_handcrafted") & (base["feature_set"] == "all")]
    path = root / "results" / source / "primary" / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.assign(model=model, feature_set=fs).to_csv(path, index=False)


def _write_v7_caches(root, ids):
    """Label-free stand-ins for the three v7 caches (the shapes v7 writes),
    with some NaN, for every respondent (middle band included)."""
    rng = np.random.default_rng(7)
    feats = root / "results" / "features"
    shapes = {
        "drawing_proj_v7.csv": 4 * len(drawing_proj_v7.FEATURES),
        "writing_graph_v7.csv": len(writing_graph_v7.columns()),
        "contrast_v7.csv": N_CONTRAST,
    }
    for name, k in shapes.items():
        data = rng.normal(size=(len(ids), k))
        data[rng.random(data.shape) < 0.05] = np.nan
        table = pd.DataFrame(data, columns=[f"f{j}" for j in range(k)])
        table.insert(0, "participant_id", ids)
        table.to_csv(feats / name, index=False)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic features -> v1 baselines -> v1/v7 stand-ins -> every v8 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v8") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        run_baselines.run("primary")
        _write_reference(root, "hybrid", "cnn_hmm_fused", "fused")
        _write_reference(root, "drawing_v7", "lr_v7", "v7_all")
        ctx = v5.context(config)
        _write_v7_caches(root, v8.all_ids(ctx))
        v8.step_snapshot(config)
        summary = v8.preflight(config)
        v8.step_fit(config)
        v8.step_evaluate(config)
        v8.step_permutation(config)
        v8.step_report(config)
        diff = v8.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "stacking_v8" / "primary"


def test_preflight_counts_and_middle_band(run_root):
    _, summary, _, _ = run_root
    ctx = v5.context(config)
    assert len(ctx.middle()) > 0
    assert summary["n_primary"] == len(ctx.primary)
    assert summary["n_middle_band_training_only"] == len(ctx.middle())
    assert summary["test_sets_equal_v7"] and not summary["middle_band_in_any_test_set"]
    assert summary["block_dims"]["drawing_proj"] == 80
    assert summary["block_dims"]["writing_graph"] == 36
    for fold in summary["folds"]:
        assert fold["n_train_with_middle"] > fold["n_train_primary"]


def test_no_middle_band_in_any_test_set_and_tests_equal_v7(run_root):
    ctx = v5.context(config)
    middle = ctx.middle()
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    tests = []
    for fold in range(config.cv.n_splits):
        with_mb = v8.fold_set(fold, ctx, True)
        without = v8.fold_set(fold, ctx, False)
        assert with_mb.test == without.test == v7.fold_sets(fold, ctx)[1]
        assert not set(with_mb.test) & middle
        mb_train = set(with_mb.train) & middle
        assert mb_train and not set(without.train) & middle
        assert all(fold_of[p] != fold for p in mb_train)
        assert set(with_mb.train) - mb_train == set(without.train)
        tests += with_mb.test
    assert sorted(tests) == sorted(ctx.primary)


def test_predictions_cover_four_rows_on_the_primary_set(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    rows = set(map(tuple, preds[["model", "feature_set"]].drop_duplicates().to_numpy()))
    assert rows == {(m, label) for m, label, _, _ in v8.v8_rows(config)}
    assert not preds["in_middle_band"].any()
    ctx = v5.context(config)
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    for _, part in preds.groupby(["model", "feature_set"]):
        assert sorted(part["participant_id"]) == sorted(ctx.primary)
        assert (
            part["fold"].to_numpy() == fold_of.loc[part["participant_id"]].to_numpy()
        ).all()


def test_lr_v8_without_middle_band_reproduces_v1_lr_embeddings(run_root):
    root, _, _, _ = run_root
    ctx = v5.context(config)
    tables = v8.load_tables(v8.all_ids(ctx), config)
    v1 = _read(root / "results" / "baselines" / "primary" / "predictions.csv")
    v1 = v1[(v1["model"] == "lr_embeddings") & (v1["feature_set"] == "concat")]
    v1 = v1.set_index("participant_id")["prob_sad"]
    for fold in range(config.cv.n_splits):
        fset = v8.fold_set(fold, ctx, False)
        y = ctx.is_sad(fset.train, config).astype(int)
        prob, _ = v8.row_probs("lr_v8", "emb_concat", fset, tables, y, y, config)
        assert np.allclose(prob, v1.loc[fset.test].to_numpy())


def _flipped(ctx, ids):
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[ids, col] = labels.loc[ids, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    return v5.Context(labels, ctx.primary, ctx.full, ctx.folds)


@pytest.mark.parametrize(
    "model, fs, mb", [("stack_v8", "all7", True), ("lr_v8", "emb_concat", True)]
)
def test_fit_uses_no_outer_test_labels(run_root, model, fs, mb):
    ctx = v5.context(config)
    tables = v8.load_tables(v8.all_ids(ctx), config)
    fold = 0
    fset = v8.fold_set(fold, ctx, mb)
    band_test = v8.fold_ids(ctx.folds, fold, sorted(ctx.middle()))[1]
    flipped = _flipped(ctx, fset.test + band_test)
    probs = []
    for c in (ctx, flipped):
        f = v8.fold_set(fold, c, mb)
        y = c.is_sad(f.train, config).astype(int)
        probs.append(v8.row_probs(model, fs, f, tables, y, y, config)[0])
    assert np.array_equal(probs[0], probs[1])


def test_permutation_shuffles_only_training_labels(run_root):
    ctx = v5.context(config)
    tables = v8.load_tables(v8.all_ids(ctx), config)
    plan = v8._plan(ctx, config)
    for fset, y_train, y_test in plan:
        assert fset.n_middle_train > 0
        assert np.array_equal(y_test, ctx.is_sad(fset.test, config).astype(int))
        assert np.array_equal(y_train, ctx.is_sad(fset.train, config).astype(int))
    a = v8.null_probs(1, tables, plan, config)
    for k, (fset, _, _) in enumerate(plan):
        # flip fold k's outer-test labels only (they train the other folds)
        band_test = v8.fold_ids(ctx.folds, k, sorted(ctx.middle()))[1]
        flipped = v8._plan(_flipped(ctx, fset.test + band_test), config)
        b = v8.null_probs(1, tables, flipped, config)
        assert np.array_equal(a[k], b[k])
        assert not np.array_equal(flipped[k][2], plan[k][2])


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "predictions.csv",
        "meta_weights.csv",
        "fit_log.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    null = np.load(
        out / "permutation" / f"{v8.row_name(*config.stacking_v8.headline)}.npy"
    )
    assert null.shape == (N_DRAWS, 2)
    final = root / "results" / "final"
    for name in ("EXPLORATORY_v8.txt", "fig_v8_rows.png"):
        assert (final / name).is_file()
    assert not diff["changed"] and not diff["missing"]
    assert not diff["new_outside_allowed"] and diff["new_allowed"]


def test_metrics_weights_paired_and_report_content(run_root):
    root, _, _, _ = run_root
    out = _out(root)
    assert len(pd.read_csv(out / "metrics.csv")) == 4
    paired = pd.read_csv(out / "paired.csv")
    assert list(paired["reference"]) == [
        "lr_embeddings/concat",
        "lr_v7/v7_all",
        "cnn_hmm_fused/fused",
    ]
    assert paired["delta_macro_f1"].notna().all()
    perm = pd.read_csv(out / "permutation.csv")
    assert list(perm["role"]) == ["headline"] and 0 < perm.loc[0, "p_macro_f1"] <= 1
    weights = pd.read_csv(out / "meta_weights.csv")
    head = weights[weights["feature_set"] == "all7+mb"]
    assert len(head) == 7 * config.cv.n_splits
    assert set(weights["model"]) == {"stack_v8"}
    assert set(weights["feature_set"]) == {"all7+mb", "all7", "emb3+mb"}
    text = (root / "results" / "final" / "EXPLORATORY_v8.txt").read_text()
    assert "Pre-declared headline: stack_v8/all7+mb" in text
    assert "EXPLORATORY, POST HOC (Deviation 10)" in text
    assert "majority" in text and "Meta-model weights" in text
    assert "positive in" in text and "weight x SD" in text
    assert {"oof_logit_sd", "contribution"} <= set(weights.columns)


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.stacking_v8, "meta_C", 2.0)
        with pytest.raises(RuntimeError, match="different settings"):
            v8.step_fit(config)
    with pytest.raises(RuntimeError, match="never overwritten"):
        v8.step_snapshot(config)
