"""Tests for v10 (confident predictions only, exploratory, Deviation 12).
Synthetic data only."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)

from src.analysis import run_v10 as v10
from src.analysis import selective_v10 as sel
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 100
N_DRAWS = 4
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("confident_v10", "n_permutations"): N_DRAWS,
    ("confident_v10", "perm_chunk"): 3,
    ("confident_v10", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
THR = 0.5


def _fast(mp, extra=None):
    for (section, key), value in {**FAST, **(extra or {})}.items():
        mp.setattr(getattr(config, section), key, value)


def _point(mp, root):
    mp.setattr(config.paths, "data_root", root)
    mp.setattr(config.paths, "output_root", root)
    mp.setattr(config.labeling, "output_csv", None)


# ---------------------------------------------------------------- units


def test_cutoff_and_answered_basics():
    conf = np.random.default_rng(0).uniform(0, 0.5, size=4000)
    assert sel.cutoff(conf, 1.0) == 0.0
    assert sel.answered(conf, sel.cutoff(conf, 1.0)).all()
    test = np.random.default_rng(1).uniform(0, 0.5, size=4000)
    for c in (0.5, 0.3, 0.2, 0.1):
        realized = sel.answered(test, sel.cutoff(conf, c)).mean()
        assert abs(realized - c) <= 0.05
    for bad in (0.0, -0.1, 1.2):
        with pytest.raises(ValueError, match="coverage"):
            sel.cutoff(conf, bad)
    assert sel.confidence([0.5, 0.9, 0.1]).tolist() == pytest.approx([0, 0.4, 0.4])


def test_empty_answered_set_gives_nans_not_errors():
    m = sel.answered_metrics([1, 0, 1], [0.9, 0.2, 0.6], [False] * 3, THR)
    assert m["n_answered"] == 0 and m["coverage"] == 0.0
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "majority_rate"):
        assert np.isnan(m[key])


def test_answered_metrics_hand_made_example():
    # answered: SAD/SAD (hit), SAD/HAPPY (miss), HAPPY x3 all hit; last abstains
    y = [1, 1, 0, 0, 0, 1]
    p = [0.9, 0.2, 0.1, 0.3, 0.05, 0.99]
    mask = [True, True, True, True, True, False]
    m = sel.answered_metrics(y, p, mask, THR)
    assert (m["n_answered"], m["n_sad"], m["n_happy"]) == (5, 2, 3)
    assert m["coverage"] == pytest.approx(5 / 6)
    assert m["majority_rate"] == pytest.approx(3 / 5)
    assert m["accuracy"] == pytest.approx(4 / 5)
    assert m["recall_sad"] == pytest.approx(1 / 2)
    assert m["recall_happy"] == pytest.approx(1.0)
    assert m["balanced_accuracy"] == pytest.approx(0.75)


@pytest.mark.parametrize("seed", range(6))
def test_answered_metrics_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=60).astype(bool)
    p = np.clip(rng.normal(0.5, 0.2, size=60) + 0.15 * y, 0, 1)
    mask = rng.random(60) < 0.5
    m = sel.answered_metrics(y, p, mask, THR)
    yt, yp = y[mask], p[mask] >= THR
    assert m["accuracy"] == pytest.approx(accuracy_score(yt, yp))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(yt, yp))
    assert m["macro_f1"] == pytest.approx(
        f1_score(yt, yp, labels=[False, True], average="macro", zero_division=0)
    )
    assert m["recall_sad"] == pytest.approx(recall_score(yt, yp))


def test_bootstrap_resample_equals_metrics_on_drawn_rows():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=40).astype(bool)
    p = rng.random(40)
    mask = rng.random(40) < 0.4
    w = sel.resample_weights(40, 5, seed=42)
    idx = np.random.default_rng(42).integers(0, 40, size=(5, 40))
    boot = sel.resampled_metrics(y, p, mask, THR, w)
    for r in range(5):
        want = sel.answered_metrics(y[idx[r]], p[idx[r]], mask[idx[r]], THR)
        for key in sel.METRICS:
            assert boot[key][r] == pytest.approx(want[key], nan_ok=True)


def test_pooled_mask_counts_and_breaks_ties_by_row_order():
    p = np.array([0.9, 0.1, 0.5, 0.9, 0.1, 0.55])
    assert sel.pooled_mask(p, 1.0).all()
    m = sel.pooled_mask(p, 0.5)
    assert m.sum() == 3 and m.tolist() == [True, True, False, True, False, False]
    assert sel.pooled_mask(p, 1 / 6).tolist() == [True] + [False] * 5


def test_p_value_formula_counts_empty_draws_against_the_result():
    assert v10.p_value([0.4, 0.5, 0.7], 0.6) == pytest.approx(2 / 4)
    assert v10.p_value([0.4, np.nan, 0.5], 0.6) == pytest.approx(2 / 4)
    assert v10.p_value(np.zeros(999), 0.9) == pytest.approx(1 / 1000)


# ---------------------------------------------------------------- run fixture


def _stand_in(root, source, model, fs, drop=0):
    """A v1-v9 predictions file built from saved v1 rows (another model's
    name), optionally missing `drop` respondents."""
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    rows = base[(base["model"] == "lr_handcrafted") & (base["feature_set"] == "all")]
    if drop:
        keep = rows[~rows["in_middle_band"]].iloc[drop:]
        rows = pd.concat([keep, rows[rows["in_middle_band"]]])
    path = root / "results" / source / "primary" / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.assign(model=model, feature_set=fs).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic root with signal -> v1 baselines + v1/v7/v9 stand-ins ->
    every v10 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v10") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
        )
        _point(mp, root)
        run_baselines.run("primary", predict_middle=True)
        _stand_in(root, "hybrid", "cnn_hmm_fused", "fused")
        _stand_in(root, "drawing_v7", "lr_v7", "v7_all", drop=3)
        _stand_in(root, "hmm_v9", "cnn_hmm_v9", "combined")
        v10.step_snapshot(config)
        summary = v10.preflight(config)
        for step in ("fit", "evaluate", "permutation", "report"):
            v10.run_step(step, config)
        diff = v10.step_compare(config)
        yield root, summary, diff, mp


def _out(root):
    return root / "results" / "confident_v10" / "primary"


def test_preflight_reproduces_v1_and_lists_pooled_files(run_root):
    root, summary, _, _ = run_root
    assert max(summary["reproduction_max_abs_diff"].values()) <= 1e-9
    assert summary["pooled_rows"]["stack_v8/all7+mb"] == v10.NOT_RUN
    assert summary["pooled_rows"]["cnn_hmm_fused/fused"] == "found"
    repro = pd.read_csv(_out(root) / "reproduction.csv")
    assert len(repro) == config.cv.n_splits and (repro["max_abs_diff"] <= 1e-9).all()


def test_reproduction_stops_when_the_saved_v1_rows_differ(run_root):
    ctx = v5.context(config)
    saved = v10.v1_rows(ctx, config).copy()
    _, test = v10.fold_sets(0, ctx)
    p = saved.loc[test, "prob_sad"].to_numpy()
    assert v10.reproduction(0, test, p, saved, config) == 0.0
    assert v10.reproduction(0, test, p + 1e-6, saved, config) == pytest.approx(1e-6)
    with pytest.raises(RuntimeError, match="max abs diff"):
        v10.reproduction(0, test, p + 1e-4, saved, config)
    i = int(np.argmin(np.abs(p - 0.5)))
    nudged = p.copy()
    nudged[i] = 0.5 - 1e-7 if p[i] >= 0.5 else 0.5
    saved.loc[test[i], "prob_sad"] = 0.5 if p[i] >= 0.5 else 0.5 - 1e-7
    with pytest.raises(RuntimeError, match="HAPPY/SAD calls differ"):
        v10.reproduction(0, test, nudged, saved, config)


def test_predictions_and_fold_files(run_root):
    root, _, _, _ = run_root
    ctx = v5.context(config)
    preds = pd.read_csv(_out(root) / "predictions.csv", dtype={"participant_id": str})
    assert sorted(preds["participant_id"]) == sorted(ctx.primary)
    assert not preds["in_middle_band"].any()
    for c in config.confident_v10.coverages:
        assert v10.answered_column(c) in preds.columns
    assert preds[v10.answered_column(1.0)].all()
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    v1 = base[
        (base["model"] == "lr_embeddings")
        & (base["feature_set"] == "concat")
        & ~base["in_middle_band"]
    ].set_index("participant_id")
    got = preds.set_index("participant_id")["prob_sad"]
    assert np.abs(got - v1.loc[got.index, "prob_sad"]).max() <= 1e-9
    for fold in range(config.cv.n_splits):
        f = v10.load_fold(fold, config)
        train, test = v10.fold_sets(fold, ctx)
        assert f["train_ids"] == train and f["test_ids"] == test
        assert not set(f["train_ids"]) & set(f["test_ids"])
        conf = sel.confidence(f["oof_prob"])
        for c, t in f["cutoffs"].items():
            assert t == pytest.approx(sel.cutoff(conf, c))


def test_flipping_test_labels_leaves_every_answered_set_unchanged(run_root):
    """R20: test labels never reach the answer/abstain decision."""
    ctx = v5.context(config)
    X = v10.feature_matrix(ctx, config)
    fold = 1
    train, test = v10.fold_sets(fold, ctx)
    y_train = v10.label_index(train, ctx, config)
    p, oof = v10.fold_fit(X, train, test, y_train, fold, config)
    flipped = ctx.labels.copy()
    col = config.labeling.label_column
    flipped.loc[test, col] = np.where(flipped.loc[test, col] == "SAD", "HAPPY", "SAD")
    ctx2 = v5.Context(flipped, ctx.primary, ctx.full, ctx.folds)
    y_train2 = v10.label_index(train, ctx2, config)
    p2, oof2 = v10.fold_fit(X, train, test, y_train2, fold, config)
    assert np.array_equal(p, p2) and np.array_equal(oof, oof2)
    for c in v10.all_coverages(config):
        t = sel.cutoff(sel.confidence(oof), c)
        t2 = sel.cutoff(sel.confidence(oof2), c)
        assert np.array_equal(
            sel.answered(sel.confidence(p), t), sel.answered(sel.confidence(p2), t2)
        )


def test_changing_test_outputs_leaves_every_cutoff_unchanged(run_root):
    """R21: the cut-off comes from outer-train OOF predictions only."""
    ctx = v5.context(config)
    X = v10.feature_matrix(ctx, config)
    fold = 2
    train, test = v10.fold_sets(fold, ctx)
    y_train = v10.label_index(train, ctx, config)
    p, oof = v10.fold_fit(X, train, test, y_train, fold, config)
    X2 = X.copy()
    X2.loc[test] = X2.loc[test] * 3.0 + 1.0
    p2, oof2 = v10.fold_fit(X2, train, test, y_train, fold, config)
    assert not np.allclose(p, p2)
    covs = v10.all_coverages(config)
    assert v10.fold_cutoffs(oof, covs) == v10.fold_cutoffs(oof2, covs)


def test_signal_raises_accuracy_on_the_confident_respondents(run_root):
    root, _, _, _ = run_root
    metrics = pd.read_csv(_out(root) / "metrics.csv")
    by = metrics.set_index("nominal_coverage")
    assert by.loc[0.3, "accuracy"] > by.loc[1.0, "accuracy"]
    assert by.loc[1.0, "n_answered"] == len(v5.context(config).primary)
    assert list(metrics["role"]).count("headline") == 1
    assert by.loc[0.3, "role"] == "headline"
    assert (metrics["accuracy_ci_low"] <= metrics["accuracy"]).all()
    curve = pd.read_csv(_out(root) / "curve.csv")
    assert curve["nominal_coverage"].tolist() == list(config.confident_v10.curve)
    per_fold = pd.read_csv(_out(root) / "per_fold.csv")
    head = per_fold[per_fold["nominal_coverage"] == 0.3]
    assert head["n_answered"].sum() == by.loc[0.3, "n_answered"]


def test_permutation_shuffles_only_outer_train_labels(run_root, monkeypatch):
    ctx = v5.context(config)
    X = v10.feature_matrix(ctx, config)
    plan = v10._plan(ctx, X, config)
    seen = {"fit": [], "inner": []}
    real_fit, real_inner = run_baselines.fit_lr, v10.inner_splits

    def spy_fit(X_train, y_train, cfg, **kw):
        seen["fit"].append((list(X_train.index), np.asarray(y_train), kw))
        return real_fit(X_train, y_train, cfg, **kw)

    def spy_inner(y_true, fold, cfg=config):
        seen["inner"].append((fold, np.asarray(y_true)))
        return real_inner(y_true, fold, cfg)

    monkeypatch.setattr(run_baselines, "fit_lr", spy_fit)
    monkeypatch.setattr(v10, "inner_splits", spy_inner)
    v10.null_draw(0, plan, X, config)
    truth = v10.label_index(ctx.primary, ctx, config)
    true_of = dict(zip(ctx.primary, truth))
    per_fold = 1 + config.confident_v10.inner_folds
    assert len(seen["fit"]) == per_fold * config.cv.n_splits
    for i, (ids, y, kw) in enumerate(seen["fit"]):
        _, train, test, _, _ = plan[i // per_fold]
        assert set(ids) <= set(train) and not set(ids) & set(test)
        cv = kw["cv_labels"]
        assert cv is not None
        assert np.array_equal(cv, [true_of[i] for i in ids])
    assert len(seen["inner"]) == config.cv.n_splits
    for (fold, y_true), (pf, train, _, y_train, _) in zip(seen["inner"], plan):
        assert fold == pf and np.array_equal(y_true, y_train)
    outer = [y for ids, y, _ in seen["fit"][:: 1 + config.confident_v10.inner_folds]]
    trains = [y_train for _, _, _, y_train, _ in plan]
    assert any(not np.array_equal(a, b) for a, b in zip(outer, trains))
    for a, b in zip(outer, trains):
        assert np.array_equal(np.sort(a), np.sort(b))


def test_identity_draw_reproduces_the_observed_headline(run_root, monkeypatch):
    root, _, _, _ = run_root
    ctx = v5.context(config)
    X = v10.feature_matrix(ctx, config)
    monkeypatch.setattr(v10, "shuffled_labels", lambda y, perm, fold, cfg: y.copy())
    acc, bal = v10.null_draw(0, v10._plan(ctx, X, config), X, config)
    head = pd.read_csv(_out(root) / "metrics.csv").query("role == 'headline'").iloc[0]
    assert acc == pytest.approx(head["accuracy"])
    assert bal == pytest.approx(head["balanced_accuracy"])


def test_pooled_rows_skip_files_with_other_respondents(run_root):
    root, _, _, _ = run_root
    pooled = pd.read_csv(_out(root) / "pooled_rows.csv")
    status = pooled.groupby(["model", "feature_set"])["status"].first()
    assert status[("lr_embeddings", "concat")] == v10.OK
    assert status[("cnn_hmm_fused", "fused")] == v10.OK
    assert status[("cnn_hmm_v9", "combined")] == v10.OK
    assert status[("lr_v7", "v7_all")] == v10.IDS_DIFFER
    assert status[("stack_v8", "all7+mb")] == v10.NOT_RUN
    skipped = pooled[pooled["status"] != v10.OK]
    assert skipped["accuracy"].isna().all()
    n = len(v5.context(config).primary)
    ok = pooled[(pooled["status"] == v10.OK) & (pooled["nominal_coverage"] == 0.3)]
    assert (ok["n_answered"] == round(0.3 * n)).all()


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "predictions.csv",
        "reproduction.csv",
        "cutoffs.csv",
        "metrics.csv",
        "curve.csv",
        "per_fold.csv",
        "pooled_rows.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    assert np.load(out / "permutation" / "headline.npy").shape == (N_DRAWS, 2)
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v10.txt").is_file()
    assert (final / "fig_v10_coverage.png").is_file()
    assert not diff["changed"] and not diff["missing"]
    assert not diff["new_outside_allowed"] and diff["new_allowed"]


def test_compare_fails_when_an_earlier_output_changes(run_root):
    root, _, _, _ = run_root
    path = root / "results" / "hmm_v9" / "primary" / "predictions.csv"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    try:
        with pytest.raises(RuntimeError, match="compare FAILED"):
            v10.step_compare(config)
    finally:
        path.write_bytes(original)
    stray = root / "results" / "baselines" / "primary" / "stray.csv"
    stray.write_text("x")
    try:
        with pytest.raises(RuntimeError, match="compare FAILED"):
            v10.step_compare(config)
    finally:
        stray.unlink()
    assert v10.step_compare(config)["changed"] == []


def test_report_header_and_every_accuracy_carries_its_context(run_root):
    root, _, _, _ = run_root
    text = (root / "results" / "final" / "EXPLORATORY_v10.txt").read_text()
    lines = text.splitlines()
    assert lines[0] == v10.REPORT_HEADER
    assert lines[0].startswith("EXPLORATORY, POST HOC (Deviation 12).")
    assert "Pre-declared headline: lr_embeddings/concat at coverage 0.30" in text
    assert "permutation test (N = 4" in text
    assert "not available (not run)" in text and "skipped: ids differ" in text
    numbered = [ln for ln in lines if re.search(r"(?<!balanced )accuracy \d", ln)]
    assert numbered
    for ln in numbered:
        assert "coverage" in ln and "n answered" in ln, ln
        assert "answered majority" in ln and "full-set accuracy" in ln, ln
    assert "When the model answered only the 30% of respondents" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.confident_v10, "headline_coverage", 0.2)
        with pytest.raises(RuntimeError, match="different settings"):
            v10.step_evaluate(config)
    with pytest.raises(RuntimeError, match="never overwritten"):
        v10.step_snapshot(config)


def test_execution_settings_do_not_block_a_resume(run_root):
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.confident_v10, "perm_chunk", 2)
        v10.step_evaluate(config)


def test_run_config_records_the_fixed_coverages(run_root):
    root, _, _, _ = run_root
    rc = json.loads((_out(root) / "run_config.json").read_text())
    assert rc["confident_v10"]["coverages"] == [1.0, 0.5, 0.3, 0.2, 0.1]
    assert rc["confident_v10"]["headline_coverage"] == 0.3
    assert "perm_chunk" not in rc["confident_v10"]


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("headline_coverage", 0.25, "headline_coverage"),
        ("coverages", (0.5, 0.3), "1.0"),
        ("model", ("lr_handcrafted", "all"), "lr_embeddings/concat"),
        ("seed", 7, "seed"),
    ],
)
def test_check_config_rejects_bad_settings(monkeypatch, key, value, match):
    monkeypatch.setattr(config.confident_v10, key, value)
    with pytest.raises(ValueError, match=match):
        v10.check_config(config)


def test_noise_gives_no_small_permutation_p(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp, {("confident_v10", "n_permutations"): 19})
        root = make_synthetic_root(tmp_path / "noise", n_participants=60, seed=5)
        _point(mp, root)
        run_baselines.run("primary")
        v10.step_snapshot(config)
        for step in ("fit", "evaluate", "permutation"):
            v10.run_step(step, config)
        perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
        assert perm["n"] == 19 and perm["p_accuracy"] > 0.05


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_confident_v10.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_confident_v10", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
