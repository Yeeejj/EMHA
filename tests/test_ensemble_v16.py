"""Tests for v16 (fixed equal-weight ensemble of every pre-registered
linear model, exploratory, Deviation 19). Synthetic data only; the v12
backbone runs with random weights (no download) and v5's style/dinov2
caches are synthetic stand-ins."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v7 as v7
from src.analysis import run_v12 as v12
from src.analysis import permutation as perm_h1
from src.analysis import run_v15 as v15
from src.analysis import run_v16 as v16
from src.data import crop_manifest
from src.features import handcrafted
from src.features.embeddings import FAMILIES
from src.preprocessing import pipeline
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.utils import synthetic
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
    ("score_v12", "n_permutations"): N_DRAWS,
    ("score_v12", "permutation_chunk"): 3,
    ("score_v12", "n_bootstrap"): 50,
    ("score_v12", "weights"): None,
    ("signal_v5", "inner_cv"): 3,
    ("signal_v5", "ridge_alphas"): (1.0, 100.0),
    ("ensemble_v15", "n_permutations"): N_DRAWS,
    ("ensemble_v15", "permutation_chunk"): 3,
    ("ensemble_v15", "n_bootstrap"): 50,
    ("ensemble_v16", "n_permutations"): N_DRAWS,
    ("ensemble_v16", "permutation_chunk"): 3,
    ("ensemble_v16", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_config_is_the_pre_registered_design():
    e = config.ensemble_v16
    assert e.components == (
        ("lr_handcrafted", "all"),
        ("lr_embeddings", "concat"),
        ("ridge_v5", "all_v5"),
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    assert set(map(tuple, config.permutation.lr_models)) == set(e.components[:2])
    assert tuple(config.signal_v5.headline) == e.components[2]
    assert tuple(config.drawing_v7.headline) == e.components[3]
    assert tuple(config.score_v12.headline) == e.components[4]
    assert np.allclose(e.weights, (0.2,) * 5)
    assert (e.model, e.feature_set) == ("ens_v16", "all_linear")
    assert e.reference[:2] == ("ens_v15", "v5_v7_v12")
    assert e.reference[2] == "ensemble_v15/primary/predictions.csv"
    assert e.n_permutations == 1000 and e.seed == config.training.seed
    assert "ensemble_v16" in config.runner.fingerprint_exclude
    v16.check_config(config)


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.ensemble_v16, "weights", (0.3, 0.2, 0.2, 0.2, 0.2))
    with pytest.raises(ValueError, match="sum to 1"):
        v16.check_config(config)
    monkeypatch.setattr(config.ensemble_v16, "weights", (0.2,) * 5)
    monkeypatch.setattr(
        config.ensemble_v16, "components", config.ensemble_v15.components
    )
    with pytest.raises(ValueError, match="headlines"):
        v16.check_config(config)


def test_combine_is_the_fixed_mean():
    probs = [np.array([0.1 * k, 1.0 - 0.1 * k]) for k in range(5)]
    assert np.allclose(v16.combine(probs, config), [0.2, 0.8])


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


def _write_v5_blocks(root, seed=3):
    """Stand-in style/dinov2 caches with the synthetic layout (as
    tests/test_signal_v5.py)."""
    labels = pd.read_csv(
        root / "metadata" / "labels.csv", dtype={"participant_id": str}
    )
    rng = np.random.default_rng(seed)
    emb_dir = root / "results" / "embeddings"
    for block, dim in (("style", 64), ("dinov2", 48)):
        for family in FAMILIES:
            arrays = synthetic._embeddings(labels, rng, family, dim, True, 3, 1.0)
            np.savez_compressed(emb_dir / f"{block}_{family}.npz", **arrays)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Raw synthetic crops -> v1 baselines and stand-ins -> v5, v7, v12 fits
    -> v15 fit (the reference) -> every v16 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v16") / "root",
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
        v7.step_features(config)
        v7.step_fit(config)
        v12.step_embed(config, "cpu")
        v12.step_fit(config)
        _write_v5_blocks(root)
        v5.step_fit(config)
        v15.step_fit(config)
        v16.step_snapshot(config)
        summary = v16.preflight(config)
        v16.step_fit(config)
        v16.step_evaluate(config)
        v16.step_permutation(config)
        v16.step_report(config)
        diff = v16.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "ensemble_v16" / "primary"


def test_preflight_reproduces_all_components(run_root):
    _, summary, _, _ = run_root
    diffs = summary["fold0_refit_max_abs_diff"]
    assert set(diffs) == {
        "lr_handcrafted/all",
        "lr_embeddings/concat",
        "ridge_v5/all_v5",
        "lr_v7/v7_all",
        "ridge_v12/convnext_tiny_concat",
    }
    assert all(d <= config.ensemble_v16.reproduce_atol for d in diffs.values())


def test_ensemble_is_the_mean_of_the_stored_components(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    p7 = _read(root / "results" / "drawing_v7" / "primary" / "predictions.csv")
    p12 = _read(root / "results" / "score_v12" / "primary" / "predictions.csv")
    p5 = _read(root / "results" / "signal_v5" / "primary" / "predictions.csv")
    pb = _read(root / "results" / "baselines" / "primary" / "predictions.csv")

    def row(frame, model, fs):
        part = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
        return part.set_index("participant_id")

    ens = row(preds, "ens_v16", "all_linear")
    a = row(p7, "lr_v7", "v7_all").loc[ens.index]
    b = row(p12, "ridge_v12", "convnext_tiny_concat").loc[ens.index]
    c = row(p5, "ridge_v5", "all_v5").loc[ens.index]
    d = row(pb, "lr_handcrafted", "all").loc[ens.index]
    f = row(pb, "lr_embeddings", "concat").loc[ens.index]
    want = (a["prob_sad"] + b["prob_sad"] + c["prob_sad"] + d["prob_sad"]) / 5
    want = want + f["prob_sad"] / 5
    assert np.allclose(ens["prob_sad"], want)
    assert len(row(p5, "ridge_v5", "all_v5")) > len(ens)  # v5 also has the band
    assert (ens["fold"] == a["fold"]).all() and (ens["label"] == a["label"]).all()
    assert ((ens["prob_sad"] >= 0.5) == (ens["pred"] == "SAD")).all()
    ctx = v5.context(config)
    assert sorted(ens.index) == sorted(ctx.primary)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v16.v16_rows(config))


def test_a_changed_component_input_stops_preflight(run_root):
    ctx = v5.context(config)
    table = v16.component_table(ctx, config)
    refits = v16.refitters(ctx, config)
    for col in ("p0", "p1", "p2", "p3", "p4"):
        bad = table.copy()
        bad[col] = 1.0 - bad[col]  # stored predictions no longer match a refit
        with pytest.raises(RuntimeError, match="differs from the stored"):
            v16.check_reproduces(bad, refits, config)


def test_permutation_refits_each_component_with_shuffled_training(
    run_root, monkeypatch
):
    ctx = v5.context(config)
    refits = v16.refitters(ctx, config)
    truth = dict(zip(ctx.primary, ctx.is_sad(ctx.primary, config)))
    a = v16.null_draw(0, refits, truth, config)
    assert a == v16.null_draw(0, refits, truth, config) and len(a) == 2
    calls = []
    real_lr, real_ridge = v16.v7.lr_fit, v16.v12.ridge_prob
    real_v5, real_base = v16.v5.fit_ridge, v16.fit_lr
    true_y = {fold: r._y(r.plan[fold][0]) for r in refits[:2] for fold in r.plan}

    def spy_base(X, y, cfg=config, pca=False, seed=None):
        fold = seed - config.training.seed
        calls.append(("base", fold, np.asarray(y).copy(), true_y[fold]))
        return real_base(X, y, cfg, pca=pca, seed=seed)

    def spy_lr(X, train, y, fold, cfg=config, y_true=None):
        calls.append(("v7", fold, np.asarray(y).copy(), np.asarray(y_true)))
        return real_lr(X, train, y, fold, cfg, y_true=y_true)

    def spy_ridge(Xtr, y, Xte, fold, cfg=config):
        calls.append(("v12", fold, np.asarray(y).copy(), None))
        return real_ridge(Xtr, y, Xte, fold, cfg)

    def spy_v5(rf, score, sad, cfg=config, **kw):
        true = ctx.column(v5.SCORE_COLUMN, rf.train_ids).astype(float)
        calls.append(("v5", None, np.asarray(score).copy(), true))
        return real_v5(rf, score, sad, cfg, **kw)

    monkeypatch.setattr(v16, "fit_lr", spy_base)
    monkeypatch.setattr(v16.v7, "lr_fit", spy_lr)
    monkeypatch.setattr(v16.v12, "ridge_prob", spy_ridge)
    monkeypatch.setattr(v16.v5, "fit_ridge", spy_v5)
    v16.null_draw(1, refits, truth, config)
    assert len(calls) == 5 * config.cv.n_splits
    for name, fold, y, y_true in calls:
        if name == "v12":
            assert sorted(y) == sorted(refits[4].plan[fold][2])
        else:  # a shuffle of the true training targets, not the targets
            assert sorted(y) == sorted(y_true)
            assert not np.array_equal(y, y_true)


def test_baseline_draws_shuffle_as_the_primary_permutation_test(run_root):
    """A v16 baseline draw uses the same shuffled training labels as
    src/analysis/permutation.py's LR null for the same (draw, fold)."""
    ctx = v5.context(config)
    refit = v16.refitters(ctx, config)[0]
    h1 = perm_h1._context("primary", config)
    seen = {}
    real = v16.fit_lr

    def spy(X, y, cfg=config, pca=False, seed=None):
        seen[seed - config.training.seed] = (list(X.index), np.asarray(y).copy())
        return real(X, y, cfg, pca=pca, seed=seed)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v16, "fit_lr", spy)
        for fold in range(config.cv.n_splits):
            refit.prob(fold, perm=2)
    want = perm_h1.permuted_train_labels(h1, 2, config.training.seed, config)
    for fold, (train, _) in enumerate(h1.splits):
        ids, y = seen[fold]
        assert ids == list(train)
        assert np.array_equal(y, want[fold])


def test_baseline_refit_trains_on_primary_respondents_only(run_root):
    ctx = v5.context(config)
    middle = ctx.middle()
    for refit in v16.refitters(ctx, config)[:2]:
        for fold, (train, test) in refit.plan.items():
            assert not set(train) & set(test)
            assert not (set(train) | set(test)) & middle
            ids, prob = refit.prob(fold)
            assert ids == test and len(prob) == len(test)


def test_v5_refit_returns_only_primary_test_respondents(run_root):
    ctx = v5.context(config)
    refit = v16.refitters(ctx, config)[2]
    middle = ctx.middle()
    for fold in range(config.cv.n_splits):
        ids, prob = refit.prob(fold)
        assert ids and not set(ids) & middle and len(ids) == len(prob)
        assert set(ids) <= set(ctx.primary)


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "predictions.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v16.txt").is_file()
    assert (final / "fig_v16_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))


def test_permutation_and_report_content(run_root):
    root, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "ens_v16/all_linear" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    paired = pd.read_csv(_out(root) / "paired.csv")
    assert list(paired["reference"]) == [
        "ens_v15/v5_v7_v12",
        "lr_handcrafted/all",
        "lr_embeddings/concat",
        "ridge_v5/all_v5",
        "lr_v7/v7_all",
        "ridge_v12/convnext_tiny_concat",
    ]
    text = (root / "results" / "final" / "EXPLORATORY_v16.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 19)")
    assert "HEADLINE" in text and "REFERENCE" in text and "Nothing is fit" in text
    flat = " ".join(text.split())
    assert "60% target" in flat and "v15 is not replaced" in flat
    assert "sixteenth look" in flat


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v16.step_snapshot(config)
    mp.setattr(config.ensemble_v16, "weights", (0.4, 0.15, 0.15, 0.15, 0.15))
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v16.step_evaluate(config)
    finally:
        mp.setattr(config.ensemble_v16, "weights", (0.2,) * 5)
    mp.setattr(config.ensemble_v16, "permutation_chunk", 2)  # execution only
    try:
        v16._start(config)
    finally:
        mp.setattr(config.ensemble_v16, "permutation_chunk", 3)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_ensemble_v16.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_ensemble_v16", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/ensemble-v16" in code and "run_v16" in code
