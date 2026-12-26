"""Tests for v15 (fixed equal-weight ensemble of v5, v7 and v12, exploratory,
Deviation 18). Synthetic data only; the v12 backbone runs with random
weights (no download) and v5's style/dinov2 caches are synthetic stand-ins."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v7 as v7
from src.analysis import run_v12 as v12
from src.analysis import run_v13 as v13
from src.analysis import run_v15 as v15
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
    ("ensemble_v13", "n_permutations"): N_DRAWS,
    ("ensemble_v13", "permutation_chunk"): 3,
    ("ensemble_v13", "n_bootstrap"): 50,
    ("signal_v5", "inner_cv"): 3,
    ("signal_v5", "ridge_alphas"): (1.0, 100.0),
    ("ensemble_v15", "n_permutations"): N_DRAWS,
    ("ensemble_v15", "permutation_chunk"): 3,
    ("ensemble_v15", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_config_is_the_pre_registered_design():
    e = config.ensemble_v15
    assert e.components == (
        ("ridge_v5", "all_v5"),
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    assert tuple(config.signal_v5.headline) == e.components[0]
    assert tuple(config.drawing_v7.headline) == e.components[1]
    assert tuple(config.score_v12.headline) == e.components[2]
    assert np.allclose(e.weights, (1 / 3, 1 / 3, 1 / 3))
    assert (e.model, e.feature_set) == ("ens_v15", "v5_v7_v12")
    assert e.reference[:2] == ("ens_v13", "v7_v12")
    assert e.n_permutations == 1000 and e.seed == config.training.seed
    assert "ensemble_v15" in config.runner.fingerprint_exclude
    v15.check_config(config)


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.ensemble_v15, "weights", (0.5, 0.4, 0.3))
    with pytest.raises(ValueError, match="sum to 1"):
        v15.check_config(config)
    monkeypatch.setattr(config.ensemble_v15, "weights", (1 / 3, 1 / 3, 1 / 3))
    monkeypatch.setattr(
        config.ensemble_v15,
        "components",
        (("lr_v7", "v7_all"), ("ridge_v12", "convnext_tiny_concat")),
    )
    with pytest.raises(ValueError, match="headlines"):
        v15.check_config(config)


def test_combine_is_the_fixed_mean():
    out = v15.combine(
        [np.array([0.3, 0.9]), np.array([0.6, 0.3]), np.array([0.0, 0.6])], config
    )
    assert np.allclose(out, [0.3, 0.6])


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
    """Raw synthetic crops -> v1 stand-ins -> v5, v7, v12 fits -> v13 (the
    reference) -> every v15 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v15") / "root",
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
        v13.step_fit(config)
        v15.step_snapshot(config)
        summary = v15.preflight(config)
        v15.step_fit(config)
        v15.step_evaluate(config)
        v15.step_permutation(config)
        v15.step_report(config)
        diff = v15.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "ensemble_v15" / "primary"


def test_preflight_reproduces_all_components(run_root):
    _, summary, _, _ = run_root
    diffs = summary["fold0_refit_max_abs_diff"]
    assert set(diffs) == {
        "ridge_v5/all_v5",
        "lr_v7/v7_all",
        "ridge_v12/convnext_tiny_concat",
    }
    assert all(d <= config.ensemble_v15.reproduce_atol for d in diffs.values())


def test_ensemble_is_the_mean_of_the_stored_components(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    p7 = _read(root / "results" / "drawing_v7" / "primary" / "predictions.csv")
    p12 = _read(root / "results" / "score_v12" / "primary" / "predictions.csv")
    p5 = _read(root / "results" / "signal_v5" / "primary" / "predictions.csv")

    def row(frame, model, fs):
        part = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
        return part.set_index("participant_id")

    ens = row(preds, "ens_v15", "v5_v7_v12")
    a = row(p7, "lr_v7", "v7_all").loc[ens.index]
    b = row(p12, "ridge_v12", "convnext_tiny_concat").loc[ens.index]
    c = row(p5, "ridge_v5", "all_v5").loc[ens.index]
    want = (a["prob_sad"] + b["prob_sad"] + c["prob_sad"]) / 3
    assert np.allclose(ens["prob_sad"], want)
    assert len(row(p5, "ridge_v5", "all_v5")) > len(ens)  # v5 also has the band
    assert (ens["fold"] == a["fold"]).all() and (ens["label"] == a["label"]).all()
    assert ((ens["prob_sad"] >= 0.5) == (ens["pred"] == "SAD")).all()
    ctx = v5.context(config)
    assert sorted(ens.index) == sorted(ctx.primary)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v15.v15_rows(config))


def test_a_changed_component_input_stops_preflight(run_root):
    ctx = v5.context(config)
    table = v15.component_table(ctx, config)
    refits = v15.refitters(ctx, config)
    for col in ("p0", "p1", "p2"):
        bad = table.copy()
        bad[col] = 1.0 - bad[col]  # stored predictions no longer match a refit
        with pytest.raises(RuntimeError, match="differs from the stored"):
            v15.check_reproduces(bad, refits, config)


def test_permutation_refits_each_component_with_shuffled_training(
    run_root, monkeypatch
):
    ctx = v5.context(config)
    refits = v15.refitters(ctx, config)
    truth = dict(zip(ctx.primary, ctx.is_sad(ctx.primary, config)))
    a = v15.null_draw(0, refits, truth, config)
    assert a == v15.null_draw(0, refits, truth, config) and len(a) == 2
    calls = []
    real_lr, real_ridge = v15.v7.lr_fit, v15.v12.ridge_prob
    real_v5 = v15.v5.fit_ridge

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

    monkeypatch.setattr(v15.v7, "lr_fit", spy_lr)
    monkeypatch.setattr(v15.v12, "ridge_prob", spy_ridge)
    monkeypatch.setattr(v15.v5, "fit_ridge", spy_v5)
    v15.null_draw(1, refits, truth, config)
    assert len(calls) == 3 * config.cv.n_splits
    for name, fold, y, y_true in calls:
        if name == "v12":
            assert sorted(y) == sorted(refits[2].plan[fold][2])
        else:  # a shuffle of the true training targets, not the targets
            assert sorted(y) == sorted(y_true)
            assert not np.array_equal(y, y_true)


def test_v5_refit_returns_only_primary_test_respondents(run_root):
    ctx = v5.context(config)
    refit = v15.refitters(ctx, config)[0]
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
    assert (final / "EXPLORATORY_v15.txt").is_file()
    assert (final / "fig_v15_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))


def test_permutation_and_report_content(run_root):
    root, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "ens_v15/v5_v7_v12" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    paired = pd.read_csv(_out(root) / "paired.csv")
    assert list(paired["reference"]) == [
        "ens_v13/v7_v12",
        "ridge_v5/all_v5",
        "lr_v7/v7_all",
        "ridge_v12/convnext_tiny_concat",
    ]
    text = (root / "results" / "final" / "EXPLORATORY_v15.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 18)")
    assert "HEADLINE" in text and "REFERENCE" in text and "Nothing is fit" in text
    assert "60% target" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v15.step_snapshot(config)
    mp.setattr(config.ensemble_v15, "weights", (0.5, 0.25, 0.25))
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v15.step_evaluate(config)
    finally:
        mp.setattr(config.ensemble_v15, "weights", (1 / 3, 1 / 3, 1 / 3))
    mp.setattr(config.ensemble_v15, "permutation_chunk", 2)  # execution only
    try:
        v15._start(config)
    finally:
        mp.setattr(config.ensemble_v15, "permutation_chunk", 3)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_ensemble_v15.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_ensemble_v15", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/ensemble-v15" in code and "run_v15" in code
