"""Tests for v13 (fixed equal-weight ensemble of v7 and v12, exploratory,
Deviation 16). Synthetic data only; the v12 backbone runs with random
weights (no download)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v7 as v7
from src.analysis import run_v12 as v12
from src.analysis import run_v13 as v13
from src.data import crop_manifest
from src.features import handcrafted
from src.preprocessing import pipeline
from src.training import run_baselines
from src.training import run_signal_v5 as v5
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
    ("evaluation", "n_bootstrap"): 50,
}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_config_is_the_pre_registered_design():
    e = config.ensemble_v13
    assert e.components == (
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    assert tuple(config.drawing_v7.headline) == e.components[0]
    assert tuple(config.score_v12.headline) == e.components[1]
    assert e.weights == (0.5, 0.5)
    assert (e.model, e.feature_set) == ("ens_v13", "v7_v12")
    assert e.n_permutations == 1000 and e.seed == config.training.seed
    assert "ensemble_v13" in config.runner.fingerprint_exclude
    v13.check_config(config)


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.ensemble_v13, "weights", (0.7, 0.4))
    with pytest.raises(ValueError, match="sum to 1"):
        v13.check_config(config)
    monkeypatch.setattr(config.ensemble_v13, "weights", (0.5, 0.5))
    monkeypatch.setattr(
        config.ensemble_v13, "components", (("lr_v7", "theory"), ("ridge_v12", "x"))
    )
    with pytest.raises(ValueError, match="headlines"):
        v13.check_config(config)


def test_combine_is_the_fixed_mean():
    out = v13.combine([np.array([0.2, 0.9]), np.array([0.6, 0.3])], config)
    assert np.allclose(out, [0.4, 0.6])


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
    """Raw synthetic crops -> v1 stand-ins -> v7 fit -> v12 fit -> every v13
    step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v13") / "root",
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
        v13.step_snapshot(config)
        summary = v13.preflight(config)
        v13.step_fit(config)
        v13.step_evaluate(config)
        v13.step_permutation(config)
        v13.step_report(config)
        diff = v13.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "ensemble_v13" / "primary"


def test_preflight_reproduces_both_components(run_root):
    _, summary, _, _ = run_root
    diffs = summary["fold0_refit_max_abs_diff"]
    assert set(diffs) == {"lr_v7/v7_all", "ridge_v12/convnext_tiny_concat"}
    assert all(d <= config.ensemble_v13.reproduce_atol for d in diffs.values())


def test_ensemble_is_the_mean_of_the_stored_components(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    p7 = _read(root / "results" / "drawing_v7" / "primary" / "predictions.csv")
    p12 = _read(root / "results" / "score_v12" / "primary" / "predictions.csv")

    def row(frame, model, fs):
        part = frame[(frame["model"] == model) & (frame["feature_set"] == fs)]
        return part.set_index("participant_id")

    ens = row(preds, "ens_v13", "v7_v12")
    a = row(p7, "lr_v7", "v7_all").loc[ens.index]
    b = row(p12, "ridge_v12", "convnext_tiny_concat").loc[ens.index]
    assert np.allclose(ens["prob_sad"], 0.5 * a["prob_sad"] + 0.5 * b["prob_sad"])
    assert (ens["fold"] == a["fold"]).all() and (ens["label"] == a["label"]).all()
    assert ((ens["prob_sad"] >= 0.5) == (ens["pred"] == "SAD")).all()
    ctx = v5.context(config)
    assert sorted(ens.index) == sorted(ctx.primary)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v13.v13_rows(config))


def test_a_changed_component_input_stops_preflight(run_root):
    ctx = v5.context(config)
    table = v13.component_table(ctx, config)
    bad = table.copy()
    bad["p1"] = 1.0 - bad["p1"]  # stored predictions no longer match a refit
    with pytest.raises(RuntimeError, match="differs from the stored"):
        v13.check_reproduces(bad, v13.refitters(ctx, config), config)


def test_permutation_refits_each_component_with_shuffled_training(
    run_root, monkeypatch
):
    ctx = v5.context(config)
    refits = v13.refitters(ctx, config)
    truth = dict(zip(ctx.primary, ctx.is_sad(ctx.primary, config)))
    a = v13.null_draw(0, refits, truth, config)
    assert a == v13.null_draw(0, refits, truth, config) and len(a) == 2
    calls = []
    real_lr, real_ridge = v13.v7.lr_fit, v13.v12.ridge_prob

    def spy_lr(X, train, y, fold, cfg=config, y_true=None):
        calls.append(("v7", fold, np.asarray(y).copy(), np.asarray(y_true)))
        return real_lr(X, train, y, fold, cfg, y_true=y_true)

    def spy_ridge(Xtr, y, Xte, fold, cfg=config):
        calls.append(("v12", fold, np.asarray(y).copy(), None))
        return real_ridge(Xtr, y, Xte, fold, cfg)

    monkeypatch.setattr(v13.v7, "lr_fit", spy_lr)
    monkeypatch.setattr(v13.v12, "ridge_prob", spy_ridge)
    v13.null_draw(1, refits, truth, config)
    assert len(calls) == 2 * config.cv.n_splits
    for name, fold, y, y_true in calls:
        if name == "v7":
            assert sorted(y) == sorted(y_true)  # a shuffle of the true labels
        else:
            assert sorted(y) == sorted(refits[1].plan[fold][2])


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
    assert (final / "EXPLORATORY_v13.txt").is_file()
    assert (final / "fig_v13_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))


def test_permutation_and_report_content(run_root):
    root, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "ens_v13/v7_v12" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    paired = pd.read_csv(_out(root) / "paired.csv")
    assert list(paired["reference"]) == [
        "lr_v7/v7_all",
        "ridge_v12/convnext_tiny_concat",
    ]
    text = (root / "results" / "final" / "EXPLORATORY_v13.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 16)")
    assert "HEADLINE" in text and "Nothing is fit" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v13.step_snapshot(config)
    mp.setattr(config.ensemble_v13, "weights", (0.6, 0.4))
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v13.step_evaluate(config)
    finally:
        mp.setattr(config.ensemble_v13, "weights", (0.5, 0.5))
    mp.setattr(config.ensemble_v13, "permutation_chunk", 2)  # execution only
    try:
        v13._start(config)
    finally:
        mp.setattr(config.ensemble_v13, "permutation_chunk", 3)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_ensemble_v13.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_ensemble_v13", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/ensemble-v13" in code and "run_v13" in code
