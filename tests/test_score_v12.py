"""Tests for v12 (score regression on frozen ConvNeXt-Tiny embeddings,
exploratory, Deviation 15). Synthetic data only; the backbone runs with
random weights (V12Config.weights = None), so nothing is downloaded."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v12 as v12
from src.features import embeddings_v12
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 50
N_DRAWS = 4
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("score_v12", "n_permutations"): N_DRAWS,
    ("score_v12", "permutation_chunk"): 3,
    ("score_v12", "n_bootstrap"): 50,
    ("score_v12", "weights"): None,
    ("evaluation", "n_bootstrap"): 50,
}
CANVAS = {"drawing": (32, 32), "word": (64, 32), "cursive": (80, 32)}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_config_is_the_pre_registered_design():
    e = config.score_v12
    assert e.headline == ("ridge_v12", "convnext_tiny_concat")
    assert e.paired_reference == ("lr_v12", "resnet18_concat")
    assert e.weights == "IMAGENET1K_V1" and e.embed_dim == 768
    assert e.score_column == "total_score" and e.analysis == "primary"
    assert len(e.ridge_alphas) == 13
    assert e.ridge_alphas[0] == pytest.approx(1e-2)
    assert e.ridge_alphas[-1] == pytest.approx(1e4)
    assert e.n_permutations == 1000 and e.seed == config.training.seed
    assert "score_v12" in config.runner.fingerprint_exclude
    assert len(v12.v12_rows(config)) == 4
    assert v12.v12_rows(config)[0] == e.headline


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(
        config.score_v12, "headline", ("lr_v12", "convnext_tiny_concat")
    )
    with pytest.raises(ValueError, match="ridge"):
        v12.check_config(config)
    monkeypatch.setattr(config.score_v12, "headline", ("ridge_v12", "vit_concat"))
    with pytest.raises(ValueError, match="headline"):
        v12.check_config(config)


def test_decision_rule_is_the_label_cutoff():
    cutoff = config.labeling.cutoff
    prob = v12.score_to_prob_sad([cutoff - 5, cutoff, cutoff + 5], 10.0, config)
    assert prob[0] > 0.5 and prob[1] == pytest.approx(0.5) and prob[2] < 0.5
    thr = config.aggregate.threshold
    assert (prob >= thr).tolist() == [True, True, False]
    with pytest.raises(ValueError, match="zero spread"):
        v12.score_to_prob_sad([cutoff], 0.0, config)


def test_ridge_learns_a_linear_score():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 10))
    y = 72 + 10 * X[:, 0] + rng.normal(scale=0.5, size=120)
    pipe = v12.ridge_fit(X[:100], y[:100], 0, config)
    assert np.corrcoef(pipe.predict(X[100:]), y[100:])[0, 1] > 0.9
    assert pipe.named_steps["ridge"].alpha_ in config.score_v12.ridge_alphas
    assert pipe.named_steps["pca"].n_components_ == 10


def test_backbone_gives_768_features_for_any_canvas(monkeypatch):
    import torch

    monkeypatch.setattr(config.score_v12, "weights", None)
    model = embeddings_v12.load_backbone("cpu", config)
    assert not any(p.requires_grad for p in model.parameters())
    for h, w in [(32, 32), (32, 64), (32, 80)]:
        assert model(torch.zeros(2, 3, h, w)).shape == (2, 768)


def test_imagenet_stats_match_the_v1_input_handling():
    embeddings_v12.check_imagenet_stats(config)  # no download needed


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic root with processed images -> v1 baselines (ResNet18
    embeddings) -> every v12 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        mp.setattr(config.preprocessing, "canvas_size", dict(CANVAS))
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v12") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
            images=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        run_baselines.run("primary")
        v12.step_snapshot(config)
        embedded = v12.step_embed(config, "cpu")
        summary = v12.preflight(config)
        v12.step_fit(config)
        v12.step_evaluate(config)
        v12.step_permutation(config)
        v12.step_report(config)
        diff = v12.step_compare(config)
        yield root, summary, diff, embedded, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "score_v12" / "primary"


def test_embed_writes_one_cache_per_family_and_reuses_it(run_root):
    root, _, _, embedded, _ = run_root
    assert [p.name for p in embedded] == [
        f"convnext_tiny_{f}.npz" for f in ("drawing", "word", "cursive")
    ]
    with np.load(embedded[1]) as z:
        assert z["embeddings"].shape[1] == 768
        assert np.isfinite(z["embeddings"]).all()
    stamps = [p.stat().st_mtime_ns for p in embedded]
    again = embeddings_v12.run("cpu", config)
    assert [p.stat().st_mtime_ns for p in again] == stamps  # cache hit


def test_preflight_counts(run_root):
    _, summary, _, _, _ = run_root
    assert summary["n_primary"] + summary["n_middle_band"] == summary["n_labeled"]
    assert summary["feature_dims"] == {
        "convnext_tiny": 3 * 768,
        "resnet18": 3 * 512,
    }
    for fold in summary["folds"].values():
        assert fold["n_train_middle_band"] > 0 and fold["n_test"] > 0


def test_predictions_cover_the_four_rows_on_the_primary_set(run_root):
    root, _, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    ctx = v5.context(config)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v12.v12_rows(config))
    for _, part in preds.groupby(["model", "feature_set"]):
        assert sorted(part["participant_id"]) == sorted(ctx.primary)
    assert not preds["in_middle_band"].any()
    assert set(preds["analysis"]) == {"primary"}


def test_folds_never_leak(run_root):
    ctx = v5.context(config)
    seen = []
    for fold in range(config.cv.n_splits):
        train, test = v12.fold_sets(fold, ctx)
        assert not set(train) & set(test)
        assert set(test) <= set(ctx.primary)
        seen += test
    assert sorted(seen) == sorted(ctx.primary)


def test_fit_uses_no_test_scores_or_labels(run_root):
    ctx = v5.context(config)
    mats = {
        p: v12.embedding_matrix(p, ctx.full, config)
        for p in config.score_v12.feature_prefixes
    }
    before, _ = v12.fold_predictions(0, ctx, mats, config)
    _, test = v12.fold_sets(0, ctx)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[test, col] = labels.loc[test, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    labels.loc[test, "total_score"] = 200.0 - labels.loc[test, "total_score"]
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    after, _ = v12.fold_predictions(0, flipped, mats, config)
    for a, b in zip(before, after):
        assert np.array_equal(a["prob_sad"].to_numpy(), b["prob_sad"].to_numpy())


def test_headline_pred_is_score_below_cutoff(run_root):
    root, _, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    head = preds[
        (preds["model"] == "ridge_v12")
        & (preds["feature_set"] == "convnext_tiny_concat")
    ]
    assert ((head["prob_sad"] >= 0.5) == (head["pred"] == "SAD")).all()
    details = _read(_out(root) / "fit_details.csv")
    assert set(details["feature_set"]) == {"convnext_tiny_concat", "resnet18_concat"}
    assert (details["sd_train"] > 0).all()
    assert details["ridge_alpha"].isin(config.score_v12.ridge_alphas).all()


def test_permutation_shuffles_only_training_scores(run_root, monkeypatch):
    ctx = v5.context(config)
    plan = v12._plan(ctx, config)
    a = v12.null_draw(0, plan, config)
    assert a == v12.null_draw(0, plan, config) and len(a) == 2
    calls = []
    real = v12.ridge_prob

    def spy(Xtr, y, Xte, fold, cfg=config):
        calls.append((fold, Xtr.shape[0], np.asarray(y).copy()))
        return real(Xtr, y, Xte, fold, cfg)

    monkeypatch.setattr(v12, "ridge_prob", spy)
    v12.null_draw(1, plan, config)
    assert len(calls) == config.cv.n_splits
    for (fold, Xtr, Xte, y_score, y_test), call in zip(plan, calls):
        assert call[0] == fold and call[1] == len(y_score)
        assert sorted(call[2]) == sorted(y_score)
        assert not np.array_equal(call[2], y_score)
        assert len(y_test) == Xte.shape[0]


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "fit_details.csv",
        "predictions.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v12.txt").is_file()
    assert (final / "fig_v12_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))
    assert any("convnext_tiny" in p for p in diff["new_allowed"])


def test_permutation_and_report_content(run_root):
    root, _, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "ridge_v12/convnext_tiny_concat" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    text = (root / "results" / "final" / "EXPLORATORY_v12.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 15)")
    assert "HEADLINE" in text and "lr_v12/resnet18_concat" in text
    assert "majority" in text and "v7 lr_v7/v7_all" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v12.step_snapshot(config)
    alphas = config.score_v12.ridge_alphas
    mp.setattr(config.score_v12, "ridge_alphas", (1.0,))
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v12.step_evaluate(config)
    finally:
        mp.setattr(config.score_v12, "ridge_alphas", alphas)
    mp.setattr(config.score_v12, "permutation_chunk", 2)  # execution only
    v12._start(config)
    mp.setattr(config.score_v12, "permutation_chunk", 3)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_score_v12.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_score_v12", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/score-v12" in code and "run_v12" in code
