"""Tests for v14 (ConvNeXt-Tiny fine-tuned on the score, exploratory,
Deviation 17). Synthetic data only; random weights, tiny canvases, CPU."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis import run_v14 as v14
from src.models.score_v14 import ScoreConvNeXt
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 40
N_DRAWS = 2
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("score_v14", "weights"): None,
    ("score_v14", "max_epochs"): 2,
    ("score_v14", "patience"): 1,
    ("score_v14", "batch_size"): 16,
    ("score_v14", "amp"): False,
    ("score_v14", "n_permutations"): N_DRAWS,
    ("score_v14", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
    ("data", "num_workers"): 0,
}
CANVAS = {"drawing": (32, 32), "word": (64, 32), "cursive": (80, 32)}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_config_is_the_pre_registered_design():
    v = config.score_v14
    assert v.weights == "IMAGENET1K_V1" and v.trainable_stages == (6, 7)
    assert (v.lr_backbone, v.lr_head, v.weight_decay) == (1e-4, 1e-3, 1e-4)
    assert (v.max_epochs, v.patience, v.huber_delta) == (20, 4, 1.0)
    assert (v.model, v.headline_feature_set) == ("score_v14", "convnext_ft")
    assert v.n_permutations == 20 and v.seed == config.training.seed
    assert [r[:2] for r in v.references] == [
        ("ens_v13", "v7_v12"),
        ("ridge_v12", "convnext_tiny_concat"),
    ]
    assert "score_v14" in config.runner.fingerprint_exclude
    v14.check_config(config)


def test_model_freezes_early_stages_and_outputs_one_score(monkeypatch):
    monkeypatch.setattr(config.score_v14, "weights", None)
    model = ScoreConvNeXt(config)
    for i, stage in enumerate(model.net.features):
        trained = any(p.requires_grad for p in stage.parameters())
        assert trained == (i in (6, 7)), i
    assert all(p.requires_grad for p in model.net.classifier.parameters())
    model.train()
    assert not model.net.features[0].training and model.net.features[7].training
    for h, w in [(32, 32), (32, 80)]:
        out = model(torch.zeros(3, 1, h, w))
        assert out.shape == (3,) and torch.isfinite(out).all()
    groups = model.param_groups(config)
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]


def test_family_batches_never_mix_families():
    fams = ["word"] * 5 + ["drawing"] * 3 + ["cursive"] * 4
    sampler = v14.FamilyBatches(fams, 2, True, 0)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 3 + 2 + 2
    assert sorted(i for b in batches for i in b) == list(range(len(fams)))
    for b in batches:
        assert len({fams[i] for i in b}) == 1


def test_parse_draws():
    assert list(v14.parse_draws(None, 3)) == [0, 1, 2]
    assert list(v14.parse_draws("1-2", 3)) == [1, 2]
    with pytest.raises(ValueError):
        v14.parse_draws("2-5", 3)


def test_draws_flag_needs_the_permutation_step():
    with pytest.raises(SystemExit):
        v14.main(["--step", "fit", "--draws", "0-1"])


# ---------------------------------------------------------------- end to end


def _write_references(root):
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    rows = base[(base["model"] == "lr_handcrafted") & (base["feature_set"] == "all")]
    for model, fs, rel in config.score_v14.references:
        path = root / "results" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.assign(model=model, feature_set=fs).to_csv(path, index=False)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        mp.setattr(config.preprocessing, "canvas_size", dict(CANVAS))
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v14") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
            images=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        run_baselines.run("primary")
        _write_references(root)
        v14.step_snapshot(config)
        summary = v14.preflight(config, "cpu")
        v14.step_fit(config, "cpu")
        v14.step_evaluate(config)
        partial = v14.step_permutation(config, "cpu", draws="0-0")
        v14.step_report(config)
        partial_text = (root / "results" / "final" / "EXPLORATORY_v14.txt").read_text()
        v14.step_permutation(config, "cpu")
        v14.step_report(config)
        diff = v14.step_compare(config)
        yield root, summary, diff, partial, partial_text, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "score_v14" / "primary"


def test_preflight_counts(run_root):
    _, summary, *_ = run_root
    assert summary["canvas_hw"] == {f: [h, w] for f, (w, h) in CANVAS.items()}
    assert summary["parameters"]["trained"] < summary["parameters"]["total"]
    for fold in summary["folds"].values():
        assert fold["n_inner_val"] > 0 and fold["n_test"] > 0
    assert all(summary["references_found"].values())


def test_folds_never_leak(run_root):
    ctx = v5.context(config)
    seen = []
    for fold in range(config.cv.n_splits):
        tr, va, te = v14.fold_sets(fold, ctx, config)
        assert not (set(tr) & set(va)) and not (set(tr + va) & set(te))
        assert set(te) <= set(ctx.primary)
        seen += te
    assert sorted(seen) == sorted(ctx.primary)


def test_predictions_cover_every_row_on_the_primary_set(run_root):
    root, *_ = run_root
    preds = _read(_out(root) / "predictions.csv")
    ctx = v5.context(config)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v14.v14_rows(config))
    for _, part in preds.groupby(["model", "feature_set"]):
        assert sorted(part["participant_id"]) == sorted(ctx.primary)
    assert ((preds["prob_sad"] >= 0.5) == (preds["pred"] == "SAD")).all()
    training = pd.read_csv(_out(root) / "training.csv")
    assert len(training) == config.cv.n_splits
    assert (training["epochs_run"] <= 2).all() and (training["sd"] > 0).all()


def test_headline_is_the_mean_over_all_crops(run_root):
    root, *_ = run_root
    part = _read(_out(root) / "parts" / "fold0.csv")
    info = json.loads((_out(root) / "parts" / "fold0.json").read_text())
    hat = info["mean"] + info["sd"] * part.groupby("participant_id")["z_hat"].mean()
    preds = _read(_out(root) / "predictions.csv")
    head = preds[(preds["feature_set"] == "convnext_ft") & (preds["fold"] == 0)]
    head = head.set_index("participant_id").loc[hat.index]
    want = 1 / (1 + np.exp((hat - config.labeling.cutoff) / info["sd"]))
    assert np.allclose(head["prob_sad"], want)
    assert set(part["task_family"]) == {"drawing", "word", "cursive"}


def test_targets_shuffle_only_training_pairs():
    ctx = v5.context(config)
    train = ctx.full[:20]
    s0, y0 = v14.targets(ctx, train, 0, None, config)
    s1, y1 = v14.targets(ctx, train, 0, 3, config)
    assert set(s0) == set(s1) == set(train)
    assert sorted(s0.values()) == sorted(s1.values())
    assert s0 != s1
    for p in train:  # pairs move together
        q = [k for k in train if s0[k] == s1[p] and y0[k] == y1[p]]
        assert q


def test_fit_resumes_from_saved_folds(run_root, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("retrained a saved fold")

    monkeypatch.setattr(v14, "train_fold", boom)
    v14.step_fit(config, "cpu")


def test_partial_permutation_gives_no_p(run_root):
    _, _, _, partial, partial_text, _ = run_root
    assert partial is None
    assert "NOT COMPLETE (1 of 2 draws)" in partial_text


def test_outputs_and_report(run_root):
    root, _, diff, *_ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "training.csv",
        "predictions.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    perm = pd.read_csv(out / "permutation.csv").iloc[0]
    assert perm["row"] == "score_v14/convnext_ft" and perm["n"] == N_DRAWS
    paired = pd.read_csv(out / "paired.csv")
    assert list(paired["reference"]) == [
        "ens_v13/v7_v12",
        "ridge_v12/convnext_tiny_concat",
    ]
    text = (root / "results" / "final" / "EXPLORATORY_v14.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 17)")
    assert "HEADLINE" in text and "REFERENCE" in text and "smallest possible p" in text
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))
    assert not (root / "models" / "score_v14").exists()


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    *_, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v14.step_snapshot(config)
    mp.setattr(config.score_v14, "lr_head", 1e-2)
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v14.step_evaluate(config)
    finally:
        mp.setattr(config.score_v14, "lr_head", 1e-3)
    mp.setattr(config.score_v14, "batch_size", 8)  # execution only
    try:
        v14._start(config)
    finally:
        mp.setattr(config.score_v14, "batch_size", 16)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_finetune_v14.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_finetune_v14", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/finetune-v14" in code and "run_v14" in code
    # every mode that runs a data step must unzip the data first
    assert 'if MODE in ("prepare", "finish", "perm", "final", "run"):' in code
