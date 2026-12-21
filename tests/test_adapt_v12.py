"""Tests for v12 (label-free handwriting adaptation of the v1 backbone,
exploratory, Deviation 15). Synthetic data only."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.analysis import run_v12 as v12
from src.features import adapt_v12 as adapt
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.training.splits import LeakageError
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 40
N_DRAWS = 4
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("adapt_v12", "weights"): None,
    ("adapt_v12", "epochs"): 1,
    ("adapt_v12", "batch_size"): 16,
    ("adapt_v12", "device"): "cpu",
    ("adapt_v12", "n_permutations"): N_DRAWS,
    ("adapt_v12", "permutation_chunk"): 3,
    ("adapt_v12", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
CANVAS = {"drawing": (32, 32), "word": (64, 32), "cursive": (80, 32)}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_nt_xent_prefers_matching_views():
    torch.manual_seed(0)
    z = torch.randn(8, 16)
    matched = adapt.nt_xent(z, z + 0.01 * torch.randn(8, 16), 0.2)
    shuffled = adapt.nt_xent(z, torch.randn(8, 16), 0.2)
    assert matched < shuffled
    with pytest.raises(ValueError, match="at least 2"):
        adapt.nt_xent(z[:1], z[:1], 0.2)


def test_translation_only_moves_ink():
    img = Image.new("L", (40, 20), 0)
    img.paste(255, (16, 8, 24, 12))  # ink block well inside the canvas
    t = adapt.RandomFractionTranslate(0.125, fill=0)
    for _ in range(20):
        out = t(img)
        assert out.size == img.size
        a = np.asarray(out)
        assert a.sum() == np.asarray(img).sum()  # nothing scaled, cut or added
        rows, cols = np.nonzero(a)
        assert rows.max() - rows.min() == 3 and cols.max() - cols.min() == 7
    with pytest.raises(ValueError, match="translate_frac"):
        adapt.RandomFractionTranslate(0.5, fill=0)


def test_views_use_only_the_allowed_augmentations():
    allowed = (
        adapt.RandomFractionTranslate,
        transforms.ColorJitter,
        transforms.RandomApply,
        transforms.ToTensor,
        transforms.Normalize,
    )
    steps = adapt.view_transform(config).transforms
    assert all(isinstance(s, allowed) for s in steps)
    blur = [s for s in steps if isinstance(s, transforms.RandomApply)][0]
    assert all(isinstance(t, transforms.GaussianBlur) for t in blur.transforms)


def test_only_layer3_layer4_and_head_train(monkeypatch):
    monkeypatch.setattr(config.adapt_v12, "weights", None)
    net = adapt.SimCLRNet(config).train()
    for name, module in net.backbone.named_children():
        grads = {p.requires_grad for p in module.parameters()}
        if name in ("layer3", "layer4"):
            assert grads == {True} and module.training
        elif grads:
            assert grads == {False} and not module.training  # BN stats fixed
    assert all(p.requires_grad for p in net.head.parameters())
    opt = adapt.optimizer_for(net, config)
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs == [config.adapt_v12.lr_backbone, config.adapt_v12.lr_head]
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n_opt == n_train


def test_epoch_batches_cover_every_crop_once_one_family_each():
    fam = ["drawing"] * 5 + ["word"] * 33 + ["cursive"] * 17
    crops = pd.DataFrame({"task_family": fam})
    batches = adapt.epoch_batches(crops, np.random.default_rng(0), config)
    seen = np.concatenate([idx for _, idx in batches])
    assert sorted(seen) == list(range(len(fam)))
    for family, idx in batches:
        assert set(crops.loc[idx, "task_family"]) == {family}
        assert len(idx) >= 2


def test_adaptation_set_never_holds_the_fold():
    ids = [f"{i:03d}" for i in range(1, 21)]
    folds = pd.DataFrame(
        {"participant_id": ids, "outer_fold": [i % 5 for i in range(20)]}
    )
    for fold in range(5):
        outside, inside = adapt.adaptation_ids(fold, folds, ids)
        assert not set(outside) & set(inside)
        assert sorted(outside + inside) == ids
        assert set(inside) == set(
            folds.loc[folds["outer_fold"] == fold, "participant_id"]
        )


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.adapt_v12, "headline", "nope")
    with pytest.raises(ValueError, match="headline"):
        v12.check_config(config)
    monkeypatch.setattr(config.adapt_v12, "headline", "concat")
    monkeypatch.setattr(config.adapt_v12, "trainable_layers", ("fc",))
    with pytest.raises(ValueError, match="trainable_layers"):
        v12.check_config(config)


def test_config_is_the_pre_registered_design():
    a = config.adapt_v12
    assert (a.model, a.headline) == ("lr_v12", "concat")
    assert a.weights == "IMAGENET1K_V1" and a.temperature == 0.2
    assert (a.proj_hidden, a.proj_dim) == (512, 128)
    assert a.trainable_layers == ("layer3", "layer4")
    assert (a.lr_backbone, a.lr_head, a.weight_decay) == (1e-4, 1e-3, 1e-4)
    assert (a.epochs, a.batch_size, a.translate_frac) == (30, 64, 0.125)
    assert a.paired_reference == ("lr_embeddings", "concat")
    assert a.n_permutations == 1000 and a.seed == config.training.seed
    assert "adapt_v12" in config.runner.fingerprint_exclude


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic root with processed images -> v1 baselines -> every v12 step."""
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
        summary = v12.preflight(config)
        v12.step_adapt(config)
        v12.step_embed(config)
        v12.step_fit(config)
        v12.step_evaluate(config)
        v12.step_permutation(config)
        v12.step_report(config)
        diff = v12.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "adapt_v12" / "primary"


def test_preflight_counts(run_root):
    _, summary, _, _ = run_root
    assert summary["v1_reference_found"]
    for fold in summary["folds"].values():
        assert fold["n_adapt_middle_band"] > 0 and fold["n_test"] > 0
        assert fold["n_fold_respondents_excluded"] >= fold["n_test"]


def test_adaptation_never_saw_a_fold_respondent(run_root):
    ctx = v5.context(config)
    for fold in range(config.cv.n_splits):
        record = json.loads(adapt.record_path(fold, config).read_text())
        in_fold = set(ctx.folds.loc[ctx.folds["outer_fold"] == fold, "participant_id"])
        assert not set(record["adaptation_ids"]) & in_fold
        assert set(record["adaptation_ids"]) | in_fold == set(ctx.full)
        assert len(record["loss_per_epoch"]) == config.adapt_v12.epochs


def test_adaptation_set_reads_no_label(run_root):
    ctx = v5.context(config)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels[col] = labels[col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    for fold in range(config.cv.n_splits):
        a, _ = v12.adaptation_crops(fold, ctx, config)
        b, _ = v12.adaptation_crops(fold, flipped, config)
        pd.testing.assert_frame_equal(a, b)


def test_a_tampered_record_stops_the_run(run_root):
    ctx = v5.context(config)
    path = adapt.record_path(0, config)
    original = path.read_text()
    record = json.loads(original)
    record["adaptation_ids"] = sorted(ctx.full)  # includes fold-0 respondents
    path.write_text(json.dumps(record))
    try:
        with pytest.raises((RuntimeError, LeakageError)):
            v12.check_record(0, ctx, config)
    finally:
        path.write_text(original)


def test_embeddings_cover_every_labeled_crop(run_root):
    ctx = v5.context(config)
    every = adapt.read_crops(ctx.full, config)
    for fold in range(config.cv.n_splits):
        n = 0
        for family in adapt.FAMILIES:
            with np.load(adapt.embeddings_path(fold, family, config)) as z:
                assert z["embeddings"].shape[1] == 512
                assert np.isfinite(z["embeddings"]).all()
                n += len(z["participant_id"])
        assert n == len(every)


def test_predictions_cover_the_four_rows_on_the_primary_set(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    ctx = v5.context(config)
    assert set(zip(preds["model"], preds["feature_set"])) == set(v12.v12_rows(config))
    for _, part in preds.groupby(["model", "feature_set"]):
        assert sorted(part["participant_id"]) == sorted(ctx.primary)
    assert not preds["in_middle_band"].any()


def test_fit_uses_no_test_labels(run_root):
    ctx = v5.context(config)
    before, test = v12.fold_probs(0, ctx, config)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[test, col] = labels.loc[test, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    after, _ = v12.fold_probs(0, flipped, config)
    for row in before:
        assert np.array_equal(before[row], after[row])


def test_permutation_shuffles_only_training_labels(run_root, monkeypatch):
    ctx = v5.context(config)
    plan = v12._plan(ctx, config)
    a = v12.null_draw(0, plan, config)
    assert a == v12.null_draw(0, plan, config) and len(a) == 2
    calls = []
    real = v12.rb.fit_lr

    def spy(X, y, cfg, pca=False, seed=None, impute=None, cv_labels=None):
        calls.append((np.asarray(y).copy(), np.asarray(cv_labels).copy(), len(X)))
        return real(X, y, cfg, pca=pca, seed=seed, cv_labels=cv_labels)

    monkeypatch.setattr(v12.rb, "fit_lr", spy)
    v12.null_draw(1, plan, config)
    assert len(calls) == config.cv.n_splits
    for (y, strata, n), (_, X_train, X_test, y_train, _) in zip(calls, plan):
        assert n == len(X_train) == len(y_train)
        assert sorted(y) == sorted(y_train)
        assert np.array_equal(strata, y_train)
        assert not set(X_train.index) & set(X_test.index)


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "predictions.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "references.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v12.txt").is_file()
    assert (final / "fig_v12_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))
    for fold in range(config.cv.n_splits):
        assert (root / "models" / "adapt_v12" / f"fold{fold}.pt").is_file()


def test_permutation_paired_and_report_content(run_root):
    root, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "lr_v12/concat" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    paired = pd.read_csv(_out(root) / "paired.csv").iloc[0]
    assert paired["reference"] == "lr_embeddings/concat"
    assert np.isfinite(paired["delta_macro_f1"])
    text = (root / "results" / "final" / "EXPLORATORY_v12.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 15)")
    assert "HEADLINE" in text and "lr_embeddings/concat" in text
    assert "majority baseline" in text and "NT-Xent loss" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v12.step_snapshot(config)
    mp.setattr(config.adapt_v12, "epochs", 2)
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v12.step_evaluate(config)
    finally:
        mp.setattr(config.adapt_v12, "epochs", 1)
    mp.setattr(config.adapt_v12, "permutation_chunk", 2)  # execution only
    try:
        v12._start(config)
    finally:
        mp.setattr(config.adapt_v12, "permutation_chunk", 3)


def test_adapt_resumes_without_retraining(run_root):
    before = adapt.checkpoint_path(0, config).stat().st_mtime_ns
    assert v12.step_adapt(config, folds=["0"]) == [0]
    assert adapt.checkpoint_path(0, config).stat().st_mtime_ns == before


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_adapt_v12.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_adapt_v12", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/project-thread-2mfwlx" in code and "run_v12" in code
