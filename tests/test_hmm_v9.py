"""Tests for v9 (two-level CNN-HMM, exploratory, Deviation 11).
Synthetic data only."""

import itertools
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.analysis import run_v9 as v9
from src.data.crop_manifest import ALL_CELLS, CURSIVE_CELLS, WORD_CELLS
from src.features import columns_v9
from src.models import hmm_v9
from src.training import run_baselines
from src.training import run_signal_v5 as v5
from src.training.splits import assert_no_leakage
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

N_PARTICIPANTS = 50
N_DRAWS = 4
FAST = {
    ("baselines", "C_grid"): (1.0,),
    ("baselines", "inner_cv"): 2,
    ("hmm_v9", "n_restarts"): 2,
    ("hmm_v9", "n_iter"): 25,
    ("hmm_v9", "column_weights"): None,
    ("hmm_v9", "n_permutations"): N_DRAWS,
    ("hmm_v9", "permutation_chunk"): 3,
    ("hmm_v9", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
CANVAS = {"drawing": (32, 32), "word": (64, 32), "cursive": (80, 32)}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def test_forward_backward_matches_brute_force():
    rng = np.random.default_rng(1)
    K, T = 2, 4
    start = np.array([0.7, 0.3])
    trans = np.array([[0.8, 0.2], [0.4, 0.6]])
    log_b = rng.normal(size=(T, K))
    gamma = np.zeros((T, K))
    xi = np.zeros((T - 1, K, K))
    total = 0.0
    for path in itertools.product(range(K), repeat=T):
        p = start[path[0]] * np.exp(log_b[0, path[0]])
        for t in range(1, T):
            p *= trans[path[t - 1], path[t]] * np.exp(log_b[t, path[t]])
        total += p
        for t in range(T):
            gamma[t, path[t]] += p
        for t in range(T - 1):
            xi[t, path[t], path[t + 1]] += p
    g, x, ll = hmm_v9.forward_backward(np.log(start), np.log(trans), log_b)
    assert ll == pytest.approx(np.log(total))
    assert np.allclose(g, gamma / total)
    assert np.allclose(x, xi / total)


def test_forward_backward_keeps_left_right_zeros():
    start = np.array([1.0, 0.0, 0.0])
    trans = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
    log_b = np.random.default_rng(0).normal(size=(6, 3))
    with np.errstate(divide="ignore"):
        g, x, _ = hmm_v9.forward_backward(np.log(start), np.log(trans), log_b)
    assert np.allclose(g.sum(axis=1), 1.0) and g[0, 0] == pytest.approx(1.0)
    assert np.all(x[:, 1, 0] == 0) and np.all(x[:, 0, 2] == 0)


def _seqs(n, rng, dim=20, length=24, offset=None):
    base = rng.normal(size=(n, length, dim))
    if offset is not None:
        base += offset
    return [s for s in base]


def _shared():
    hc = replace(hmm_v9.hmm_config(), n_restarts=2, n_iter=25)
    return hmm_v9.SharedHMM(hc, seed=3)


def test_shared_hmm_has_75_fixed_columns_and_is_deterministic():
    rng = np.random.default_rng(0)
    steps = np.repeat(np.arange(4), 6)[:, None] * 1.5
    seqs = _seqs(30, rng, offset=steps)
    a = _shared().fit(seqs)
    b = _shared().fit(seqs)
    assert len(a.columns) == 75 and a.columns[:4] == [
        f"occupancy_s{k}" for k in range(4)
    ]
    assert a.columns[8:11] == ["move_s0_s1", "move_s1_s2", "move_s2_s3"]
    assert a.columns[-1] == "mean_s3_pc15"
    fa, fb = a.features(seqs), b.features(seqs)
    assert fa.shape == (30, 75) and np.array_equal(fa, fb)
    occ, stay, move = fa[:, :4], fa[:, 4:8], fa[:, 8:11]
    assert np.allclose(occ.sum(axis=1), 1.0)
    assert np.allclose(stay.sum(axis=1) + move.sum(axis=1), 1.0)
    z = a._transform(seqs[:1])[0]
    assert np.allclose(a.model.predict_proba(z).mean(axis=0), fa[0, :4])


def test_shared_hmm_fit_takes_no_labels():
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError):
        _shared().fit(_seqs(10, rng), np.zeros(10))


def test_cell_stats_and_residualize():
    rng = np.random.default_rng(2)
    seqs = [
        rng.normal(size=(3, 5)) + np.array([[0.0], [5.0], [-5.0]]) for _ in range(40)
    ]
    cells = [("A", "B", "C")] * 40
    stats = hmm_v9.cell_stats(seqs, cells)
    assert set(stats) == {"A", "B", "C"}
    assert stats["B"][0].mean() == pytest.approx(5.0, abs=0.3)
    res = np.stack(hmm_v9.residualize(seqs, cells, stats))
    assert np.allclose(res.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(res.std(axis=0), 1.0)
    crops = [rng.normal(size=(4, 5)) + (3.0 if i % 2 else 0.0) for i in range(20)]
    names = ["W1_RH" if i % 2 else "W1_LH" for i in range(20)]
    st = hmm_v9.cell_stats(crops, names)
    assert st["W1_RH"][0].mean() == pytest.approx(3.0, abs=0.4)
    with pytest.raises(ValueError, match="no training statistics"):
        hmm_v9.residualize(crops, ["CS9"] * 20, st)


def test_content_share_tracks_cell_offsets():
    rng = np.random.default_rng(3)
    offsets = np.array([[0.0], [10.0], [-10.0]])
    cells = [("A", "B", "C")] * 50
    big = [rng.normal(size=(3, 6)) + offsets for _ in range(50)]
    noise = [rng.normal(size=(3, 6)) for _ in range(50)]
    assert hmm_v9.content_share(big, cells) > 0.95
    assert hmm_v9.content_share(noise, cells) < 0.1


def test_respondent_means_average_each_respondents_crops():
    feats = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
    out = hmm_v9.respondent_means(feats, ["001", "001", "002"], ["a", "b"])
    assert out.loc["001"].tolist() == [2.0, 3.0]
    assert out.loc["002"].tolist() == [10.0, 10.0]


def _across_data(n, rng, signal, dim=20):
    """across sequences with a SAD shift on every third task (a respondent
    effect on 8 of 24 tasks) under a large per-cell content offset."""
    content = rng.normal(scale=4.0, size=(24, dim))
    sad = np.arange(n) % 2 == 1
    data = {}
    for i in range(n):
        seq = content + rng.normal(size=(24, dim))
        if signal and sad[i]:
            seq[0:24:3, :4] += 1.5
        data[f"{i:03d}"] = seq
    return {"across": data}, sad


@pytest.mark.parametrize("signal", [True, False])
def test_residual_shared_hmm_finds_a_planted_signal_and_not_noise(monkeypatch, signal):
    monkeypatch.setattr(config.hmm_v9, "n_restarts", 2)
    monkeypatch.setattr(config.hmm_v9, "n_iter", 25)
    monkeypatch.setattr(config.baselines, "C_grid", (0.1, 1.0))
    rng = np.random.default_rng(7)
    n = 240
    data, sad = _across_data(n, rng, signal)
    ids = list(data["across"])
    train, test = ids[:160], ids[160:]
    feats = v9.compute_features("across", "res", 0, train, test, data, config)
    y = sad[:160].astype(int)
    pipe = v9.lr_fit(feats["X_train"], y, 0, config)
    auc = roc_auc_score(sad[160:], v9.prob_sad(pipe, feats["X_test"]))
    if signal:
        assert auc > 0.8
    else:
        assert 0.3 < auc < 0.7


def test_train_features_ignore_test_respondents_frames():
    rng = np.random.default_rng(4)
    data, _ = _across_data(40, rng, signal=False)
    ids = list(data["across"])
    train, test = ids[:30], ids[30:]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config.hmm_v9, "n_restarts", 1)
        mp.setattr(config.hmm_v9, "n_iter", 15)
        a = v9.compute_features("across", "res", 0, train, test, data, config)
        for p in test:
            data["across"][p] = data["across"][p] + 50.0
        b = v9.compute_features("across", "res", 0, train, test, data, config)
    assert np.array_equal(a["X_train"].to_numpy(), b["X_train"].to_numpy())
    assert not np.array_equal(a["X_test"].to_numpy(), b["X_test"].to_numpy())


def test_combine_is_the_fixed_two_level_mean():
    p = {"word": np.array([0.2]), "cursive": np.array([0.6]), "across": np.array([0.9])}
    out = v9.combine(p)
    assert out["within"][0] == pytest.approx(0.4)
    assert out["combined"][0] == pytest.approx(0.65)


def test_column_backbone_is_frozen_and_uses_no_checkpoint(monkeypatch):
    monkeypatch.setattr(config.hmm_v9, "column_weights", None)
    c = columns_v9.cnn_config(config)
    assert c.seq_layer == "layer3" and c.use_pretrained is False
    monkeypatch.setattr(config.hmm_v9, "column_weights", "IMAGENET1K_V1")
    c = columns_v9.cnn_config(config)
    assert c.use_pretrained is True and c.weights == "IMAGENET1K_V1"
    assert not hasattr(columns_v9, "load_cnn")


# ---------------------------------------------------------------- end to end


def _write_references(root):
    base = pd.read_csv(
        root / "results" / "baselines" / "primary" / "predictions.csv",
        dtype={"participant_id": str},
    )
    rows = base[(base["model"] == "lr_handcrafted") & (base["feature_set"] == "all")]
    for source, model, fs in (
        ("hybrid", "cnn_hmm_fused", "fused"),
        ("hybrid_v2", "cnn_hmm_v2", "task_order"),
    ):
        path = root / "results" / source / "primary" / "predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.assign(model=model, feature_set=fs).to_csv(path, index=False)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic root with processed images -> v1/v2 stand-ins -> every v9 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        mp.setattr(config.preprocessing, "canvas_size", dict(CANVAS))
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v9") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
            images=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        run_baselines.run("primary")
        _write_references(root)
        v9.step_snapshot(config)
        v9.step_columns(config, device="cpu")
        summary = v9.preflight(config)
        v9.step_fit(config)
        v9.step_evaluate(config)
        v9.step_permutation(config)
        v9.step_report(config)
        diff = v9.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "hmm_v9" / "primary"


def test_column_caches_hold_every_writing_crop(run_root):
    root, summary, _, _ = run_root
    for family, cells, width in (
        ("word", WORD_CELLS, CANVAS["word"][0]),
        ("cursive", CURSIVE_CELLS, CANVAS["cursive"][0]),
    ):
        with np.load(root / "results" / "embeddings_v9" / f"columns_{family}.npz") as z:
            assert len(z["lengths"]) == N_PARTICIPANTS * len(cells)
            assert set(z["lengths"]) == {width // 16}
            assert z["frames"].shape == (z["lengths"].sum(), 256)
            assert set(z["cell"]) == set(cells)
            assert str(z["weights"]) == "None"
    seq = summary["sequences"]
    assert seq["across"]["length_min"] == len(ALL_CELLS)
    assert seq["across"]["frame_dim"] == 512 and seq["word"]["frame_dim"] == 256
    assert summary["references"]


def test_column_cache_rerun_skips_and_refuses_a_change(run_root):
    root, _, _, _ = run_root
    path = root / "results" / "embeddings_v9" / "columns_word.npz"
    before = path.stat().st_mtime_ns
    columns_v9.run(device="cpu", cfg=config)
    assert path.stat().st_mtime_ns == before
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.hmm_v9, "column_weights", "IMAGENET1K_V1")
        with pytest.raises(RuntimeError, match="computed once"):
            columns_v9.run(device="cpu", cfg=config)


def test_predictions_cover_4_rows_and_the_primary_folds(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    rows = set(map(tuple, preds[["model", "feature_set"]].drop_duplicates().to_numpy()))
    assert rows == set(v9.v9_rows(config))
    assert not preds["in_middle_band"].any()
    ctx = v5.context(config)
    fold_of = ctx.folds.set_index("participant_id")["outer_fold"]
    for _, part in preds.groupby("feature_set"):
        assert sorted(part["participant_id"]) == sorted(ctx.primary)
        assert (
            part["fold"].to_numpy() == fold_of.loc[part["participant_id"]].to_numpy()
        ).all()
    for fold in range(config.cv.n_splits):
        train, test = v9.fold_sets(fold, ctx)
        assert_no_leakage(train, test)


def test_rows_are_the_pre_declared_combinations_of_parts(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv").set_index(
        ["feature_set", "participant_id"]
    )["prob_sad"]
    parts = _read(_out(root) / "parts.csv")
    wide = parts.pivot_table(
        index="participant_id", columns=["variant", "part"], values="prob_sad"
    )
    for variant, suffix in (("res", ""), ("raw", "_raw")):
        within = 0.5 * (wide[(variant, "word")] + wide[(variant, "cursive")])
        combined = 0.5 * (within + wide[(variant, "across")])
        got = preds.loc[f"combined{suffix}"].loc[combined.index]
        assert np.allclose(got, combined)
    assert np.allclose(preds.loc["across"].loc[wide.index], wide[("res", "across")])
    within = 0.5 * (wide[("res", "word")] + wide[("res", "cursive")])
    assert np.allclose(preds.loc["within"].loc[within.index], within)


def test_feature_caches_are_label_free_and_cover_both_variants(run_root):
    root, _, _, _ = run_root
    feats = _out(root) / "features"
    for part, variant, fold in itertools.product(
        v9.PARTS, v9.VARIANTS, range(config.cv.n_splits)
    ):
        path = feats / f"{part}_{variant}_fold{fold}.npz"
        with np.load(path) as z:
            assert z["X_train"].shape[1] == 75
            assert "label" not in " ".join(z.files)
            assert not set(z["train_ids"]) & set(z["test_ids"])
        log = json.loads(path.with_suffix(".json").read_text())
        assert set(log["restart_log"]) == {"ALL"}


def test_fit_uses_no_outer_test_labels(run_root):
    ctx = v5.context(config)
    data = v9.load_data(ctx.primary, config)
    before, _, test = v9.fold_probs(0, ctx, data, config)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[test, col] = labels.loc[test, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    after, _, _ = v9.fold_probs(0, flipped, data, config)
    for variant in v9.VARIANTS:
        for part in v9.PARTS:
            assert np.array_equal(before[variant][part], after[variant][part])


def test_permutation_shuffles_only_training_labels(run_root, monkeypatch):
    ctx = v5.context(config)
    plan = v9._plan(ctx, config)
    a = v9.null_draw(0, plan, config)
    assert a == v9.null_draw(0, plan, config) and len(a) == 2
    assert all(0.0 <= v <= 1.0 for v in a)
    calls = []
    real = v9.lr_fit

    def spy(X, y, fold, cfg=config, y_true=None):
        calls.append((fold, X.index.tolist(), np.asarray(y).copy(), y_true))
        return real(X, y, fold, cfg, y_true=y_true)

    monkeypatch.setattr(v9, "lr_fit", spy)
    v9.null_draw(1, plan, config)
    assert len(calls) == 3 * config.cv.n_splits
    for fold, feats, y_train, y_test in plan:
        mine = [c for c in calls if c[0] == fold]
        train_ids = feats["across"]["X_train"].index.tolist()
        shuffled = mine[0][2]
        assert all(np.array_equal(c[2], shuffled) for c in mine)  # same for 3 parts
        assert all(c[1] == train_ids for c in mine)  # only training rows are fit
        assert sorted(shuffled) == sorted(y_train)  # a permutation of train labels
        assert all(np.array_equal(c[3], y_train) for c in mine)  # strata = truth
        test_ids = set(feats["across"]["X_test"].index)
        assert not test_ids & set(train_ids)


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "predictions.csv",
        "parts.csv",
        "content_share.csv",
        "coefficients.csv",
        "metrics.csv",
        "references.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    assert np.load(out / "permutation" / "headline.npy").shape == (N_DRAWS, 2)
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v9.txt").is_file()
    assert (final / "fig_v9_rows.png").is_file()
    assert not diff["changed"] and not diff["missing"]
    assert not diff["new_outside_allowed"] and diff["new_allowed"]


def test_metrics_paired_and_report_content(run_root):
    root, _, _, _ = run_root
    out = _out(root)
    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) == 4 and set(metrics["model"]) == {"cnn_hmm_v9"}
    refs = pd.read_csv(out / "references.csv")
    assert {"cnn_hmm_fused", "cnn_hmm_v2", "lr_embeddings"} <= set(refs["model"])
    paired = pd.read_csv(out / "paired.csv")
    assert list(paired["role"]) == ["headline"] * 3 + ["descriptive"] * 2
    assert paired["delta_macro_f1"].notna().all()
    perm = pd.read_csv(out / "permutation.csv")
    assert len(perm) == 1 and 0 < perm.loc[0, "p_macro_f1"] <= 1
    shares = pd.read_csv(out / "content_share.csv")
    assert len(shares) == 3 * config.cv.n_splits
    assert shares["content_share"].between(0, 1).all()
    coefs = pd.read_csv(out / "coefficients.csv")
    assert set(coefs["group"]) == set(v9.FEATURE_GROUPS)
    text = (root / "results" / "final" / "EXPLORATORY_v9.txt").read_text()
    assert text.splitlines()[1].startswith("EXPLORATORY, POST HOC (Deviation 11)")
    assert "Pre-declared headline: cnn_hmm_v9/combined" in text
    assert "v2 cnn_hmm_v2/task_order" in text and "majority" in text
    assert "D1 content share" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.hmm_v9, "n_states", 3)
        with pytest.raises(RuntimeError, match="different settings"):
            v9.step_fit(config)
    with pytest.raises(RuntimeError, match="never overwritten"):
        v9.step_snapshot(config)


def test_execution_settings_do_not_block_a_resume(run_root):
    with pytest.MonkeyPatch.context() as inner:
        inner.setattr(config.hmm_v9, "permutation_chunk", 2)
        inner.setattr(config.hmm_v9, "column_batch_size", 7)
        v9.step_evaluate(config)


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.hmm_v9, "headline", "nope")
    with pytest.raises(ValueError, match="headline"):
        v9.check_config(config)


def test_notebook_uses_no_undefined_names():
    """The cells run top to bottom in one namespace: pyflakes on their
    concatenation must find no undefined name (e.g. a leftover v7 FORCE)."""
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_hmm_v9.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_hmm_v9", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()


def test_compare_lists_other_runs_but_still_fails_on_anything_else(run_root):
    root, _, _, _ = run_root
    v8_dir = root / "results" / "stacking_v8" / "primary" / "permutation"
    v8_dir.mkdir(parents=True)
    (v8_dir / "draws_00180.npy").write_bytes(b"v8 chunk")
    try:
        diff = v9.step_compare(config)
        chunk = "results/stacking_v8/primary/permutation/draws_00180.npy"
        assert diff["other_runs"] == [f"new_outside_allowed: {chunk}"]
        assert not diff["new_outside_allowed"] and not diff["changed"]
        stray = root / "results" / "baselines" / "primary" / "stray.csv"
        stray.write_text("x")
        try:
            with pytest.raises(RuntimeError, match="compare FAILED"):
                v9.step_compare(config)
        finally:
            stray.unlink()
        preds = root / "results" / "baselines" / "primary" / "predictions.csv"
        original = preds.read_bytes()
        preds.write_bytes(original + b"\n")
        try:
            with pytest.raises(RuntimeError, match="compare FAILED"):
                v9.step_compare(config)
        finally:
            preds.write_bytes(original)
    finally:
        (v8_dir / "draws_00180.npy").unlink()
    assert not v9.step_compare(config)["other_runs"]


def test_other_runs_setting_must_be_a_narrow_folder(monkeypatch):
    monkeypatch.setattr(config.hmm_v9, "compare_other_runs", ("results/",))
    with pytest.raises(ValueError, match="compare_other_runs"):
        v9.check_config(config)
