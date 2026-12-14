"""Tests for v11 (extreme groups with the two-level CNN-HMM, exploratory,
Deviation 13). Synthetic data only."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import run_v11 as v11
from src.features import columns_v9
from src.training import run_baselines
from src.training import run_signal_v5 as v5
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
    ("hmm_v9", "n_bootstrap"): 50,
    ("extreme_v11", "n_permutations"): N_DRAWS,
    ("extreme_v11", "permutation_chunk"): 3,
    ("extreme_v11", "n_bootstrap"): 50,
    ("evaluation", "n_bootstrap"): 50,
}
CANVAS = {"drawing": (32, 32), "word": (64, 32), "cursive": (80, 32)}


def _fast(mp):
    for (section, key), value in FAST.items():
        mp.setattr(getattr(config, section), key, value)


# ---------------------------------------------------------------- units


def _ctx(scores, labels, middle, folds=None):
    ids = [f"{i + 1:03d}" for i in range(len(scores))]
    table = pd.DataFrame(
        {"total_score": scores, "label": labels}, index=pd.Index(ids, name="pid")
    )
    primary = [p for p, m in zip(ids, middle) if not m]
    if folds is None:
        folds = [i % 5 for i in range(len(ids))]
    fold_table = pd.DataFrame({"participant_id": ids, "outer_fold": folds})
    return v5.Context(table, primary, ids, fold_table)


def _toy(n=40):
    scores = np.arange(n, dtype=float)
    labels = np.where(scores < n / 2, "SAD", "HAPPY")
    middle = np.abs(scores - (n / 2 - 0.5)) < 4
    return _ctx(scores, labels, middle)


def test_extreme_groups_take_the_score_tails_only():
    ctx = _toy(40)
    low, high = v11.extreme_groups(ctx, config)
    assert len(low) == len(high) == 8  # 20% of 40 per tail
    scores = ctx.labels["total_score"]
    assert scores.loc[low].max() < scores.loc[high].min()
    assert set(scores.loc[low]) == set(range(8))
    assert set(scores.loc[high]) == set(range(32, 40))


def test_ties_at_a_boundary_are_all_included():
    scores = np.arange(40, dtype=float)
    scores[7:10] = 7.0  # the 20% boundary value is shared by three respondents
    labels = np.where(scores < 20, "SAD", "HAPPY")
    ctx = _ctx(scores, labels, np.zeros(40, dtype=bool))
    low, _ = v11.extreme_groups(ctx, config)
    assert len(low) == 10 and all(ctx.labels.loc[low, "total_score"] <= 7)


def test_a_tail_that_crosses_the_cutoff_stops_the_run():
    scores = np.arange(40, dtype=float)
    labels = np.where(scores < 5, "SAD", "HAPPY")  # low tail mixes classes
    ctx = _ctx(scores, labels, np.zeros(40, dtype=bool))
    with pytest.raises(ValueError, match="crosses the label cutoff"):
        v11.extreme_groups(ctx, config)


def test_a_middle_band_respondent_in_e_stops_the_run():
    scores = np.arange(40, dtype=float)
    labels = np.where(scores < 20, "SAD", "HAPPY")
    middle = np.zeros(40, dtype=bool)
    middle[0] = True
    ctx = _ctx(scores, labels, middle)
    with pytest.raises(ValueError, match="middle-band"):
        v11.extreme_groups(ctx, config)


def test_selection_uses_no_label_beyond_the_checks():
    """Swapping labels inside the middle of the score range leaves E unchanged."""
    ctx = _toy(40)
    before = v11.extreme_groups(ctx, config)
    labels = ctx.labels.copy()
    labels.loc["020", "label"] = (
        "SAD" if labels.loc["020", "label"] == "HAPPY" else "HAPPY"
    )
    after = v11.extreme_groups(
        v5.Context(labels, ctx.primary, ctx.full, ctx.folds), config
    )
    assert before == after


def test_folds_train_on_everyone_outside_and_test_only_e():
    ctx = _toy(40)
    low, high = v11.extreme_groups(ctx, config)
    extreme = sorted(low + high)
    seen = []
    for fold in range(5):
        train, test = v11.fold_sets(fold, ctx, extreme)
        assert set(test) <= set(extreme)
        assert not set(train) & set(test)
        in_fold = set(ctx.folds.loc[ctx.folds["outer_fold"] == fold, "participant_id"])
        assert set(train) == set(ctx.full) - in_fold
        assert set(train) & ctx.middle()  # the middle band trains
        seen += test
    assert sorted(seen) == extreme  # every extreme respondent is tested once


def test_check_config_rejects_bad_settings(monkeypatch):
    monkeypatch.setattr(config.extreme_v11, "tail_fraction", 0.6)
    with pytest.raises(ValueError, match="tail_fraction"):
        v11.check_config(config)
    monkeypatch.setattr(config.extreme_v11, "tail_fraction", 0.2)
    monkeypatch.setattr(config.extreme_v11, "headline", "word")
    with pytest.raises(ValueError, match="headline"):
        v11.check_config(config)


def test_config_is_the_pre_registered_design():
    e = config.extreme_v11
    assert e.tail_fraction == 0.20
    assert (e.model, e.headline) == ("cnn_hmm_v11", "combined")
    assert (e.lr_model, e.lr_feature_set) == ("lr_v11", "emb_concat")
    assert e.n_permutations == 1000 and e.seed == config.training.seed
    assert "extreme_v11" in config.runner.fingerprint_exclude


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """Synthetic root with processed images -> v1 baselines and v9 column
    caches -> every v11 step."""
    with pytest.MonkeyPatch.context() as mp:
        _fast(mp)
        mp.setattr(config.preprocessing, "canvas_size", dict(CANVAS))
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v11") / "root",
            n_participants=N_PARTICIPANTS,
            signal=True,
            images=True,
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        run_baselines.run("primary")
        columns_v9.run(device="cpu", cfg=config)
        v11.step_snapshot(config)
        summary = v11.preflight(config)
        v11.step_fit(config)
        v11.step_evaluate(config)
        v11.step_permutation(config)
        v11.step_report(config)
        diff = v11.step_compare(config)
        yield root, summary, diff, mp


def _read(path):
    return pd.read_csv(path, dtype={"participant_id": str})


def _out(root):
    return root / "results" / "extreme_v11" / "primary"


def test_preflight_counts_and_selection(run_root):
    root, summary, _, _ = run_root
    sel = _read(_out(root) / "selection.csv")
    assert summary["n_extreme"] == len(sel) >= 2 * round(0.2 * N_PARTICIPANTS)
    assert set(sel.loc[sel["tail"] == "low", "label"]) == {"SAD"}
    assert set(sel.loc[sel["tail"] == "high", "label"]) == {"HAPPY"}
    assert summary["n_middle_band"] > 0
    for fold in summary["folds"].values():
        assert fold["n_train_middle_band"] > 0 and fold["n_test"] > 0


def test_predictions_cover_the_four_rows_on_e_only(run_root):
    root, _, _, _ = run_root
    preds = _read(_out(root) / "predictions.csv")
    sel = _read(_out(root) / "selection.csv")
    keys = set(zip(preds["model"], preds["feature_set"]))
    assert keys == set(v11.v11_rows(config))
    for _, part in preds.groupby(["model", "feature_set"]):
        assert sorted(part["participant_id"]) == sorted(sel["participant_id"])
        fold_of = sel.set_index("participant_id")["outer_fold"]
        assert (part["fold"].to_numpy() == fold_of.loc[part["participant_id"]]).all()
    assert not preds["in_middle_band"].any()


def test_fit_uses_no_test_labels(run_root):
    ctx = v5.context(config)
    extreme = list(_read(_out(run_root[0]) / "selection.csv")["participant_id"])
    from src.analysis import run_v9 as v9

    data = v9.load_data(ctx.full, config)
    X = v11.embedding_matrix(ctx.full, config)
    before, test = v11.fold_probs(0, ctx, extreme, data, X, config)
    labels = ctx.labels.copy()
    col = config.labeling.label_column
    labels.loc[test, col] = labels.loc[test, col].map({"SAD": "HAPPY", "HAPPY": "SAD"})
    flipped = v5.Context(labels, ctx.primary, ctx.full, ctx.folds)
    after, _ = v11.fold_probs(0, flipped, extreme, data, X, config)
    for row in before:
        assert np.array_equal(before[row], after[row])


def test_permutation_shuffles_only_training_labels(run_root, monkeypatch):
    ctx = v5.context(config)
    extreme = list(_read(_out(run_root[0]) / "selection.csv")["participant_id"])
    plan = v11._plan(ctx, extreme, config)
    a = v11.null_draw(0, plan, config)
    assert a == v11.null_draw(0, plan, config) and len(a) == 2
    calls = []
    real = v11.v9.lr_fit

    def spy(X, y, fold, cfg=config, y_true=None):
        calls.append((fold, X.index.tolist(), np.asarray(y).copy(), y_true))
        return real(X, y, fold, cfg, y_true=y_true)

    monkeypatch.setattr(v11.v9, "lr_fit", spy)
    v11.null_draw(1, plan, config)
    assert len(calls) == 3 * config.cv.n_splits
    for fold, feats, y_train, _ in plan:
        mine = [c for c in calls if c[0] == fold]
        train_ids = feats["across"]["X_train"].index.tolist()
        assert all(c[1] == train_ids for c in mine)
        assert all(np.array_equal(c[2], mine[0][2]) for c in mine)
        assert sorted(mine[0][2]) == sorted(y_train)
        assert all(np.array_equal(c[3], y_train) for c in mine)
        assert not set(feats["across"]["X_test"].index) & set(train_ids)


def test_outputs_exist_and_compare_is_clean(run_root):
    root, _, diff, _ = run_root
    out = _out(root)
    for name in (
        "run_config.json",
        "selection.csv",
        "predictions.csv",
        "metrics.csv",
        "per_fold.csv",
        "confusion.csv",
        "paired.csv",
        "permutation.csv",
    ):
        assert (out / name).is_file(), name
    final = root / "results" / "final"
    assert (final / "EXPLORATORY_v11.txt").is_file()
    assert (final / "fig_v11_rows.png").is_file()
    assert not any(diff[k] for k in ("changed", "missing", "new_outside_allowed"))
    assert not (root / "results" / "hmm_v9").exists()  # v9 outputs untouched


def test_permutation_and_report_content(run_root):
    root, _, _, _ = run_root
    perm = pd.read_csv(_out(root) / "permutation.csv").iloc[0]
    assert perm["row"] == "cnn_hmm_v11/combined" and perm["n"] == N_DRAWS
    assert 0.0 < perm["p_macro_f1"] <= 1.0
    text = (root / "results" / "final" / "EXPLORATORY_v11.txt").read_text()
    assert text.startswith("EXPLORATORY, POST HOC, PRE-REGISTERED (Deviation 13)")
    assert "majority rate of E" in text and "v5 H2" in text
    assert "HEADLINE" in text and "lr_v11/emb_concat" in text
    assert "not the whole sample" in text


def test_reruns_refuse_changed_settings_and_snapshot(run_root):
    _, _, _, mp = run_root
    with pytest.raises(RuntimeError, match="already exists"):
        v11.step_snapshot(config)
    mp.setattr(config.extreme_v11, "tail_fraction", 0.25)
    try:
        with pytest.raises(RuntimeError, match="different settings"):
            v11.step_evaluate(config)
    finally:
        mp.setattr(config.extreme_v11, "tail_fraction", 0.20)
    mp.setattr(config.extreme_v11, "permutation_chunk", 2)  # execution only
    try:
        v11._start(config)
    finally:
        mp.setattr(config.extreme_v11, "permutation_chunk", 3)


def test_notebook_uses_no_undefined_names():
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    from pyflakes.api import check
    from pyflakes.reporter import Reporter

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks" / "colab_extreme_v11.ipynb").read_text())
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    code = "\n".join(
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in code.splitlines()
    )
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out):
        check(code, "colab_extreme_v11", Reporter(out, err))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    assert "claude/extreme-v11" in code and "run_v11" in code
