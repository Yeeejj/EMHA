"""Tests for the v6 label-strength subset (splits.label_pct, the strength60
analysis set) and src.training.run_strength_v6 on a tiny synthetic root."""

import pandas as pd
import pytest

from src.training import run_strength_v6 as v6
from src.training.splits import ANALYSES, analysis_ids, label_pct, load_folds
from src.utils.config import config
from src.utils.synthetic import make_synthetic_root

SMALL_CANVAS = {"drawing": (32, 48), "word": (48, 32), "cursive": (64, 32)}
STRENGTH = config.strength_v6.analysis


def _labels(rows):
    return pd.DataFrame(rows, columns=["participant_id", "total_score", "label"])


def test_label_pct_matches_the_tabulation_sheet():
    # values checked against the sheet's label_pct column (P001, P002, P003,
    # P010, P089, P335, P400)
    labels = _labels(
        [
            ("001", 69, "SAD"),
            ("002", 76, "HAPPY"),
            ("003", 61, "SAD"),
            ("010", 82, "HAPPY"),
            ("089", 72, "HAPPY"),
            ("335", 119, "HAPPY"),
            ("400", 37, "SAD"),
        ]
    )
    pct = label_pct(labels).round(4)
    assert pct.to_dict() == {
        "001": 0.5312,
        "002": 0.5417,
        "003": 0.6146,
        "010": 0.6042,
        "089": 0.5,
        "335": 0.9896,
        "400": 0.8646,
    }


def test_label_pct_needs_the_score_column():
    with pytest.raises(ValueError, match="total_score"):
        label_pct(pd.DataFrame({"participant_id": ["001"], "label": ["SAD"]}))


def test_strength_analysis_keeps_only_strong_qc_passed(tmp_path, monkeypatch):
    assert STRENGTH in ANALYSES
    root = make_synthetic_root(tmp_path / "root", n_participants=80)
    labels = pd.read_csv(
        root / "metadata" / "labels.csv", dtype={"participant_id": str}
    )
    parts = pd.read_csv(root / "metadata" / "participants.csv", dtype=str)
    parts.loc[parts.index[:3], "status"] = "excluded"
    ids = analysis_ids(labels, parts, STRENGTH)
    full = analysis_ids(labels, parts, "full")
    pct = label_pct(labels)
    assert ids and set(ids) < set(full)
    assert all(pct[p] >= config.strength_v6.min_label_pct for p in ids)
    weak = [p for p in full if pct[p] < config.strength_v6.min_label_pct]
    assert weak and not set(weak) & set(ids)
    assert not set(parts.loc[parts.index[:3], "participant_id"]) & set(ids)


@pytest.fixture(scope="module")
def v6_root(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config.preprocessing, "canvas_size", SMALL_CANVAS)
        mp.setattr(config.training, "epochs", 1)
        mp.setattr(config.training, "batch_size", 32)
        mp.setattr(config.data, "num_workers", 0)
        mp.setattr(config.cnn, "use_pretrained", False)
        mp.setattr(config.hmm, "n_restarts", 1)
        mp.setattr(config.hmm, "n_iter", 20)
        mp.setattr(config.hybrid, "n_states_grid", (2,))
        mp.setattr(config.hybrid, "pca_grid", (4, 8))
        mp.setattr(config.hybrid, "topology_grid", ("ergodic", "left_right"))
        mp.setattr(config.hybrid, "selection_restarts", 1)
        mp.setattr(config.strength_v6, "n_bootstrap", 50)
        root = make_synthetic_root(
            tmp_path_factory.mktemp("v6") / "root", n_participants=80, images=True
        )
        mp.setattr(config.paths, "data_root", root)
        mp.setattr(config.paths, "output_root", root)
        mp.setattr(config.labeling, "output_csv", None)
        v6.run("all", device="cpu", strict=False)
        yield root


def test_preflight_strict_stops_on_count_mismatch(v6_root):
    with pytest.raises(ValueError, match="differ from the sheet"):
        v6.preflight(strict=True)


def test_v6_trains_only_on_the_subset_and_keeps_v1_folds(v6_root):
    subset = pd.read_csv(
        v6_root / "results" / "strength_v6" / "subset.csv",
        dtype={"participant_id": str},
    )
    wanted = set(subset["participant_id"])
    assert (subset["label_pct"] >= config.strength_v6.min_label_pct).all()
    folds = load_folds(config).set_index("participant_id")
    for kind in ("cnn", "hybrid"):
        preds = pd.read_csv(
            v6_root / "results" / kind / STRENGTH / "predictions.csv",
            dtype={"participant_id": str},
        )
        assert set(preds["participant_id"]) == wanted
        assert (preds["analysis"] == STRENGTH).all()
        # every respondent is tested in its v1 outer fold
        got = preds.drop_duplicates("participant_id").set_index("participant_id")
        assert (got["fold"] == folds.loc[got.index, "outer_fold"]).all()
    hybrid = pd.read_csv(
        v6_root / "results" / "hybrid" / STRENGTH / "predictions.csv", dtype=str
    )
    assert {"word", "cursive", "drawing", "fused"} <= set(hybrid["feature_set"])


def test_v6_report_has_headline_and_baseline(v6_root):
    out = v6_root / "results" / "strength_v6"
    table = pd.read_csv(out / "metrics.csv")
    head = table[
        (table["model"] == "cnn_hmm_fused") & (table["feature_set"] == "fused")
    ]
    assert len(head) == 1
    row = head.iloc[0]
    assert row["accuracy_lo"] <= row["accuracy"] <= row["accuracy_hi"]
    assert 0.5 <= row["majority_baseline"] <= 1.0
    text = (out / config.strength_v6.report_name).read_text()
    assert "HEADLINE" in text and "cnn_hmm_fused/fused" in text
    assert "majority baseline" in text


def test_v6_leaves_v1_outputs_alone(v6_root):
    for kind in ("cnn", "hybrid"):
        assert not (v6_root / "results" / kind / "primary").exists()


# --- Deviation 14: permutation test of the v6 headline ---------------------

N_TEST_DRAWS = 2


def _usable_seed() -> int:
    """First seed whose shuffles keep both classes in every inner-val set.

    The synthetic strength60 set is tiny, so a shuffle can leave an inner
    validation set with one class, which Platt calibration rejects. On the
    real set (~20 inner-val participants, ~36% SAD) that is ~1e-4 per
    fold. Checked from labels only; nothing is trained here.
    """
    from src.training.splits import inner_split

    ctx = v6.perm_mod._context(STRENGTH, config)
    col = config.labeling.label_column
    for seed in range(1000):
        ok = True
        for perm in range(N_TEST_DRAWS):
            for fold, (train, _) in enumerate(ctx.splits):
                _, val = inner_split(
                    train,
                    ctx.labels,
                    config.cv.inner_val_fraction,
                    config.training.seed + fold,
                )
                shuffled = v6.run_cnn.shuffled_labels(
                    ctx.labels,
                    train,
                    v6.perm_mod.permutation_seed(seed, perm, fold),
                ).set_index("participant_id")[col]
                ok &= shuffled.loc[val].nunique() == 2
        if ok:
            return seed
    raise RuntimeError("no usable permutation seed for the synthetic fixture")


@pytest.fixture(scope="module")
def perm_seed(v6_root):
    return _usable_seed()


@pytest.fixture(scope="module")
def v6_perm(v6_root, perm_seed):
    """Draw 0 cached alone first (--draws), then the full test."""
    assert (
        v6.permutation_test(n=N_TEST_DRAWS, seed=perm_seed, device="cpu", draws="0-0")
        is None
    )
    out = v6.perm_dir(perm_seed)
    first = sorted(p.name for p in out.glob("perm_*.csv"))
    result = v6.permutation_test(n=N_TEST_DRAWS, seed=perm_seed, device="cpu")
    return first, result


def test_draws_range_caches_only_that_range(v6_perm):
    first, _ = v6_perm
    assert first == ["perm_0000.csv"]


def test_permutation_outputs_and_p_value(v6_root, v6_perm):
    _, result = v6_perm
    out = v6_root / "results" / "strength_v6"
    stem = "permutation_cnn_hmm_fused_strength60"
    for suffix in (".json", ".png", "_null.npy"):
        assert (out / f"{stem}{suffix}").is_file()
    allowed = {k / (N_TEST_DRAWS + 1) for k in range(1, N_TEST_DRAWS + 2)}
    assert min(abs(result["p_macro_f1"] - a) for a in allowed) < 1e-12
    assert min(abs(result["p_accuracy"] - a) for a in allowed) < 1e-12
    assert result["n"] == N_TEST_DRAWS and result["deviation"].startswith(
        "Deviation 14"
    )
    table = pd.read_csv(out / "metrics.csv")
    head = table[
        (table["model"] == "cnn_hmm_fused") & (table["feature_set"] == "fused")
    ]
    assert result["observed_macro_f1"] == pytest.approx(head.iloc[0]["macro_f1"])
    assert result["majority_baseline"] == pytest.approx(
        head.iloc[0]["majority_baseline"]
    )
    assert "EXPLORATORY" in result["summary"]


def test_draws_score_true_labels_on_the_observed_participants(
    v6_root, v6_perm, perm_seed
):
    labels = pd.read_csv(
        v6_root / "metadata" / "labels.csv", dtype={"participant_id": str}
    ).set_index("participant_id")[config.labeling.label_column]
    observed = pd.read_csv(
        v6_root / "results" / "hybrid" / STRENGTH / "predictions.csv",
        dtype={"participant_id": str},
    )
    folds = load_folds(config).set_index("participant_id")
    for path in sorted(v6.perm_dir(perm_seed).glob("perm_*.csv")):
        draw = pd.read_csv(path, dtype={"participant_id": str})
        fused = draw[
            (draw["model"] == "cnn_hmm_fused") & (draw["feature_set"] == "fused")
        ]
        assert set(fused["participant_id"]) == set(observed["participant_id"])
        assert (fused["label"].to_numpy() == labels.loc[fused["participant_id"]]).all()
        assert (
            fused["fold"].to_numpy() == folds.loc[fused["participant_id"], "outer_fold"]
        ).all()
        # the drawing family is not retrained: it never enters the headline
        assert set(draw["feature_set"]) == {"word", "cursive", "fused"}


def test_shuffle_permutes_only_outer_train_labels(v6_root):
    ctx = v6.perm_mod._context(STRENGTH, config)
    col = config.labeling.label_column
    for fold, (train, test) in enumerate(ctx.splits):
        seed = v6.perm_mod.permutation_seed(config.training.seed, 0, fold)
        shuffled = v6.run_cnn.shuffled_labels(ctx.labels, train, seed)
        before = ctx.labels.set_index("participant_id")[col]
        after = shuffled.set_index("participant_id")[col]
        assert (before.loc[test] == after.loc[test]).all()
        assert sorted(before.loc[train]) == sorted(after.loc[train])


def test_permutation_resume_refuses_changed_settings(v6_perm, perm_seed, monkeypatch):
    monkeypatch.setattr(config.hmm, "n_iter", config.hmm.n_iter + 1)
    with pytest.raises(RuntimeError, match="different settings"):
        v6.permutation_test(n=N_TEST_DRAWS, seed=perm_seed, device="cpu")


def test_permutation_leaves_other_outputs_alone(v6_root, v6_perm):
    for kind in ("cnn", "hybrid"):
        assert not (v6_root / "results" / kind / "primary").exists()
    assert not list((v6_root / "models").glob("tmp*"))
    assert not (v6_root / "results" / "final").exists()


def test_draws_flag_needs_the_permutation_step(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["run_strength_v6", "--step", "report", "--draws", "0-1"]
    )
    with pytest.raises(SystemExit):
        v6.main()


def test_permutation_is_not_part_of_all():
    assert v6.PERMUTATION not in v6.STEPS


def test_stopped_draw_resumes_from_saved_folds(v6_root, v6_perm, perm_seed, tmp_path):
    """A session that dies mid-draw keeps its finished (family, fold) parts,
    and the resumed draw equals the uninterrupted one."""
    ctx = v6.perm_mod._context(STRENGTH, config)
    parts = tmp_path / "parts"
    real_fit = v6.run_cnn._fit_fold
    calls = {"n": 0}
    stop_after = 3

    def dying_fit(*args, **kwargs):
        if calls["n"] == stop_after:
            raise KeyboardInterrupt("session lost")
        calls["n"] += 1
        return real_fit(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v6.run_cnn, "_fit_fold", dying_fit)
        with pytest.raises(KeyboardInterrupt):
            v6.null_draw(ctx, 0, perm_seed, "cpu", config, parts)
    saved = sorted(p.name for p in parts.glob("*.csv"))
    assert len(saved) == stop_after
    assert not list(parts.glob("*.tmp"))

    calls["n"] = 0
    with pytest.MonkeyPatch.context() as mp:

        def counting_fit(*args, **kwargs):
            calls["n"] += 1
            return real_fit(*args, **kwargs)

        mp.setattr(v6.run_cnn, "_fit_fold", counting_fit)
        resumed = v6.null_draw(ctx, 0, perm_seed, "cpu", config, parts)
    n_parts = config.cv.n_splits * len(config.hybrid.families)
    assert calls["n"] == n_parts - stop_after
    assert len(list(parts.glob("*.csv"))) == n_parts

    cached = pd.read_csv(
        v6.perm_dir(perm_seed) / "perm_0000.csv", dtype={"participant_id": str}
    )
    keys = ["model", "feature_set", "fold", "participant_id"]
    a = resumed.sort_values(keys).reset_index(drop=True)
    b = cached.sort_values(keys).reset_index(drop=True)
    assert (a[keys].astype(str).to_numpy() == b[keys].astype(str).to_numpy()).all()
    assert a["prob_sad"].to_numpy() == pytest.approx(b["prob_sad"].to_numpy())
    assert (a["pred"].to_numpy() == b["pred"].to_numpy()).all()


def test_finished_draws_keep_their_parts(v6_perm, perm_seed):
    for perm in range(N_TEST_DRAWS):
        parts = v6.parts_dir(perm_seed, perm)
        n_parts = config.cv.n_splits * len(config.hybrid.families)
        assert len(list(parts.glob("*_fold*.csv"))) == n_parts
