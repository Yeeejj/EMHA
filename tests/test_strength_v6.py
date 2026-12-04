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
