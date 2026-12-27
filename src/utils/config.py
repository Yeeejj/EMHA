"""
Configuration Module — INSIDE-OUT / EMHA
All hyperparameters live here in dataclasses. Modules run as python -m src.*
from the project root. See CLAUDE.md for the data layout and labeling rules.

Every filesystem path derives from Config.paths (PathsConfig), which in turn
derives everything from two roots: data_root (inputs — scans, crops, labels;
may be read-only, e.g. Kaggle's /kaggle/input) and output_root (everything
the pipeline writes — results, model checkpoints; must be writable). Override
either root with the EMHA_DATA_ROOT / EMHA_OUTPUT_ROOT environment variables
so the same code runs unchanged locally, on Colab, and on Kaggle.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PathsConfig:
    """Two roots; every other path is derived from one of them.

    data_root holds inputs: raw-3Page/raw-4Page scans and crops (read-only,
    never created or written to by this config) plus metadata/processed.
    output_root holds everything the pipeline writes: results and model
    checkpoints. Kept separate from data_root so a read-only data mount
    (e.g. Kaggle's /kaggle/input) never blocks writing outputs.
    """

    data_root: Path = field(
        default_factory=lambda: Path(os.environ.get("EMHA_DATA_ROOT", "DATASET"))
    )
    output_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("EMHA_OUTPUT_ROOT", str(_REPO_ROOT))
        )
    )

    @property
    def raw3_dir(self) -> Path:
        """Drawing-exercise scans and crops. READ-ONLY — never created here."""
        return self.data_root / "raw-3Page"

    @property
    def raw4_dir(self) -> Path:
        """Writing-exercise scans and crops. READ-ONLY — never created here."""
        return self.data_root / "raw-4Page"

    @property
    def metadata_dir(self) -> Path:
        return self.data_root / "metadata"

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"

    @property
    def results_dir(self) -> Path:
        return self.output_root / "results"

    @property
    def models_dir(self) -> Path:
        return self.output_root / "models"


@dataclass
class DataConfig:
    """Non-path dataset configuration. See Config.paths for filesystem roots."""

    label_to_index: dict = field(default_factory=lambda: {"HAPPY": 0, "SAD": 1})
    num_workers: int = 2
    image_size: Tuple[int, int] = (224, 224)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class PreprocessingConfig:
    """Model-input preprocessing (Stage D) -- see src/preprocessing/pipeline.py.

    No Otsu binarization, no deskew, no square/stretch resize in the model
    path (CLAUDE.md Accuracy Strategy) -- ink_mask_for_stats() is the only
    place Otsu may appear, and only for descriptive statistics, never the
    model-input image.

    scale_factor/canvas_size are computed from real measured crop pixel
    sizes, not the project's nominal 300 dpi (which doesn't match the
    confirmed real ~200 dpi): drawing's largest crop (675x1016) and
    cursive's (1342x174) both land near 448px on their long side; word
    (368x118, already smaller than 448) is kept at native resolution
    rather than upscaled.

    min_crop_size/blank_threshold are QC thresholds (src/data/qc.py), not
    used by pipeline.py -- kept here since qc.py already depends on them.
    """

    background_blur_ksize: int = 51
    denoise: str = "median3"
    scale_factor: dict = field(
        default_factory=lambda: {"drawing": 0.44, "word": 1.0, "cursive": 0.33}
    )
    canvas_size: dict = field(
        default_factory=lambda: {
            "drawing": (297, 448),
            "word": (368, 118),
            "cursive": (443, 58),
        }
    )
    invert: bool = True
    min_crop_size: Tuple[int, int] = (80, 80)
    blank_threshold: float = 245.0


@dataclass
class CNNConfig:
    """CNN model configuration (Stage F) -- see src/models/cnn.py.

    backbone "resnet18" (primary) or "simple" (old 4-block CNN, ablation).
    use_pretrained loads torchvision ResNet18_Weights[weights]; conv1 becomes
    1-channel by summing the RGB filters. Everything before the first of
    trainable_blocks (stem, layer1, layer2) is frozen, with its BatchNorm
    kept in eval mode. seq_layer is the block whose feature map, averaged
    over height, gives the column sequence for the HMM (layer3: 256 ch,
    stride 16). imagenet_input_norm rescales the eval-transform input
    (mean 0.5, std 0.5) to ImageNet grayscale statistics before the
    pretrained stem.
    """

    backbone: str = "resnet18"
    use_pretrained: bool = True
    weights: str = "IMAGENET1K_V1"
    trainable_blocks: Tuple[str, ...] = ("layer3", "layer4")
    seq_layer: str = "layer3"
    imagenet_input_norm: bool = True
    input_channels: int = 1
    num_features: int = 256
    num_classes: int = 2
    dropout_rate: float = 0.5


@dataclass
class HMMConfig:
    """Per-class GaussianHMM classifier (Stage F) -- see src/models/hmm.py.

    Frames are standardized (standardize) and reduced to pca_components by
    PCA, both fit on training frames only. One hmmlearn GaussianHMM per class
    is fit n_restarts times (random_state = seed + restart); the restart with
    the best training log-likelihood is kept. topology "ergodic" (all
    transitions) or "left_right" (banded: stay or move one state right; the
    zero transitions stay zero during EM). Decision score = length-normalized
    LL_sad - LL_happy + log prior ratio; Platt-calibrated on held-out scores.
    """

    n_states: int = 4
    covariance_type: str = "diag"
    n_iter: int = 200
    tol: float = 1e-3
    min_covar: float = 1e-3
    n_restarts: int = 5
    topology: str = "ergodic"
    pca_components: int = 16
    standardize: bool = True


@dataclass
class HybridConfig:
    """CNN-HMM (titled method, Stage F) -- see src/training/run_hybrid.py.

    Per family and outer fold, the HMM setting (n_states x pca x topology)
    is chosen by inner-validation participant macro-F1 with
    selection_restarts restarts per class (decided with the thesis author
    2026-10-05), then the winner is refit on inner-train with
    HMMConfig.n_restarts and Platt-calibrated on inner-validation.
    families enter the fused prediction; secondary_family is only run with
    --include-drawing and is reported separately.
    """

    n_states_grid: Tuple[int, ...] = (2, 3, 4, 6)
    pca_grid: Tuple[int, ...] = (8, 16, 32)
    topology_grid: Tuple[str, ...] = ("ergodic", "left_right")
    selection_restarts: int = 2
    families: Tuple[str, ...] = ("word", "cursive")
    secondary_family: str = "drawing"
    output_subdir: str = "hybrid"
    model_subdir: str = "hmm"


@dataclass
class HybridV2Config:
    """CNN-HMM v2 (task order), EXPLORATORY and post hoc -- see
    src/training/run_hybrid_v2.py and EVALUATION_PROTOCOL.md section 9,
    Deviation 5. Never part of the primary claim, the ensemble, or a v1 output.

    One sequence of 24 frozen ResNet18 embeddings (embedding_prefix caches)
    per participant, in form order. The HMM setting is chosen from these
    grids by run_hybrid's rule (HybridConfig.selection_restarts, inner-
    validation participant macro-F1) and refit with HMMConfig.n_restarts.
    paired_references get paired macro-F1 differences; n_permutations full
    v2 refits form the null. Listed in RunnerConfig.fingerprint_exclude: v2
    changes no v1 result, so the full run's resume markers stay valid.
    """

    embedding_prefix: str = "resnet18"
    n_states_grid: Tuple[int, ...] = (2, 3, 4)
    pca_grid: Tuple[int, ...] = (8, 16, 32)
    topology_grid: Tuple[str, ...] = ("ergodic", "left_right")
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("lr_handcrafted", "all"),
        ("lr_embeddings", "concat"),
        ("cnn_hmm_fused", "fused"),
    )
    n_permutations: int = 100
    output_subdir: str = "hybrid_v2"
    model_subdir: str = "hmm_v2"
    runs_name: str = "primary_v2"
    report_name: str = "EXPLORATORY_v2.txt"


@dataclass
class PerTaskV3Config:
    """Per-exercise training v3, EXPLORATORY and post hoc -- see
    src/training/run_per_task_v3.py and EVALUATION_PROTOCOL.md section 9,
    Deviation 6. Never part of the primary claim, the ensemble, or a v1 or
    v2 output.

    One model per (exercise, outer fold) for each of the 24 cells, in form
    order (a literal: config.py cannot import crop_manifest). fuse_sets are
    the equal-weight combinations by family; headline is the single
    pre-declared v3 test. n_cnn_permutations = -1 means "undecided
    (Deviation 6, D2); set to 20 or 0 in plan step 7.1". Listed in
    RunnerConfig.fingerprint_exclude: v3 changes no v1 result, so the full
    run's resume markers stay valid.
    """

    cells: Tuple[str, ...] = (
        "D1",
        "D2",
        "D3",
        "D4",
        "W1_LH",
        "W1_RH",
        "W1_UC",
        "W2_LH",
        "W2_RH",
        "W2_UC",
        "W3_LH",
        "W3_RH",
        "W3_UC",
        "W4_LH",
        "W4_RH",
        "W4_UC",
        "W5_LH",
        "W5_RH",
        "W5_UC",
        "CS1",
        "CS2",
        "CS3",
        "CS4",
        "CS5",
    )
    lr_kinds: Tuple[str, ...] = ("lr_handcrafted_v3", "lr_embeddings_v3")
    cnn_model: str = "cnn_head_v3"
    hmm_model: str = "cnn_hmm_v3"
    fused_cnn_model: str = "cnn_head_v3_fused"
    fused_hmm_model: str = "cnn_hmm_v3_fused"
    selected_model: str = "cnn_hmm_v3_selected"
    selected_feature_set: str = "inner_val_best"
    embedding_prefix: str = "resnet18"
    fuse_sets: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("drawing", ("drawing",)),
        ("word", ("word",)),
        ("cursive", ("cursive",)),
        ("word_cursive", ("word", "cursive")),
        ("all24", ("drawing", "word", "cursive")),
    )
    headline: Tuple[str, str] = ("cnn_hmm_v3_fused", "all24")
    n_lr_permutations: int = 1000
    n_cnn_permutations: int = 20
    fdr_q: float = 0.05
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("lr_handcrafted", "all"),
        ("cnn_hmm_fused", "fused"),
        ("lr_embeddings", "concat"),
        ("cnn_head_fused", "fused"),
        ("cnn_hmm_v2", "task_order"),
    )
    family_references: Tuple[Tuple[str, str, str, str], ...] = (
        ("cnn_head_v3_fused", "drawing", "cnn_head", "drawing"),
        ("cnn_head_v3_fused", "word", "cnn_head", "word"),
        ("cnn_head_v3_fused", "cursive", "cnn_head", "cursive"),
        ("cnn_hmm_v3_fused", "word", "cnn_hmm", "word"),
        ("cnn_hmm_v3_fused", "cursive", "cnn_hmm", "cursive"),
        ("cnn_hmm_v3_fused", "word_cursive", "cnn_hmm_fused", "fused"),
    )
    analysis: str = "primary"
    output_subdir: str = "per_task_v3"
    cnn_model_subdir: str = "cnn_v3"
    hmm_model_subdir: str = "hmm_v3"
    runs_name: str = "primary_v3"
    report_name: str = "EXPLORATORY_v3.txt"
    figure_prefix: str = "fig_v3_"


@dataclass
class SelectV4Config:
    """Exercise selection v4, EXPLORATORY and post hoc -- see
    src/training/run_select_v4.py and EVALUATION_PROTOCOL.md section 9,
    Deviation 7. Never part of the primary claim; v1 stays the primary model.

    Per outer fold, every exercise is ranked by how well it separates HAPPY
    from SAD on that fold's training participants only (rank_inner_folds-fold
    out-of-fold ROC-AUC of the per-exercise LR models in rank_kinds,
    averaged). The top k exercises are kept for k in k_grid; top24 keeps all
    of them and is the no-removal control. headline_k is fixed before any v4
    result. The CNN rows reuse v3's per-exercise test predictions (v3
    trained them on outer-train participants only); n_permutations reuses
    v3's cached null draws, so it must equal PerTaskV3Config.n_cnn_permutations.
    Listed in RunnerConfig.fingerprint_exclude: v4 changes no v1 result.
    """

    analysis: str = "primary"
    rank_kinds: Tuple[str, ...] = ("lr_handcrafted_v3", "lr_embeddings_v3")
    rank_inner_folds: int = 5
    k_grid: Tuple[int, ...] = (1, 3, 6, 12, 24)
    headline_k: int = 6
    lr_models: Tuple[Tuple[str, str], ...] = (
        ("lr_handcrafted_v4", "lr_handcrafted_v3"),
        ("lr_embeddings_v4", "lr_embeddings_v3"),
    )
    fused_models: Tuple[Tuple[str, str], ...] = (
        ("cnn_head_v4", "cnn_head_v3"),
        ("cnn_hmm_v4", "cnn_hmm_v3"),
    )
    headline_model: str = "cnn_hmm_v4"
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("cnn_hmm_fused", "fused"),
        ("lr_handcrafted", "all"),
    )
    n_permutations: int = 20
    output_subdir: str = "select_v4"
    runs_name: str = "primary_v4"
    report_name: str = "EXPLORATORY_v4.txt"
    figure_prefix: str = "fig_v4_"


@dataclass
class SignalV5Config:
    """Signal boost v5, EXPLORATORY and post hoc -- see
    src/features/embeddings_v5.py, src/training/run_signal_v5.py and
    EVALUATION_PROTOCOL.md section 9, Deviation 8. Never part of the primary
    claim; v1 stays the primary model.

    Feature blocks (frozen, label-free, one row per crop): resnet18 (the v1
    cache), style (channel mean and std of the ImageNet ResNet18
    style_layers) and dinov2 (DINOv2 CLS token and mean patch token; crops
    un-inverted when stored inverted, long side resized to
    dinov2_long_side, padded with white to a multiple of dinov2_patch).
    lr_v5 is fit_lr on primary outer-train participants; ridge_v5 predicts
    total_score from all outer-train participants (middle band included)
    and maps it to P(SAD) with a balanced 1-D logistic calibrator fit on
    inner out-of-fold scores. Two headlines, both on ridge_v5/all_v5: H1
    the primary set; H2 the strict group, total_score at or below the
    strict_quantile and at or above 1 - strict_quantile of all labeled
    participants. Listed in RunnerConfig.fingerprint_exclude: v5 changes no
    v1 result.
    """

    analysis: str = "primary"
    style_layers: Tuple[str, ...] = ("layer1", "layer2", "layer3")
    dinov2_repo: str = "facebookresearch/dinov2"
    dinov2_model: str = "dinov2_vits14"
    dinov2_long_side: int = 434
    dinov2_patch: int = 14
    uninvert: bool = True
    batch_size: int = 16
    blocks: Tuple[str, ...] = ("resnet18", "style", "dinov2")
    feature_sets: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("resnet18", ("resnet18",)),
        ("style", ("style",)),
        ("dinov2", ("dinov2",)),
        ("all_v5", ("resnet18", "style", "dinov2")),
    )
    models: Tuple[str, ...] = ("lr_v5", "ridge_v5")
    ridge_alphas: Tuple[float, ...] = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
    inner_cv: int = 5
    calibrator_C: float = 1.0
    headline: Tuple[str, str] = ("ridge_v5", "all_v5")
    strict_quantile: float = 0.25
    strict_name: str = "strict"
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("lr_embeddings", "concat"),
        ("cnn_hmm_fused", "fused"),
    )
    extremity_distances: Tuple[float, ...] = (0.0, 3.0, 8.0, 13.0, 18.0)
    curve_rows: Tuple[Tuple[str, str], ...] = (
        ("ridge_v5", "all_v5"),
        ("lr_v5", "all_v5"),
    )
    n_permutations: int = 200
    alpha: float = 0.05
    output_subdir: str = "signal_v5"
    runs_name: str = "primary_v5"
    report_name: str = "EXPLORATORY_v5.txt"
    figure_prefix: str = "fig_v5_"


@dataclass
class V7Config:
    """Drawing traits + writing traits + within-person contrast, v7,
    EXPLORATORY and post hoc -- see src/features/ink_v7.py,
    drawing_proj_v7.py, writing_graph_v7.py, contrast_v7.py,
    src/analysis/run_v7.py and EVALUATION_PROTOCOL.md section 9, Deviation 9.
    Never part of the primary claim; v1 stays the primary model.

    Feature constants are fixed per image, never fit on the dataset:
    min_component_px (ink components kept), shading_window /
    shading_min_ink (dense-shading windows), slant_range_deg /
    slant_step_deg (shear search), baseline_trim (share of lowest-ink y
    values dropped at each end), min_gap_px (shortest gap counted),
    frame_band_px / frame_run_px (printed border and guide-rule pieces
    cleared from the outer band: runs >= frame_run_px parallel to the edge
    and components wholly inside the band), line_* (text-line split for
    B3: row-profile smoothing window, minimum peak separation and
    prominence as fractions of the crop height and of the profile maximum,
    and the deepest valley, as a fraction of the smaller peak, that still
    separates two lines) and baseline_outlier_frac (one baseline refit
    without points farther than this fraction of the crop height from the
    first fit); build note N10.
    Models train on primary outer-train respondents only (the middle band
    is never used): lr_v7 is run_baselines.fit_lr with PCA only above
    pca_min_dims columns; ridge_v7 is v5's ridge with ridge_alphas and a
    balanced calibrator; rf_v7 is a fixed, untuned random forest; fused_v7
    averages lr_v7/v7_all and v1 cnn_hmm_fused/fused with fused_weight.
    drawing_source picks B1's input: "raw" (the raw crops under
    raw-3Page, background-flattened, whole crop; chosen 2026-12-06, before
    any v7 code read real data, because small marks such as D2's dots fall
    under min_component_px at the processed 0.44x scale) or "processed"
    (the plan's original choice: processed drawings, measured inside the
    placed-crop region). One headline (lr_v7/v7_all); block_tests get
    descriptive permutation tests with Benjamini-Hochberg q. expected_* are
    the real primary-set counts preflight requires (skipped on synthetic
    roots). n_bootstrap and
    seed must equal EvalConfig.n_bootstrap and TrainingConfig.seed. Listed
    in RunnerConfig.fingerprint_exclude: v7 changes no v1 result.
    """

    analysis: str = "primary"
    drawing_source: str = "raw"
    min_component_px: int = 10
    shading_window: int = 15
    shading_min_ink: float = 0.5
    slant_range_deg: int = 45
    slant_step_deg: int = 1
    baseline_trim: float = 0.10
    min_gap_px: int = 2
    frame_band_px: int = 8
    frame_run_px: int = 20
    line_smooth_px: int = 9
    line_min_sep_frac: float = 0.25
    line_prominence_frac: float = 0.15
    line_valley_frac: float = 0.35
    baseline_outlier_frac: float = 0.15
    blocks: Tuple[str, ...] = (
        "drawing_proj",
        "writing_graph",
        "contrast",
        "handcrafted",
        "resnet18",
    )
    feature_sets: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("drawing_proj", ("drawing_proj",)),
        ("writing_graph", ("writing_graph",)),
        ("contrast", ("contrast",)),
        ("theory", ("drawing_proj", "writing_graph", "contrast")),
        (
            "v7_all",
            ("drawing_proj", "writing_graph", "contrast", "handcrafted", "resnet18"),
        ),
    )
    trait_blocks: Tuple[str, ...] = ("drawing_proj", "writing_graph")
    models: Tuple[str, ...] = ("lr_v7", "ridge_v7", "rf_v7")
    imputation: str = "median"
    pca_min_dims: int = 200
    inner_cv: int = 5
    ridge_alphas: Tuple[float, ...] = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
    calibrator_C: float = 1.0
    rf_trees: int = 500
    rf_max_features: str = "sqrt"
    rf_min_samples_leaf: int = 5
    rf_class_weight: str = "balanced"
    rf_random_state: int = 42
    fused_model: str = "fused_v7"
    fused_feature_set: str = "v7_all_cnnhmm"
    fused_inputs: Tuple[Tuple[str, str], ...] = (
        ("lr_v7", "v7_all"),
        ("cnn_hmm_fused", "fused"),
    )
    fused_weight: float = 0.5
    headline: Tuple[str, str] = ("lr_v7", "v7_all")
    block_tests: Tuple[Tuple[str, str], ...] = (
        ("lr_v7", "drawing_proj"),
        ("lr_v7", "writing_graph"),
        ("lr_v7", "contrast"),
    )
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("lr_embeddings", "concat"),
        ("cnn_hmm_fused", "fused"),
    )
    coefficient_rows: Tuple[Tuple[str, str], ...] = (
        ("lr_v7", "drawing_proj"),
        ("lr_v7", "writing_graph"),
    )
    n_coefficients: int = 10
    n_permutations: int = 1000
    permutation_chunk: int = 50
    n_bootstrap: int = 2000
    seed: int = 42
    alpha: float = 0.05
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "drawing_v7"
    drawing_file: str = "drawing_proj_v7.csv"
    writing_file: str = "writing_graph_v7.csv"
    contrast_file: str = "contrast_v7.csv"
    nan_log_file: str = "v7_nan_log.csv"
    report_name: str = "EXPLORATORY_v7.txt"
    figure_rows: str = "fig_v7_rows.png"
    figure_traits: str = "fig_v7_traits.png"
    snapshot_name: str = "v7_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class HMMV9Config:
    """Two-level CNN-HMM, v9, EXPLORATORY and post hoc -- see
    src/features/columns_v9.py, src/models/hmm_v9.py, src/analysis/run_v9.py
    and EVALUATION_PROTOCOL.md section 9, Deviation 11. Never part of the
    primary claim; v1 stays the primary model.

    Within-task level (improved v1): left-to-right column_layer column
    sequences of every column_families crop from the FROZEN ImageNet
    ResNet18 (column_weights; None = random init, tests only), the v1 CNN
    input path without a checkpoint. Across-task level (improved v2): the 24
    cached embedding_prefix embeddings per respondent in ALL_CELLS order.
    Both levels: frames z-scored per cell with outer-train statistics
    (sd_floor), then one label-free GaussianHMM per part (n_states,
    pca_components, covariance_type, topology, n_restarts, n_iter, tol,
    min_covar; fixed, no grid) read out as 75 values per sequence, then
    run_baselines.fit_lr without PCA. within = mean of word and cursive
    P(SAD); combined = mean of within and across. One headline; rows are
    reported in order. expected_* are the real primary-set counts preflight
    requires (skipped on synthetic roots). n_bootstrap and seed must equal
    EvalConfig.n_bootstrap and TrainingConfig.seed. Listed in
    RunnerConfig.fingerprint_exclude: v9 changes no v1 result.
    """

    analysis: str = "primary"
    embedding_prefix: str = "resnet18"
    column_layer: str = "layer3"
    column_weights: Optional[str] = "IMAGENET1K_V1"
    column_batch_size: int = 32
    column_families: Tuple[str, ...] = ("word", "cursive")
    n_states: int = 4
    pca_components: int = 16
    covariance_type: str = "diag"
    topology: str = "left_right"
    n_restarts: int = 5
    n_iter: int = 200
    tol: float = 1e-3
    min_covar: float = 1e-3
    sd_floor: float = 1e-6
    parts: Tuple[str, ...] = ("across", "word", "cursive")
    rows: Tuple[str, ...] = ("combined", "within", "across", "combined_raw")
    headline: str = "combined"
    model: str = "cnn_hmm_v9"
    n_permutations: int = 1000
    permutation_chunk: int = 100
    n_bootstrap: int = 2000
    seed: int = 42
    paired_references: Tuple[Tuple[str, str], ...] = (
        ("cnn_hmm_fused", "fused"),
        ("cnn_hmm_v2", "task_order"),
        ("lr_embeddings", "concat"),
    )
    descriptive_pairs: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (
        (("cnn_hmm_v9", "within"), ("cnn_hmm_fused", "fused")),
        (("cnn_hmm_v9", "across"), ("cnn_hmm_v2", "task_order")),
    )
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "hmm_v9"
    columns_subdir: str = "embeddings_v9"
    report_name: str = "EXPLORATORY_v9.txt"
    figure_rows: str = "fig_v9_rows.png"
    snapshot_name: str = "v9_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    # Output folders of OTHER runs that may write while v9 runs (v8's
    # permutation ran on the same Drive root, 2026-12-08/09). compare lists
    # their changes as "other run" instead of failing; v9 code has no path
    # into them. Not a model setting (run_v9.EXECUTION_KEYS).
    compare_other_runs: Tuple[str, ...] = ("results/stacking_v8/",)
    log_subdir: str = "logs"


@dataclass
class V10Config:
    """Confident predictions only (selective classification), v10, EXPLORATORY and
    post hoc -- see src/analysis/selective_v10.py, src/analysis/run_v10.py
    and EVALUATION_PROTOCOL.md section 9, Deviation 12. No new model: v1's
    `model` (lr_embeddings/concat) is refit exactly as run_baselines does
    (test P(SAD) must match the saved v1 predictions within reproduce_tol,
    every HAPPY/SAD call identical; 1e-5 since the Deviation 12 amendment of
    2026-12-11, was 1e-9), inner_folds-fold out-of-fold P(SAD) of the
    outer-train respondents (StratifiedKFold, shuffle, random_state
    inner_seed_base + fold, true labels) give the cut-off: the (1 - c)
    quantile of their confidence |P(SAD) - 0.5|. A test respondent is
    answered at coverage c when its confidence is at or above the cut-off;
    answered respondents are SAD when P(SAD) >= AggregateConfig.threshold
    (not repeated here). coverages and headline_coverage are fixed by
    Deviation 12; curve is descriptive. pooled_rows are saved predictions
    (model, feature_set, path relative to output_root) given the pooled
    top-c variant only, never retrained. expected_* are the real primary-set
    counts preflight requires (skipped on synthetic roots). n_bootstrap and
    seed must equal EvalConfig.n_bootstrap and TrainingConfig.seed. Listed
    in RunnerConfig.fingerprint_exclude: v10 changes no v1 result.
    """

    analysis: str = "primary"
    model: Tuple[str, str] = ("lr_embeddings", "concat")
    embedding_prefix: str = "resnet18"
    coverages: Tuple[float, ...] = (1.0, 0.5, 0.3, 0.2, 0.1)
    headline_coverage: float = 0.3
    curve: Tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
    inner_folds: int = 5
    inner_seed_base: int = 42
    reproduce_tol: float = 1e-5
    n_permutations: int = 1000
    perm_chunk: int = 100
    n_bootstrap: int = 2000
    seed: int = 42
    pooled_rows: Tuple[Tuple[str, str, str], ...] = (
        ("cnn_hmm_fused", "fused", "results/hybrid/primary/predictions.csv"),
        ("lr_v7", "v7_all", "results/drawing_v7/primary/predictions.csv"),
        ("stack_v8", "all7+mb", "results/stacking_v8/primary/predictions.csv"),
        ("cnn_hmm_v9", "combined", "results/hmm_v9/primary/predictions.csv"),
    )
    target_accuracy: float = 0.70
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "confident_v10"
    report_name: str = "EXPLORATORY_v10.txt"
    figure_coverage: str = "fig_v10_coverage.png"
    snapshot_name: str = "v10_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V11Config:
    """Extreme groups with the two-level CNN-HMM, v11, EXPLORATORY and post
    hoc, pre-registered -- see src/analysis/run_v11.py and
    EVALUATION_PROTOCOL.md section 9, Deviation 13. Never part of the
    primary claim; v1 stays the primary model.

    E: all labeled respondents with total_score at or below the
    tail_fraction quantile (numpy "lower") or at or above the
    1 - tail_fraction quantile ("higher"), ties included; low must be all
    SAD, high all HAPPY, and E must not touch the middle band. Fold f:
    train = every labeled respondent with outer_fold != f; test = E in fold
    f. The CNN-HMM is the v9 recipe unchanged (HMMV9Config, residual
    variant; v9's column caches are only read). rows are (model,
    feature_set); headline is the only test. lr_model is the v1
    lr_embeddings/concat recipe (embedding_prefix, feature set
    lr_feature_set, fit_lr with PCA). paired_reference gets a descriptive
    paired macro-F1 difference. earlier_extreme is quoted in the report
    (v5 H2, from EXPLORATORY_v5.txt). expected_* are the real primary-set
    counts preflight requires (skipped on synthetic roots). n_bootstrap and
    seed must equal EvalConfig.n_bootstrap and TrainingConfig.seed. Listed
    in RunnerConfig.fingerprint_exclude: v11 changes no v1 result.
    """

    analysis: str = "primary"
    tail_fraction: float = 0.20
    model: str = "cnn_hmm_v11"
    headline: str = "combined"
    rows: Tuple[str, ...] = ("combined", "within", "across")
    lr_model: str = "lr_v11"
    lr_feature_set: str = "emb_concat"
    embedding_prefix: str = "resnet18"
    n_permutations: int = 1000
    permutation_chunk: int = 100
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    earlier_extreme: str = (
        "v5 H2 (lowest and highest 25% of total_score, n = 212, majority "
        "0.491): ridge_v5/all_v5@strict accuracy 0.547 [0.481, 0.613], "
        "macro-F1 0.547, permutation p = 0.070"
    )
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "extreme_v11"
    report_name: str = "EXPLORATORY_v11.txt"
    figure_rows: str = "fig_v11_rows.png"
    snapshot_name: str = "v11_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V12Config:
    """Score regression on stronger frozen embeddings, v12, EXPLORATORY and
    post hoc, pre-registered -- see src/analysis/run_v12.py,
    src/features/embeddings_v12.py and EVALUATION_PROTOCOL.md section 9,
    Deviation 15. Never part of the primary claim; v1 stays the primary
    model.

    Backbone: frozen torchvision ConvNeXt-Tiny (weights, a
    ConvNeXt_Tiny_Weights member; None = random init, tests only), the
    classifier's final Linear removed -> embed_dim pooled features, cached
    as results/<EmbeddingConfig.output_subdir>/<backbone_prefix>_<family>.npz.
    Fold f: train = every labeled respondent outside the fold (middle band
    included); test = the analysis set in the fold. ridge rows: scaler ->
    PCA (EmbeddingConfig.pca_components) -> RidgeCV(ridge_alphas,
    leave-one-out) on score_column; prob_sad = logistic((cutoff -
    score_hat) / sd of the training scores). lr rows: run_baselines.fit_lr
    with PCA on the label. rows are (model, prefix) pairs over
    {ridge_model, lr_model} x feature_prefixes; headline is the only test;
    paired_reference gets a descriptive paired macro-F1 difference.
    earlier_results is quoted in the report. expected_* are the real
    primary-set counts preflight requires (skipped on synthetic roots).
    n_bootstrap and seed must equal EvalConfig.n_bootstrap and
    TrainingConfig.seed. Listed in RunnerConfig.fingerprint_exclude: v12
    changes no v1 result.
    """

    analysis: str = "primary"
    score_column: str = "total_score"
    backbone_prefix: str = "convnext_tiny"
    weights: Optional[str] = "IMAGENET1K_V1"
    embed_dim: int = 768
    batch_size: int = 32
    feature_prefixes: Tuple[str, ...] = ("convnext_tiny", "resnet18")
    ridge_model: str = "ridge_v12"
    lr_model: str = "lr_v12"
    # 13 values, log-spaced half decades 1e-2 .. 1e4
    ridge_alphas: Tuple[float, ...] = tuple(10.0 ** (k / 2) for k in range(-4, 9))
    headline: Tuple[str, str] = ("ridge_v12", "convnext_tiny_concat")
    paired_reference: Tuple[str, str] = ("lr_v12", "resnet18_concat")
    n_permutations: int = 1000
    permutation_chunk: int = 100
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    earlier_results: str = (
        "v1 lr_embeddings/concat accuracy 0.578 (primary-set training only); "
        "v7 lr_v7/v7_all accuracy 0.575, macro-F1 0.572, permutation p = 0.006"
    )
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "score_v12"
    report_name: str = "EXPLORATORY_v12.txt"
    figure_rows: str = "fig_v12_rows.png"
    snapshot_name: str = "v12_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V13Config:
    """Fixed equal-weight ensemble of v7 and v12, v13, EXPLORATORY and post
    hoc, pre-registered -- see src/analysis/run_v13.py and
    EVALUATION_PROTOCOL.md section 9, Deviation 16. Never part of the
    primary claim; v1 stays the primary model.

    components: (model, feature_set) of each pre-declared headline, read
    from its runner's predictions.csv; weights are fixed (sum 1). The
    ensemble row is (model, feature_set). expected_* are the real
    primary-set counts preflight requires (skipped on synthetic roots).
    reproduce_atol: how close a refit of fold 0 must be to the stored
    predictions. n_bootstrap and seed must equal EvalConfig.n_bootstrap
    and TrainingConfig.seed. Listed in RunnerConfig.fingerprint_exclude.
    """

    analysis: str = "primary"
    components: Tuple[Tuple[str, str], ...] = (
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    weights: Tuple[float, ...] = (0.5, 0.5)
    model: str = "ens_v13"
    feature_set: str = "v7_v12"
    reproduce_atol: float = 1e-6
    n_permutations: int = 1000
    permutation_chunk: int = 50
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "ensemble_v13"
    report_name: str = "EXPLORATORY_v13.txt"
    figure_rows: str = "fig_v13_rows.png"
    snapshot_name: str = "v13_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V14Config:
    """ConvNeXt-Tiny fine-tuned end to end on the questionnaire score, v14,
    EXPLORATORY and post hoc, pre-registered -- see src/analysis/run_v14.py,
    src/models/score_v14.py and EVALUATION_PROTOCOL.md section 9, Deviation
    17. Never part of the primary claim; v1 stays the primary model.

    One model per outer fold for all task families (batches hold one
    family). weights: a ConvNeXt_Tiny_Weights member (None = random init,
    tests only). trainable_stages: indices of model.features that train;
    the rest stay frozen. Target: score_column standardized with the
    inner-train mean/SD; Huber loss (huber_delta). AdamW (lr_backbone,
    lr_head, weight_decay), cosine over max_epochs, early stopping
    (patience) on inner-validation participant macro-F1 with SAD at a
    predicted score <= LabelingConfig.cutoff. amp: mixed precision on
    CUDA. Rows: (model, headline_feature_set) over all crops plus one row
    per family. references: (model, feature_set, path under results/) for
    the descriptive paired differences. n_permutations full retrains.
    expected_* are the real primary-set counts (skipped on synthetic
    roots). n_bootstrap and seed must equal EvalConfig.n_bootstrap and
    TrainingConfig.seed. Listed in RunnerConfig.fingerprint_exclude.
    """

    analysis: str = "primary"
    score_column: str = "total_score"
    weights: Optional[str] = "IMAGENET1K_V1"
    trainable_stages: Tuple[int, ...] = (6, 7)
    embed_dim: int = 768
    huber_delta: float = 1.0
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 20
    patience: int = 4
    batch_size: int = 32
    amp: bool = True
    model: str = "score_v14"
    headline_feature_set: str = "convnext_ft"
    families: Tuple[str, ...] = ("drawing", "word", "cursive")
    references: Tuple[Tuple[str, str, str], ...] = (
        ("ens_v13", "v7_v12", "ensemble_v13/primary/predictions.csv"),
        ("ridge_v12", "convnext_tiny_concat", "score_v12/primary/predictions.csv"),
    )
    n_permutations: int = 20
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "score_v14"
    report_name: str = "EXPLORATORY_v14.txt"
    figure_rows: str = "fig_v14_rows.png"
    snapshot_name: str = "v14_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V15Config:
    """Fixed equal-weight ensemble of v5, v7 and v12, v15, EXPLORATORY and
    post hoc, pre-registered -- see src/analysis/run_v15.py and
    EVALUATION_PROTOCOL.md section 9, Deviation 18. Never part of the
    primary claim; v1 stays the primary model.

    components: (model, feature_set) of each pre-declared headline, read
    from its runner's predictions.csv (primary-set rows only); weights are
    fixed (sum 1). The ensemble row is (model, feature_set). reference:
    (model, feature_set, path under results/) of v13, a descriptive paired
    comparison. expected_* are the real primary-set counts preflight
    requires (skipped on synthetic roots). reproduce_atol: how close a
    refit of fold 0 must be to the stored predictions. n_bootstrap and seed
    must equal EvalConfig.n_bootstrap and TrainingConfig.seed. Listed in
    RunnerConfig.fingerprint_exclude.
    """

    analysis: str = "primary"
    components: Tuple[Tuple[str, str], ...] = (
        ("ridge_v5", "all_v5"),
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    weights: Tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)
    model: str = "ens_v15"
    feature_set: str = "v5_v7_v12"
    reference: Tuple[str, str, str] = (
        "ens_v13",
        "v7_v12",
        "ensemble_v13/primary/predictions.csv",
    )
    reproduce_atol: float = 1e-6
    n_permutations: int = 1000
    permutation_chunk: int = 50
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "ensemble_v15"
    report_name: str = "EXPLORATORY_v15.txt"
    figure_rows: str = "fig_v15_rows.png"
    snapshot_name: str = "v15_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class V16Config:
    """Fixed equal-weight ensemble of every pre-registered linear model on
    fixed features, v16, EXPLORATORY and post hoc, pre-registered -- see
    src/analysis/run_v16.py and EVALUATION_PROTOCOL.md section 9, Deviation
    19. Never part of the primary claim; v1 stays the primary model.

    components: (model, feature_set) of each row the plan's rule selects,
    read from its runner's predictions.csv (primary-set rows only); weights
    are fixed (sum 1). The ensemble row is (model, feature_set). reference:
    (model, feature_set, path under results/) of v15, a descriptive paired
    comparison. expected_* are the real primary-set counts preflight
    requires (skipped on synthetic roots). reproduce_atol: how close a
    refit of fold 0 must be to the stored predictions. n_bootstrap and seed
    must equal EvalConfig.n_bootstrap and TrainingConfig.seed. Listed in
    RunnerConfig.fingerprint_exclude.
    """

    analysis: str = "primary"
    components: Tuple[Tuple[str, str], ...] = (
        ("lr_handcrafted", "all"),
        ("lr_embeddings", "concat"),
        ("ridge_v5", "all_v5"),
        ("lr_v7", "v7_all"),
        ("ridge_v12", "convnext_tiny_concat"),
    )
    weights: Tuple[float, ...] = (1 / 5, 1 / 5, 1 / 5, 1 / 5, 1 / 5)
    model: str = "ens_v16"
    feature_set: str = "all_linear"
    reference: Tuple[str, str, str] = (
        "ens_v15",
        "v5_v7_v12",
        "ensemble_v15/primary/predictions.csv",
    )
    reproduce_atol: float = 1e-6
    n_permutations: int = 1000
    permutation_chunk: int = 50
    n_bootstrap: int = 2000
    seed: int = 42
    target_accuracy: float = 0.70
    expected_n_primary: int = 320
    expected_n_happy: int = 174
    expected_n_sad: int = 146
    expected_majority: float = 0.544
    output_subdir: str = "ensemble_v16"
    report_name: str = "EXPLORATORY_v16.txt"
    figure_rows: str = "fig_v16_rows.png"
    snapshot_name: str = "v16_checksums_before.txt"
    snapshot_tops: Tuple[str, ...] = ("results", "models")
    log_subdir: str = "logs"


@dataclass
class TrainingConfig:
    """Training configuration. Checkpoints are written under Config.paths.models_dir."""

    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    class_weight: Optional[str] = "balanced"
    weight_decay: float = 1e-4
    patience: int = 10
    min_delta: float = 0.001
    n_folds: int = 5
    random_state: int = 42
    seed: int = 42
    save_best_only: bool = True


@dataclass
class CVConfig:
    """Participant-level cross-validation (Stage E) -- see src/training/splits.py.

    Revised with the thesis author on 2026-10-05, before any model result
    (supersedes the stored-inner-split design of commit 863bc9a):
    n_splits outer folds over ALL labeled participants, one row per
    participant in folds.csv, stratified on label x in_middle_band
    (equivalent to label x in_primary_analysis, its complement) and seeded by
    TrainingConfig.seed. The inner validation split (early stopping, Platt
    calibration) is computed at run time by splits.inner_split from each
    fold's filtered training IDs (inner_val_fraction, seed + fold), so it
    adapts when runners restrict to qc_passed / primary participants.

    PROVISIONAL until labeling is complete: more participants are still
    being collected, so folds.csv must be regenerated (--force) once all are
    labeled, before the protocol is frozen.
    """

    n_splits: int = 5
    inner_val_fraction: float = 0.15
    pilot_id_range: Tuple[int, int] = (1, 100)
    stratify_columns: Tuple[str, ...] = ("label", "in_middle_band")
    folds_filename: str = "folds.csv"


@dataclass
class AggregateConfig:
    """Crop -> participant aggregation (Stage E) -- see src/training/aggregate.py.

    method "mean_prob" is primary (CLAUDE.md); "mean_logit" and
    "majority_vote" are secondary only. pred is SAD when prob_sad >=
    threshold. logit_eps clips probabilities away from 0/1 for mean_logit.
    """

    method: str = "mean_prob"
    threshold: float = 0.5
    logit_eps: float = 1e-6


@dataclass
class BaselineConfig:
    """Majority + logistic-regression baselines (Stage F) -- see
    src/training/run_baselines.py.

    Pipeline StandardScaler -> (PCA, embeddings only) -> LogisticRegression.
    C is chosen from C_grid by inner_cv-fold stratified CV (macro-F1) on the
    outer-train participants only, then refit on all of them. PCA keeps
    min(pca_components, smallest inner-train size - 1) components.
    """

    C_grid: Tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)
    inner_cv: int = 5
    class_weight: Optional[str] = "balanced"
    max_iter: int = 5000
    pca_components: int = 64
    pca_svd_solver: str = "full"
    scoring: str = "f1_macro"
    output_subdir: str = "baselines"


@dataclass
class LabelingConfig:
    """Labels are read verbatim from the tabulation export, never recomputed
    (CLAUDE.md Non-Negotiable 3) — see src/data/labeler.py.

    source_csv/output_csv default to None, meaning "derive from
    Config.paths.metadata_dir" (questionnaire_export.csv / labels.csv);
    set them explicitly to override.
    """

    source_csv: Optional[Path] = None
    output_csv: Optional[Path] = None
    id_column: str = "re"
    score_column: str = "adjusted_total"
    label_column: str = "label"
    label_map: dict = field(default_factory=lambda: {"HAPPY": "HAPPY", "SAD": "SAD"})
    cutoff: float = 72.0
    analysis_design: str = "extreme_groups"
    middle_band_fraction: float = 0.20
    min_per_class: int = 100


@dataclass
class ReportConfig:
    """src/analysis/questionnaire_report.py — reliability/balance reporting.

    item_columns/reverse_items describe the raw 24-item export columns
    (lowercase q1..q24, as they actually appear in the sheet), independent
    of LabelingConfig.score_column (the already-computed composite).
    """

    n_bootstrap: int = 1000
    item_columns: Tuple[str, ...] = tuple(f"q{i}" for i in range(1, 25))
    reverse_items: Tuple[str, ...] = (
        "q1",
        "q3",
        "q5",
        "q7",
        "q9",
        "q11",
        "q14",
        "q15",
        "q17",
        "q18",
        "q22",
        "q24",
    )


@dataclass
class EvalConfig:
    """Participant-level evaluation (Stage H1) -- see src/training/evaluator.py.

    Fixed by EVALUATION_PROTOCOL.md section 4: n_bootstrap participant
    resamples of the pooled out-of-fold predictions (seed
    TrainingConfig.seed), ci_level percentile intervals, and the paired
    macro-F1 difference of every model against reference_model /
    reference_feature_set on the same resamples. The reliability curve is
    drawn for the model pre-registered as primary in the frozen protocol
    (reliability_model / reliability_feature_set, the ensemble), never one
    chosen from results; Deviation 4 did not change it (the primary model
    is HeadlineConfig).
    """

    n_bootstrap: int = 2000
    ci_level: float = 0.95
    reference_model: str = "lr_handcrafted"
    reference_feature_set: str = "all"
    reliability_model: str = "ensemble"
    reliability_feature_set: str = "all"
    reliability_bins: int = 10
    top_features: int = 10
    sources: Tuple[str, ...] = ("baselines", "cnn", "hybrid", "ensemble")
    analyses: Tuple[str, ...] = ("primary", "full")
    output_subdir: str = "final"
    dpi: int = 300


@dataclass
class HeadlineConfig:
    """The model tagged [PRIMARY MODEL] in RESULTS.txt (src/analysis/report.py).

    The fused CNN-HMM since EVALUATION_PROTOCOL.md section 9, Deviation 4 (it
    was ensemble/all, now tagged [supporting]). A reporting label only: it
    changes no result, so RunnerConfig.fingerprint_exclude lists it and the
    full run's resume markers stay valid.
    """

    model: str = "cnn_hmm_fused"
    feature_set: str = "fused"


@dataclass
class PermutationConfig:
    """Participant-level permutation tests (Stage H2) -- see
    src/analysis/permutation.py and EVALUATION_PROTOCOL.md section 4.

    In every permutation and outer fold the labels of that fold's outer-train
    participants are shuffled among them (CNN models: inner train + inner
    validation) and the whole pipeline is refit; test participants are scored
    against their true labels. p = (1 + #{null >= observed}) / (1 + n).

    LR models: n_lr permutations, only for the two ensemble feature sets
    (lr_models). CNN models and the ensemble: n_cnn FULL retrains (same
    epochs, early stopping, HMM selection and calibration as the observed
    run -- no epoch-capped proxy, decided with the thesis author
    2026-10-06), primary set only (cnn_analyses). n_cnn reduced from 100 to
    20 before the protocol-frozen tag (2026-10-16, thesis author): 100 full
    retrains x 3 models exceeded the available GPU budget. Decided before
    any real result existed; smallest attainable p is 1/21 = 0.0476. A
    subset run (the pilot) tests only pilot_models; the CNN-path tests run
    on the full run only (F4 [A]).
    """

    n_lr: int = 1000
    n_cnn: int = 20
    lr_models: Tuple[Tuple[str, str], ...] = (
        ("lr_handcrafted", "all"),
        ("lr_embeddings", "concat"),
    )
    cnn_models: Tuple[Tuple[str, str], ...] = (
        ("cnn_head_fused", "fused"),
        ("cnn_hmm_fused", "fused"),
        ("ensemble", "all"),
    )
    cnn_analyses: Tuple[str, ...] = ("primary",)
    pilot_models: Tuple[str, ...] = ("lr_handcrafted", "lr_embeddings")
    alpha: float = 0.05
    hist_bins: int = 30
    runs_subdir: str = "permutation_runs"


@dataclass
class GradCAMConfig:
    """Grad-CAM of the fine-tuned CNN (Stage H4) -- see src/analysis/gradcam.py.

    Per task family, n_examples outer-test crops per category (most
    confident correct HAPPY / SAD, most confident errors each way) from the
    analysis run's crop_predictions.csv, each explained by the fold model
    that predicted it. A recomputed prob_sad must match the stored one
    within match_atol (same checkpoint, CPU vs GPU numerics).
    """

    target_layer: str = "layer4"
    n_examples: int = 4
    analysis: str = "primary"
    output_subdir: str = "gradcam"
    overlay_alpha: float = 0.6
    match_atol: float = 1e-3


@dataclass
class IngestConfig:
    """src/data/ingest.py — raw scan validation and checksums.

    expected_dpi=200 matches the real scans (confirmed via PIL on multiple
    participants' files: 1700x2200px, ~199.9996 DPI isotropic) — not the
    old, apparently-incorrect "~74.5x81.1 anisotropic" figure, and not 300.
    """

    expected_dpi: int = 200
    size_tolerance: float = 0.02


@dataclass
class CropConfig:
    """src/data/crop_manifest.py — crop indexing, verification, QC.

    expected_size_px measured directly from real files (confirmed matching
    the hardcoded boxes in src/cropping/p3/crop_pictures.py and
    p4/crop_p4.py exactly, consistent across participants). D1-D4 differ
    from each other because the drawing page's top row (D1, D2) is shorter
    than the bottom row (D3, D4). crops_dirs is not stored here -- it's
    derived at use time from Config.paths.raw3_dir/raw4_dir, consistent
    with "every path derives from one data root."
    """

    expected_size_px: dict = field(
        default_factory=lambda: {
            "D1": (674, 669),
            "D2": (662, 674),
            "D3": (675, 1016),
            "D4": (664, 1016),
            **{
                f"W{n}_{s}": (368, 118) for n in range(1, 6) for s in ("LH", "RH", "UC")
            },
            **{f"CS{k}": (1342, 174) for k in range(1, 6)},
        }
    )
    ink_threshold: int = 128


@dataclass
class AugmentConfig:
    """Train-time augmentation (Stage D) -- see src/data/transforms.py.

    Translation, brightness/contrast, and light blur only (CLAUDE.md
    Accuracy Strategy): never rotation, affine scale/shear, flips,
    RandomResizedCrop, or elastic transforms.
    """

    enabled: bool = True
    max_translate_px: int = 8
    brightness: float = 0.15
    contrast: float = 0.15
    blur_prob: float = 0.2
    blur_sigma: Tuple[float, float] = (0.1, 0.6)


@dataclass
class FeaturesConfig:
    """Handcrafted features (Stage D) -- see src/features/handcrafted.py.

    px_to_mm derives from IngestConfig.expected_dpi (200, confirmed on the
    real scans), not the nominal 300 dpi in the original brief. Crops are
    unscaled cuts of the scans, so the scan dpi applies to them directly.

    ink_threshold is applied to the background-flattened crop (paper ~255).
    170 rather than CropConfig's 128: on a 60-crop sample of real
    word/cursive crops, 128 fragmented light-ink writers (p90 component
    count 44 vs 21 at 170). Chosen from crop images only, before any model
    result. border_* remove the pre-printed box rules, which sit within
    14 px of the crop edge on the sampled crops; only near-full rows/columns
    inside the edge band are cleared, so drawn lines in the interior survive.

    imputation: "task_family_median" = a crop's missing value is filled with
    the median of the SAME participant's other crops in the same task family
    (never pooled across participants, so no cross-fold leakage). If all of
    that participant's crops in the family are missing, fallback_value is
    used. Every fill is counted in handcrafted_imputation_log.csv.
    """

    px_to_mm: float = 25.4 / IngestConfig.expected_dpi
    ink_threshold: int = 170
    min_component_px: int = 8
    border_band_px: int = 16
    border_line_frac: float = 0.5
    slant_grad_sigma: float = 1.0
    slant_min_grad_frac: float = 0.2
    slant_max_deg: float = 45.0
    slant_bin_deg: float = 1.0
    slant_smooth_bins: int = 5
    slant_refine_deg: float = 5.0
    slant_min_pixels: int = 50
    xheight_profile_frac: float = 0.5
    xheight_merge_gap_px: int = 3
    xheight_min_band_px: int = 3
    skeleton_min_path_px: int = 10
    tremor_window_px: int = 6
    tremor_fine_sigma_px: float = 1.5
    faint_gray_range: Tuple[int, int] = (170, 240)
    erasure_background_ksize: int = 201
    erasure_ink_margin_px: int = 2
    erasure_open_px: int = 9
    empty_space_grid: int = 8
    imputation: str = "task_family_median"
    fallback_value: float = 0.0
    output_subdir: str = "features"


@dataclass
class EmbeddingConfig:
    """Frozen ResNet18 embeddings (Stage D) -- see src/features/embeddings.py.

    device "auto" = "cuda" if torch.cuda.is_available() else "cpu" (resolved
    at run time so importing config never imports torch). weights names a
    torchvision ResNet18_Weights member; None = random init (tests only).
    pca_components is NOT used here: PCA/scalers are fit inside CV folds
    (Stage F) on training participants only.
    """

    batch_size: int = 32
    device: str = "auto"
    weights: Optional[str] = "IMAGENET1K_V1"
    pca_components: int = 64
    output_subdir: str = "embeddings"


@dataclass
class HandwritingEmbeddingConfig:
    """EXPLORATORY handwriting-encoder embeddings (Stage D, optional) -- see
    src/features/embeddings_handwriting.py. Never part of the pre-registered
    ensemble.

    model_name chosen with the thesis author on 2026-10-05:
    microsoft/trocr-base-handwritten (MIT; ViT-B/16 encoder fine-tuned on
    IAM). Its processor squashes every crop to 384x384, destroying absolute
    size and aspect ratio -- the reason this model is exploratory.
    model_revision "main" until pinned; the commit actually loaded is stored
    in every cache file. uninvert=True feeds dark-on-white crops (TrOCR's
    training polarity) when the processed crops are stored inverted.
    """

    model_name: str = "microsoft/trocr-base-handwritten"
    model_revision: str = "main"
    batch_size: int = 16
    device: str = "auto"
    task_families: Tuple[str, ...] = ("word", "cursive")
    uninvert: bool = True
    output_prefix: str = "handwriting"
    output_subdir: str = "embeddings"


@dataclass
class RunnerConfig:
    """One resumable command for pilot and full runs (src/pipeline_runner.py).

    default_steps run in this order for each analysis set (primary first);
    embeddings and handcrafted do not depend on the analysis set and run
    once per subset. A finished step writes a JSON marker under
    results/<state_subdir>/<subset>/; a rerun skips it while its outputs
    exist and its settings match, and refuses on a mismatch (a Deviation,
    never silently rerun). The settings fingerprint hashes the whole Config
    except fingerprint_exclude (machine paths and run-irrelevant sections).
    predict_middle: primary-set runs also score the middle band
    (EVALUATION_PROTOCOL.md section 6.2). decision_file is relative to the
    repo root and must exist, like the protocol-frozen tag, before any run.

    hmm_n_jobs and hmm_threads_per_fit are execution settings, not model
    hyperparameters, which is why they live in this fingerprint-excluded
    section: the CNN-HMM candidate fits (run_hybrid.select_hmm) and the
    refit's restarts (HMMClassifier) run in hmm_n_jobs joblib processes
    (-1 = all cores, 1 = serial), each fit with BLAS/OpenMP limited to
    hmm_threads_per_fit threads on both paths. Every fit has its own
    random_state, so results do not depend on hmm_n_jobs
    (EVALUATION_PROTOCOL.md section 9, Deviation 2; tests/test_parallel_hmm.py).
    """

    default_steps: Tuple[str, ...] = (
        "embeddings",
        "handcrafted",
        "baselines",
        "cnn",
        "cnn_shuffled",
        "hybrid",
        "ensemble",
        "evaluate",
        "permutation",
        "secondary",
        "gradcam",
        "report",
    )
    default_analyses: Tuple[str, ...] = ("primary", "full")
    predict_middle: bool = True
    decision_file: str = "DOCS/decisions/analysis_design.txt"
    state_subdir: str = "pipeline"
    device: str = "auto"
    hmm_n_jobs: int = -1
    hmm_threads_per_fit: int = 1
    fingerprint_exclude: Tuple[str, ...] = (
        "paths",
        "runner",
        "demo",
        "smoke",
        "package",
        "headline",
        "hybrid_v2",
        "per_task_v3",
        "select_v4",
        "signal_v5",
        "drawing_v7",
        "hmm_v9",
        "confident_v10",
        "extreme_v11",
        "score_v12",
        "ensemble_v13",
        "score_v14",
        "ensemble_v15",
        "ensemble_v16",
    )


def _try_mkdir(path: Path) -> bool:
    """Create path (with parents). Return False instead of raising on failure."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except OSError:
        return False


@dataclass
class DemoConfig:
    """Defense demo (src/app/predict.py): one participant's prediction.

    Uses only the fold models for which the participant was in outer
    validation. output_dir is under Config.paths.results_dir (results/demo).
    analysis/subset select the run whose fold models are loaded (subset
    "pilot" = the pilot run). Every live component probability must match
    the stored out-of-fold prediction within match_atol, or the demo
    refuses. n_gradcam crops get Grad-CAM overlays when H4 exists.
    """

    default_model: str = "cnn_hmm"
    output_dir: str = "demo"
    analysis: str = "primary"
    subset: Optional[str] = None
    device: str = "auto"
    n_gradcam: int = 3
    match_atol: float = 1e-4


@dataclass
class SmokeConfig:
    """smoke_test.py: the whole pipeline on a temporary synthetic root.

    n_participants is 24, not 12 (decided with the thesis author
    2026-10-05): 12 leaves ~6 primary training participants per outer fold,
    too few for a stratified inner-validation split. Crop and canvas sizes
    are the real ones divided by size_divisor so a CPU run stays under
    time_budget_s; min_per_class replaces LabelingConfig.min_per_class on
    the synthetic root only. cnn_families are the families the CNN-HMM and
    ensemble need. permutation_n is the N of the stage H permutation tests
    (LR models only). All overrides are restored when the smoke test ends.
    """

    n_participants: int = 24
    epochs: int = 1
    hmm_states: int = 2
    signal_shift: float = 1.0
    size_divisor: int = 4
    min_per_class: int = 2
    pretrained: bool = False
    cnn_families: Tuple[str, ...] = ("word", "cursive")
    hmm_pca: int = 4
    hmm_iter: int = 20
    hmm_restarts: int = 1
    n_real_participants: int = 3
    permutation_n: int = 2
    time_budget_s: float = 300.0


@dataclass
class PackageConfig:
    """Private Kaggle dataset upload (src/utils/package_dataset.py), Stage G.

    Written to <out_dir>/<slug>/ with DATASET's layout so
    EMHA_DATA_ROOT=mount_root works unchanged; manifest path columns in the
    packaged copies are rewritten under mount_root. include_crops adds the
    raw crop folders (needed for handcrafted features); page scans and the
    tabulation export are never copied. Columns whose lowercased name
    contains a forbidden_column_pattern fail the build, except an all-blank
    notes column, which is dropped (decided with the thesis author
    2026-10-06). kaggle_user is the account that owns the private dataset
    (thesis author, 2026-10-19); None = read from KAGGLE_USERNAME or
    kaggle.json. dir_mode is the Kaggle CLI --dir-mode that keeps folders.
    """

    slug: str = "emha-crops"
    title: str = "EMHA handwriting crops"
    license: str = "other"
    include_crops: bool = True
    out_dir: str = "dist"
    mount_root: str = "/kaggle/input/emha-crops"
    kaggle_user: Optional[str] = "edanocyrel"
    dir_mode: str = "zip"
    metadata_files: Tuple[str, ...] = (
        "labels.csv",
        "participants.csv",
        "crop_manifest.csv",
        "processed_manifest.csv",
        "qc_log.csv",
        "folds.csv",
    )
    verbatim_files: Tuple[str, ...] = ("labels.csv", "participants.csv", "folds.csv")
    path_columns: Tuple[str, ...] = ("path", "processed_path")
    forbidden_column_patterns: Tuple[str, ...] = ("name", "email", "note")
    droppable_blank_columns: Tuple[str, ...] = ("notes",)
    never_copy: Tuple[str, ...] = ("questionnaire_export.csv", "raw_manifest.csv")
    tabulation_dir: str = "src/tabulation"


@dataclass
class Config:
    """Master configuration class."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    hmm: HMMConfig = field(default_factory=HMMConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    hybrid_v2: HybridV2Config = field(default_factory=HybridV2Config)
    per_task_v3: PerTaskV3Config = field(default_factory=PerTaskV3Config)
    select_v4: SelectV4Config = field(default_factory=SelectV4Config)
    signal_v5: SignalV5Config = field(default_factory=SignalV5Config)
    drawing_v7: V7Config = field(default_factory=V7Config)
    hmm_v9: HMMV9Config = field(default_factory=HMMV9Config)
    confident_v10: V10Config = field(default_factory=V10Config)
    extreme_v11: V11Config = field(default_factory=V11Config)
    score_v12: V12Config = field(default_factory=V12Config)
    ensemble_v13: V13Config = field(default_factory=V13Config)
    score_v14: V14Config = field(default_factory=V14Config)
    ensemble_v15: V15Config = field(default_factory=V15Config)
    ensemble_v16: V16Config = field(default_factory=V16Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    aggregate: AggregateConfig = field(default_factory=AggregateConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    labeling: LabelingConfig = field(default_factory=LabelingConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    headline: HeadlineConfig = field(default_factory=HeadlineConfig)
    permutation: PermutationConfig = field(default_factory=PermutationConfig)
    gradcam: GradCAMConfig = field(default_factory=GradCAMConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    handwriting_embedding: HandwritingEmbeddingConfig = field(
        default_factory=HandwritingEmbeddingConfig
    )
    demo: DemoConfig = field(default_factory=DemoConfig)
    smoke: SmokeConfig = field(default_factory=SmokeConfig)
    package: PackageConfig = field(default_factory=PackageConfig)

    project_name: str = "INSIDE-OUT"
    version: str = "1.0.0"
    runner: RunnerConfig = field(default_factory=RunnerConfig)

    def ensure_output_dirs(self) -> None:
        """Create only the directories the pipeline is allowed to write to.

        Never creates anything under raw-3Page or raw-4Page (read-only,
        CLAUDE.md Non-Negotiable 2). metadata/processed live under data_root,
        which may itself be read-only (e.g. Kaggle's /kaggle/input); if so,
        this logs a note and skips them instead of raising. results/models
        live under output_root, which is assumed writable.
        """
        metadata_ok = _try_mkdir(self.paths.metadata_dir)
        processed_ok = _try_mkdir(self.paths.processed_dir)
        if not (metadata_ok and processed_ok):
            print(
                f"  NOTE: data_root ({self.paths.data_root}) appears read-only; "
                "metadata/processed were not created — assuming they already "
                "exist or are supplied externally."
            )

        self.paths.results_dir.mkdir(parents=True, exist_ok=True)
        self.paths.models_dir.mkdir(parents=True, exist_ok=True)


config = Config()


DRAWING_CROPS = {
    "draw_circles": (0.0706, 0.2318, 0.4765, 0.5500),
    "draw_dots": (0.5235, 0.2318, 0.9294, 0.5500),
    "draw_person": (0.0706, 0.6273, 0.4765, 0.9455),
    "draw_house": (0.5235, 0.6273, 0.9294, 0.9455),
}

WORD_CROPS = {
    "word_content_left": (0.2529, 0.2000, 0.4706, 0.2655),
    "word_content_right": (0.4765, 0.2000, 0.6941, 0.2655),
    "word_content_upper": (0.7000, 0.2000, 0.9235, 0.2655),
    "word_melancholic_left": (0.2529, 0.2745, 0.4706, 0.3400),
    "word_melancholic_right": (0.4765, 0.2745, 0.6941, 0.3400),
    "word_melancholic_upper": (0.7000, 0.2745, 0.9235, 0.3400),
    "word_optimistic_left": (0.2529, 0.3491, 0.4706, 0.4145),
    "word_optimistic_right": (0.4765, 0.3491, 0.6941, 0.4145),
    "word_optimistic_upper": (0.7000, 0.3491, 0.9235, 0.4145),
    "word_disconnected_left": (0.2529, 0.4236, 0.4706, 0.4891),
    "word_disconnected_right": (0.4765, 0.4236, 0.6941, 0.4891),
    "word_disconnected_upper": (0.7000, 0.4236, 0.9235, 0.4891),
    "word_vibrant_left": (0.2529, 0.4982, 0.4706, 0.5636),
    "word_vibrant_right": (0.4765, 0.4982, 0.6941, 0.5636),
    "word_vibrant_upper": (0.7000, 0.4982, 0.9235, 0.5636),
}

CURSIVE_CROPS = {
    "cursive_01": (0.0765, 0.6318, 0.9235, 0.6909),
    "cursive_02": (0.0765, 0.6955, 0.9235, 0.7545),
    "cursive_03": (0.0765, 0.7591, 0.9235, 0.8182),
    "cursive_04": (0.0765, 0.8227, 0.9235, 0.8818),
    "cursive_05": (0.0765, 0.8864, 0.9235, 0.9455),
}


if __name__ == "__main__":
    print("INSIDE-OUT Configuration")
    print("=" * 40)
    print(f"\nProject: {config.project_name} v{config.version}")

    print("\nPaths:")
    print(f"  data_root:     {config.paths.data_root}")
    print(f"  output_root:   {config.paths.output_root}")
    print(f"  raw3_dir:      {config.paths.raw3_dir}  (READ-ONLY)")
    print(f"  raw4_dir:      {config.paths.raw4_dir}  (READ-ONLY)")
    print(f"  metadata_dir:  {config.paths.metadata_dir}")
    print(f"  processed_dir: {config.paths.processed_dir}")
    print(f"  results_dir:   {config.paths.results_dir}")
    print(f"  models_dir:    {config.paths.models_dir}")

    print("\nData Config:")
    print(f"  image_size: {config.data.image_size}")
    print(
        f"  train/val/test ratio: "
        f"{config.data.train_ratio}/{config.data.val_ratio}/{config.data.test_ratio}"
    )

    print("\nPreprocessing Config:")
    print(f"  background_blur_ksize: {config.preprocessing.background_blur_ksize}")
    print(f"  denoise:               {config.preprocessing.denoise}")
    print(f"  scale_factor:          {config.preprocessing.scale_factor}")
    print(f"  canvas_size:           {config.preprocessing.canvas_size}")
    print(f"  invert:                {config.preprocessing.invert}")
    print(f"  min_crop_size:         {config.preprocessing.min_crop_size}")
    print(f"  blank_threshold:       {config.preprocessing.blank_threshold}")

    print("\nCNN Config:")
    print(f"  backbone:            {config.cnn.backbone}")
    print(f"  use_pretrained:      {config.cnn.use_pretrained}")
    print(f"  trainable_blocks:    {config.cnn.trainable_blocks}")
    print(f"  seq_layer:           {config.cnn.seq_layer}")
    print(f"  num_features:        {config.cnn.num_features}")
    print(f"  dropout_rate:        {config.cnn.dropout_rate}")

    print("\nHMM Config:")
    print(f"  n_states:         {config.hmm.n_states}")
    print(f"  n_iter:           {config.hmm.n_iter}")
    print(f"  covariance_type:  {config.hmm.covariance_type}")
    print(f"  n_restarts:       {config.hmm.n_restarts}")
    print(f"  topology:         {config.hmm.topology}")
    print(f"  pca_components:   {config.hmm.pca_components}")

    print("\nTraining Config:")
    print(f"  batch_size:     {config.training.batch_size}")
    print(f"  epochs:         {config.training.epochs}")
    print(f"  learning_rate:  {config.training.learning_rate}")
    print(f"  weight_decay:   {config.training.weight_decay}")
    print(f"  patience:       {config.training.patience}")
    print(f"  min_delta:      {config.training.min_delta}")
    print(f"  n_folds:        {config.training.n_folds}")
    print(f"  random_state:   {config.training.random_state}")
    print(f"  seed:           {config.training.seed}")
    print(f"  save_best_only: {config.training.save_best_only}")

    print("\nLabeling Config:")
    derived = "(derived from metadata_dir)"
    print(f"  source_csv:           {config.labeling.source_csv or derived}")
    print(f"  output_csv:           {config.labeling.output_csv or derived}")
    print(f"  id_column:            {config.labeling.id_column}")
    print(f"  score_column:         {config.labeling.score_column}")
    print(f"  label_column:         {config.labeling.label_column}")
    print(f"  label_map:            {config.labeling.label_map}")
    print(f"  cutoff:               {config.labeling.cutoff}")
    print(f"  analysis_design:      {config.labeling.analysis_design}")
    print(f"  middle_band_fraction: {config.labeling.middle_band_fraction}")
    print(f"  min_per_class:        {config.labeling.min_per_class}")

    print("\nReport Config:")
    print(f"  n_bootstrap:   {config.report.n_bootstrap}")
    print(f"  item_columns:  {config.report.item_columns}")
    print(f"  reverse_items: {config.report.reverse_items}")

    print("\nEval Config:")
    print(f"  n_bootstrap:     {config.evaluation.n_bootstrap}")
    print(f"  ci_level:        {config.evaluation.ci_level}")
    print(f"  reference_model: {config.evaluation.reference_model}")

    print("\nPermutation Config:")
    print(f"  n_lr:  {config.permutation.n_lr}")
    print(f"  n_cnn: {config.permutation.n_cnn} (full retrains, primary only)")

    print("\nIngest Config:")
    print(f"  expected_dpi:   {config.ingest.expected_dpi}")
    print(f"  size_tolerance: {config.ingest.size_tolerance}")

    print("\nCrop Config:")
    print(f"  expected_size_px: {config.crop.expected_size_px}")
    print(f"  ink_threshold:    {config.crop.ink_threshold}")

    print("\nAugment Config:")
    print(f"  enabled:          {config.augment.enabled}")
    print(f"  max_translate_px: {config.augment.max_translate_px}")
    print(f"  brightness:       {config.augment.brightness}")
    print(f"  contrast:         {config.augment.contrast}")
    print(f"  blur_prob:        {config.augment.blur_prob}")
    print(f"  blur_sigma:       {config.augment.blur_sigma}")

    print("\nFeatures Config:")
    print(f"  px_to_mm:         {config.features.px_to_mm:.5f}")
    print(f"  ink_threshold:    {config.features.ink_threshold}")
    print(f"  min_component_px: {config.features.min_component_px}")
    print(f"  imputation:       {config.features.imputation}")
