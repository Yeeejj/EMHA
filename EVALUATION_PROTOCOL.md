# EMHA Evaluation Protocol

Status: **FROZEN 2026-10-16.** The protocol is frozen by the
git tag `protocol-frozen` on the commit that adds this file. That commit is made
only after labeling is complete and `folds.csv` has been regenerated on the
final labels (section 3). No model may be run on real data before the tag.
Fields marked `[AT FREEZE]` are filled in that commit.

| Item | Value |
|---|---|
| Approved by thesis author | 2026-10-05 (text); revision 1 approved 2026-10-05; revision 2 approved 2026-10-16; revision 3 (pre-freeze, section 4: CNN permutations N = 100 -> 20) approved 2026-10-16 |
| Frozen (tag `protocol-frozen`) | 2026-10-16; the commit carrying the tag `protocol-frozen` (`git rev-list -n 1 protocol-frozen`) |
| Code base at approval | `3e222ff` |

## 1. Question and analysis sets

Binary classification of a participant's emotional state (HAPPY vs SAD) from
offline scanned handwriting and drawings. Labels come verbatim from
`DATASET/metadata/questionnaire_export.csv` via `labels.csv` (never
recomputed).

**Analysis design (B3 decision).** Extreme-groups design, decided from
`labels.csv` score data only, before any model result, in commit `2bb867a`
(2026-10-04, `DOCS/decisions/analysis_design.txt`):

- Middle-band fraction: **0.20** of participants closest to the cutoff (72)
  are set aside (`in_middle_band = True`).
- At decision time: primary set 228 participants (HAPPY 126, SAD 102),
  middle band 57. Final counts on the complete sample (400 labeled
  participants, all `qc_passed`; HAPPY 224, SAD 176): **primary set 320
  (HAPPY 174, SAD 146), middle band 80** (scores 70-74; ties at the band
  edges are split by the labeler's stable sort on participant order).
  Primary-set score ranges: HAPPY [74, 119], SAD [37, 70].

| Set | Definition | Role |
|---|---|---|
| **Primary** | `in_primary_analysis` and QC status `qc_passed` | All headline results |
| **Full sample** | every `qc_passed` participant | Secondary. Baselines required (majority, LR handcrafted, LR embeddings); CNN models optional if compute-limited, and if run, reported in full |

Membership comes from `src.training.splits.analysis_ids`. Participants are
never added or removed based on predictions.

## 2. Unit of analysis and metrics

The unit is the **participant**. Crop-level models (fine-tuned ResNet18,
CNN-HMM) produce crop-level `prob_sad`, aggregated per participant by
`src.training.aggregate.aggregate_crops` with **`mean_prob`** (mean of all of
the participant's crop probabilities). The LR baselines are fit on
participant-level features and output participant probabilities directly.
`pred = SAD` iff `prob_sad >= 0.5`. The threshold is fixed and never tuned.

- **Primary metric:** participant-level **macro-F1**.
- **Also reported:** accuracy, balanced accuracy, precision and recall (per
  class, SAD as positive for ROC), ROC-AUC, confusion matrix, and per-family
  macro-F1 (drawing, word, cursive — each aggregating only that family's
  crops with `mean_prob`).
- **Accuracy is always shown next to the majority baseline.** No accuracy is
  reported without the majority baseline and macro-F1.
- **Majority baseline:** in each outer fold, predict the majority label of
  that fold's training participants (inner train + inner validation).
- **Pooling:** metrics are computed once on the pooled out-of-fold
  participant predictions (each participant predicted exactly once). Per-fold
  values are reported as well, all folds, never only the best.
- `mean_logit` and `majority_vote` aggregation are secondary sensitivity
  analyses only.

Target (not a hypothesis test): primary-set macro-F1 and accuracy >= 0.70.

## 3. Cross-validation

- **Outer CV:** 5 folds from `DATASET/metadata/folds.csv`, one row per
  participant, made by `python -m src.training.splits`: sklearn
  `StratifiedKFold` on the participant table, strata label x `in_middle_band`,
  seed 42 (`TrainingConfig.seed`), over **all labeled participants**. Runners
  filter it to the analysis set at load time.
  - `folds.csv` SHA-256:
    `40403812420cde0e1f7d1980ce02ad0f77c531fdf59aab62b7987ca4b90751bf`
    (400 participants, regenerated with `--force` after labeling was
    complete; the superseded provisional 285-participant file was
    `fdf5a63e03ab22690908e52a4664508a16630daef8bbeb83f00d0471baea7106`).
  - `labels.csv` SHA-256:
    `694d360091e28dc331422cf7171b8e3afcf5dda16545e7ad5b2a9291204d3006`.
- **Inner validation, two fixed mechanisms**, both on outer-train
  participants only:
  - *LR baselines:* C is chosen by stratified 5-fold inner CV (macro-F1) over
    the outer-train participants, then refit on all of them.
  - *CNN models:* `splits.inner_split` holds out a stratified 15% of the
    outer-train participants (seed 42 + fold) for early stopping and Platt
    calibration only.
  - *CNN-HMM:* the same inner-validation participants also select the HMM
    setting (see section 5) before Platt calibration on that set. Selecting
    and calibrating on one set makes the calibration mildly optimistic;
    this is reported as a limitation.

  Nothing is ever fit, selected, or calibrated on outer test participants.
- **Leakage:** `assert_no_leakage(inner_train, inner_val, test)` is called in
  every fold (`CrossValidator.splits`), and each fold's predictions must cover
  exactly its test participants. Scalers and PCA (64 components for
  embeddings) are fit on inner-train participants only.

## 4. Uncertainty and significance

- **Bootstrap CIs:** 2,000 participant-level resamples (with replacement) of
  the pooled out-of-fold predictions; 95% percentile intervals for every
  metric in section 2. Seed 42.
- **Paired comparison vs LR-handcrafted:** for every other model, the
  difference in macro-F1 on the same 2,000 bootstrap resamples (paired by
  participant); report the mean difference and its 95% CI.
- **Permutation tests** (null: no association between handwriting and label).
  In each permutation, within every outer fold, the labels of that fold's
  outer-train participants (for CNN models: inner train + inner validation)
  are shuffled among them (a participant's crops keep one shared label).
  The whole pipeline is retrained, and test participants are scored against
  their **true** labels.
  p = (1 + #{null macro-F1 >= observed}) / (1 + N).
  - LR models: **N = 1,000**, only for the two feature sets that enter the
    ensemble, `lr_handcrafted/all` and `lr_embeddings/concat`. The other LR
    feature sets (per-family, exploratory `lr_handwriting`) get no
    permutation test; they are reported with bootstrap CIs only.
  - CNN models (fine-tuned ResNet18, CNN-HMM) and the ensemble (which
    contains CNN-HMM): **N = 20** full retrains, primary set only (smallest
    p 1/21 = 0.0476). This is the reduced test. Revision 3 (2026-10-16,
    before the tag and before any real result): N reduced from 100 because
    100 full retrains x 3 models (~150-250 GPU-hours) exceeded the available
    GPU budget (Kaggle, ~30 GPU-hours/week). With N = 20, p < 0.05 is
    attainable only if the observed macro-F1 exceeds every null draw.
- Significance level 0.05, two-sided intervals. The primary claim (section 5)
  is the single confirmatory test; all others are reported without
  multiplicity correction and labeled as secondary.

## 5. Models

All hyperparameters live in `src/utils/config.py` at the tagged commit.
Selection uses inner-validation participant macro-F1 only.

| Model | Specification |
|---|---|
| Majority | Training-fold majority label (section 2); prob_sad = training-fold SAD share |
| LR handcrafted | `StandardScaler -> LogisticRegression` on participant-level handcrafted features (`results/features/handcrafted_participant.csv`; graphological, drawing, stroke-level). C from {0.001, 0.01, 0.1, 1, 10} by stratified 5-fold inner CV (macro-F1) on outer-train participants, refit on all of them; `class_weight="balanced"`, `max_iter=5000`. Feature sets: **all** (used in the ensemble), plus drawing / word / cursive only (secondary). |
| LR embeddings | Frozen ImageNet ResNet18 embeddings averaged per participant within each family; **concat** = the three 512-d family means side by side (used in the ensemble), plus each family alone (secondary). `StandardScaler -> PCA -> LogisticRegression`; PCA keeps min(64, smallest inner-train size - 1) components, exact SVD, fit inside every inner and outer training split; same C grid, inner CV and class weights as above. Participant-level model: outputs participant probabilities directly (no crop aggregation). |
| Fine-tuned ResNet18 | 1-channel conv1 from summed pretrained weights; layer3, layer4 and the head trained (earlier layers frozen); AdamW, lr head 1e-3, lr backbone 1e-4, cosine schedule; class-balanced cross-entropy (inverse frequency of the inner-train crops' labels); early stopping on inner-val participant macro-F1, best epoch restored. Head: layer4 -> GAP -> Linear(512, 256) -> ReLU -> Dropout -> Linear(256, 2). One model per task family; crops pooled with `mean_prob`; the three families fused with equal weights (`cnn_head_fused`). |
| CNN-HMM | Word and cursive crops only: layer3 column sequences from the fine-tuned CNN checkpoint of the same fold (no retraining; split IDs asserted equal). Scaler + PCA fit on inner-train frames, per-class GaussianHMM. Setting chosen from n_states {2, 3, 4, 6} x PCA {8, 16, 32} x topology {ergodic, left-right} by inner-val participant macro-F1 (2 restarts per candidate), then refit on inner train with 5 restarts and Platt-calibrated on inner val. Crop probabilities pooled with `mean_prob`; word and cursive participant probabilities fused with **equal weights** (`fuse_task_families`). Drawing (`--include-drawing`) is secondary and never fused. Limitation: the HMMs see features of images the CNN trained on; inner-val selection and calibration mitigate it. |
| **Ensemble (primary)** | Fixed equal-weight mean of participant `prob_sad` from LR handcrafted, LR embeddings, and CNN-HMM fused. No weights learned. |

**Primary claim (confirmatory):** the ensemble's participant-level macro-F1
on the primary set, with bootstrap 95% CI, shown against the majority
baseline, with its paired comparison vs LR-handcrafted and its permutation
p-value (N = 20). Every other model and set is reported in full as
secondary. No model is promoted to the headline after seeing results.

**Exploratory (never part of the ensemble or any confirmatory claim):**
handwriting-encoder embeddings (`microsoft/trocr-base-handwritten`,
`src/features/embeddings_handwriting.py`), evaluated as `lr_handwriting`
(word + cursive participant means, concatenated; same LR pipeline). The
processor resizes crops to 384x384, discarding absolute size.

## 6. Secondary analyses

1. **The other analysis set:** everything above on the full sample (baselines
   required; CNN models optional).
2. **Middle band:** models trained on primary-set training participants
   predict the set-aside middle-band participants of each fold's test set;
   report accuracy and macro-F1 against their export labels, next to the
   majority baseline.
3. **Aggregation sensitivity:** `mean_logit` and `majority_vote` on the
   primary set.

## 7. Rules

1. Nothing is tuned, selected, calibrated, or thresholded on outer test
   folds.
2. Folds, seed, middle band, threshold, aggregation rule, model list, grids,
   and the primary claim are fixed by this protocol.
3. **Pilot:** participants with codes 001-100 (`CVConfig.pilot_id_range`),
   intersected with the analysis set, run on Kaggle as a technical check of
   the pipeline. Pilot metrics are not reported as results. Any change after
   the pilot is a Deviation.
4. **Deviations:** any change after the tag is recorded below, dated, with
   reason and whether any real result had been seen. Original and deviated
   analyses are both reported when both can be run.
5. Report all folds, seeds, models, and sets; never only the best.
6. Never drop participants based on predictions.
7. **Enforced in code:** every runner calls
   `src.utils.protocol_guard.require_frozen_or_synthetic` and refuses to run
   on a real data root until the `protocol-frozen` tag exists. Synthetic
   roots (`src/utils/synthetic.py`, marker file) are always allowed.

## 8. Pre-freeze artifacts

`results/` already holds four Stage C data-quality images made from real
crops on 2026-10-04 (no labels, no model output). They are not results:

| File | SHA-256 |
|---|---|
| `results/qc/contact_sheet_cursive.png` | `e422edb318a46edaf48de63a1d2670a977fc4827eac28adf281a0bc0de5fc562` |
| `results/qc/contact_sheet_drawing.png` | `3153eae464dc6d25cbd2fb50b55e4ec4cade7b1d4459f6a736faab0083a7827f` |
| `results/qc/contact_sheet_word.png` | `db327792f7ad93fb8542623f6f37953d0ab5494eee5447059572b947d30a15fd` |
| `results/qc/preprocess_before_after.png` | `cea1f46daccafc010f9230380224a49ecf85e2c2cab9103b097e440a53893c33` |

A **real result** is any model prediction, metric, or figure derived from real
participants' data. Every such file must post-date the `protocol-frozen` tag.

## 9. Deviations

1. 2026-10-18 — Success criterion raised from primary-set macro-F1 and
   accuracy >= 0.70 to >= 0.75 (both), with 0.80 as a stated stretch goal.
   Reason: the thesis author's target, set with the adviser. No analysis,
   model, fold, band, seed or threshold changes. Real results seen: none
   (results/ held only the section 8 QC images; verified 2026-10-18).
   Clarification, same date: on the pilot (a technical check, never
   reported), permutation tests run for the LR models only
   (`PermutationConfig.pilot_models`); CNN-path tests run on the full run
   only, as in section 4.

2. 2026-10-21 — Implementation only: the CNN-HMM candidate fits
   (`run_hybrid.select_hmm`) and the HMM restarts (`HMMClassifier`) run in
   parallel across CPU cores (joblib, `RunnerConfig.hmm_n_jobs`), and every
   reported run pins BLAS/OpenMP to one thread (`OMP_NUM_THREADS`,
   `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 1, set before Python starts;
   `RunnerConfig.hmm_threads_per_fit` = 1). No change to the grid, restarts,
   seeds, selection rule, calibration, folds, labels or any analysis
   setting: each restart's random_state is seed + restart, and the best
   restart is the first with the highest training log-likelihood (strict >,
   in restart order), in both the serial and the parallel code. Evidence
   (synthetic 40-participant image root, real HMM grid and restarts; commit
   0c29636, re-verified by tests/test_parallel_hmm.py at commit 9a5c0ae):
   with threads pinned, n_jobs = 1 and n_jobs = -1 both reproduce
   the pre-change code (main 19d8d48) bit for bit: run_hybrid
   predictions.csv SHA-256
   5a6c5951b3693cb34db2e48dee28374060d93aa8fde27fd2086aa6a1502a9bfc for all
   three (tests/test_parallel_hmm.py). Without the pin, the pre-change
   code's output depends on the thread count: default threads vs one thread
   differ by at most 5.0e-16 in crop prob_sad, with 0/120 participant
   predictions and 0/15 fold-level macro-F1 values changed. Without the
   environment pin, the branch also differs from the pre-change code, by at
   most 1.1e-16 in crop prob_sad with 0/120 participant predictions and 0/15
   fold-level macro-F1 values changed, which is consistent with it limiting
   each HMM fit to one BLAS/OpenMP thread internally
   (`RunnerConfig.hmm_threads_per_fit` = 1) while the pre-change code does
   not; with the pin, both match bit for bit. This was checked on the
   synthetic root only, not on real data. Reported runs therefore pin
   threads to 1, so results do not depend on the machine's core count.
   Section 7.4 (original and deviated analyses both reported) does not
   apply: under pinned threads the parallel path is bit-identical to the
   serial path, and the pin removes only the thread-count effect described
   above, so no unpinned second run is made. Reason: serial CNN-HMM fitting
   made the full run about 59 compute-hours
   (DOCS/plans/R4.5_full_run_plan.md at commit 0352fb0 (branch
   docs/full-run-plan)). Real results seen: pilot outputs on real data
   exist (section 7.3, technical check, never reported), but no
   pilot metric was read before this change. Because the change leaves
   outputs bit-identical under pinned threads, it cannot have been informed
   by any result.

3. 2026-10-22 — Implementation only: the n_cnn = 20 CNN-path permutation
   draws of the primary set may be computed on more than one machine.
   `python -m src.analysis.permutation --draws START-END` (notebooks:
   `DRAWS`) computes and caches only those draw indices and runs no test;
   `python -m scripts.merge_draws SRC DST` copies one machine's cached
   draws into the other's runs folder and refuses to merge when the two
   `run_config.json` files differ (analysis, seed, folds SHA-256, CNN,
   training, HMM, hybrid, baseline and aggregation settings). The test
   itself (observed value, p, outputs) runs once, after all 20 draws are
   cached, exactly as before. No change to n_cnn, seeds, shuffling, folds,
   labels, models or any analysis setting: each draw is seeded only by
   `permutation_seed(seed, draw, fold)` and cached as its own
   `perm_<draw>.csv`, so which machine computes a draw does not change its
   shuffled labels. As already stated for GPU training, a draw's retrained
   models are not bit-identical across GPU types; the machine and GPU of
   each draw range are recorded in REPRODUCE.md. A machine that computes
   its own embeddings and handcrafted features for its draws (rather than
   reading the main run's) feeds those to the draws' LR and ensemble
   refits; those features differ from the main run's at most by GPU
   floating-point differences (embeddings) and not at all for the CPU
   handcrafted features under the same code. Reason: the 20 draws are
   about 80% of the full run's compute (DOCS/plans/R4.5_full_run_plan.md),
   and running them in turn on one machine did not fit the thesis
   schedule. Real results seen: none from the full run (not started); no
   pilot metric was read before this change.

4. 2026-10-23 — Reporting change: the headline (primary) claim moves from
   the ensemble to the fused CNN-HMM (`cnn_hmm_fused/fused`), the method
   named in the thesis title and in the approved proposal; the ensemble is
   reported as a supporting analysis. This was decided AFTER the full
   run's results were read (results/final/RESULTS.txt, git HEAD 996340d),
   so the rule in section 5 that no model is promoted to the headline
   after results are seen is knowingly broken; the change is disclosed
   here and in the paper. Nothing is recomputed: no model, fold, band,
   seed, threshold, grid, aggregation rule or metric changes, and every
   number is reported exactly as RESULTS.txt prints it. The primary claim
   is now the CNN-HMM's participant-level macro-F1 on the primary set with
   its bootstrap 95% CI, shown against the majority baseline, with its
   paired comparison vs `lr_handcrafted/all` and its permutation p-value
   from the N = 20 retrains already run (sections 4 and 5). The ensemble
   keeps all of its outputs (macro-F1 and CI, paired comparison,
   permutation p) and is reported in full beside the CNN-HMM, as is every
   other model. The change does not favour the headline: on the primary
   set the CNN-HMM's macro-F1 is 0.434 [0.384, 0.486], accuracy 0.534,
   permutation p = 0.7143, against the ensemble's 0.516 [0.462, 0.572],
   0.522, p = 0.4286. Section 7.4 (original and deviated analyses both
   reported) is met: the paper reports both claims. Reason: the thesis
   author designates the CNN-HMM as the proposed system; the ensemble was
   added by this protocol as a combined reference. Real results seen: all
   (the full run is complete).

5. 2026-10-23 — Exploratory analysis added after all results were seen: CNN-HMM v2, a
   task-order hidden Markov model. Each respondent is one sequence of 24 frozen ImageNet
   ResNet18 embeddings (512 values per task image, the cached results/embeddings/
   resnet18_<family>.npz used by lr_embeddings), ordered as on the FINALE form
   (src/data/crop_manifest.py ALL_CELLS: D1-D4, W1_LH ... W5_UC, CS1-CS5). Per outer fold
   (folds.csv, primary set): StandardScaler and PCA fit on the training participants' frames;
   one GaussianHMM per class (diagonal covariance); the setting is chosen from n_states
   {2, 3, 4} x PCA components {8, 16, 32} x topology {ergodic, left_right} by participant
   macro-F1 on the same inner validation split and selection rule as run_hybrid, refit with
   HMMConfig.n_restarts, Platt-calibrated on the inner validation participants; a participant
   is SAD when P(SAD) >= 0.5. v1 (tag cnn-hmm-v1, results/hybrid/) is kept unchanged and
   remains the primary model; v2 is written only to separate v2 paths. Reported: macro-F1, accuracy, balanced accuracy, ROC-AUC with
   2,000-resample bootstrap CIs (seed 42), majority baseline, every fold, the confusion
   matrix, paired macro-F1 differences vs lr_handcrafted/all, lr_embeddings/concat and
   cnn_hmm_fused/fused, and a permutation test with N = 100 label shuffles (full v2 refit per
   draw, permutation_seed(seed, draw, fold) as in src/analysis/permutation.py). v2 is never
   part of the primary claim, is labeled EXPLORATORY everywhere, and is reported whatever its
   result. Reason: v1's left-to-right column sequences carried no information (AUC 0.485),
   while the same frozen features did (lr_embeddings p = 0.008); task order is the only real
   order in offline scans. Real results seen: all (the full run is complete).

6. 2026-10-27 — Exploratory analysis added at the adviser's request, after
   all v1 and v2 results were seen: v3, per-exercise training. Each of the
   24 FINALE exercises (src/data/crop_manifest.py ALL_CELLS: D1-D4,
   W1_LH ... W5_UC, CS1-CS5) is modelled on its own, one image per
   participant, one model per (exercise, outer fold), on the primary set
   and folds.csv. The inner split is run_cnn's (inner_split, 15%, seed
   TrainingConfig.seed + fold, drawn on the true labels) and is the same
   for all 24 exercises in a fold. Per-exercise models: lr_handcrafted_v3
   (the exercise's rows of results/features/handcrafted_crop.csv, fit_lr as
   in run_baselines; imputed values come only from the same participant's
   other crops of that family and are counted and reported), lr_embeddings_v3
   (the exercise's cached frozen ResNet18 embedding, fit_lr with PCA),
   cnn_head_v3 (fine-tuned ResNet18 as in run_cnn, CNNConfig and
   TrainingConfig unchanged, trained on that exercise's crops only) and
   cnn_hmm_v3 (run_hybrid's layer3 column-sequence HMM on that exercise's
   cnn_head_v3 checkpoint, HybridConfig grid unchanged, setting chosen and
   Platt-calibrated on the inner validation participants; drawing
   exercises included). Combinations fixed before any v3 result:
   cnn_head_v3_fused and cnn_hmm_v3_fused, the equal-weight mean of the
   per-exercise probabilities over the drawing, word and cursive exercises,
   over word + cursive (word_cursive, the counterpart of v1's fused
   CNN-HMM) and over all 24 (all24); cnn_hmm_v3_selected, in each outer
   fold the single exercise with the highest inner-validation participant
   macro-F1 of cnn_hmm_v3 (ties in ALL_CELLS order), applied to that
   fold's test participants. The inner validation set is small (about 39
   participants per fold), so the selected exercise may differ between
   folds by chance; this makes cnn_hmm_v3_selected noisy but does not
   involve any test participant. A participant is SAD when P(SAD) >= 0.5.
   Nothing is fit, selected, weighted or calibrated on outer-test
   participants. Reported for every v3 row: macro-F1, accuracy, balanced
   accuracy and ROC-AUC with 2,000-resample bootstrap CIs (seed 42), the
   majority baseline, every fold and the confusion matrix; paired macro-F1
   differences vs lr_handcrafted/all for every row, the all24 row also vs
   cnn_hmm_fused/fused, lr_embeddings/concat, cnn_head_fused/fused and
   cnn_hmm_v2/task_order, and each family row vs the v1 model of the same
   kind and family where it exists. Permutation tests: each per-exercise LR
   model with N = 1,000 (permutation_seed(seed, draw, fold) as in
   src/analysis/permutation.py) and Benjamini-Hochberg FDR (q = 0.05)
   across the 24 exercises within each LR model; one CNN-path test,
   cnn_hmm_v3_fused/all24, with N = 20 full retrains of all 24 exercises,
   run only if 20 x (main cnn step time + main hmm step time), read from
   the run logs before any v3 metric is computed, is at most 25
   GPU-session hours; otherwise no CNN-path test is run and CNN rows report
   bootstrap CIs only. The decision is recorded as an addendum to this
   deviation and committed before evaluation. Per-exercise CNN rows from
   the draws are descriptive only. v1 remains the primary model and v2
   stays exploratory; their outputs are not changed (SHA-256 snapshot of
   the output root before and after, scripts/hash_tree.py); v3 writes only
   to v3 paths, is labeled EXPLORATORY everywhere and is reported in full
   whatever its result. Implementation note: the new PerTaskV3Config
   section is excluded from the pipeline runner's config fingerprint, like
   HybridV2Config, so v1's step markers stay valid. Reason: the adviser
   asked that each exercise be trained and evaluated one by one, to show
   which tasks carry information about the self-reported state. Real
   results seen: all v1 and v2 results; no v3 result exists.

   Addendum (2026-10-28): D2 decided from compute timing only, before any
   v3 metric was computed. Main run: cnn 0.357 h, hmm 0.741 h on NVIDIA
   L4, 12 vCPUs (step totals summed from the Colab logs, timing units
   included: cnn 24.7 s + 1,258.9 s, hmm 79.9 s + 2,588.5 s); projected
   20 draws = 20 x 1.098 h = 21.96 h; budget 25 h; n_cnn_permutations = 20.

7. 2026-11-18 — Exploratory analysis added after all v1, v2 and v3 results
   were seen: v4, exercise selection. Question: does dropping the weak
   exercises and keeping the strong ones help? To avoid choosing exercises
   on the participants they are scored on, the whole selection is repeated
   inside every outer fold (folds.csv, primary set) on that fold's training
   participants only, and v3's outer-test results are never used to choose
   anything. Per fold: each of the 24 exercises (ALL_CELLS) gets a score,
   the mean over lr_handcrafted_v3 and lr_embeddings_v3 of the 5-fold
   out-of-fold ROC-AUC on the training participants (StratifiedKFold,
   shuffle, seed TrainingConfig.seed + fold; fit_lr as in run_baselines);
   rank 1 is the highest score, ties in ALL_CELLS order. The top k are kept
   for k in {1, 3, 6, 12, 24}; top24 keeps all and is the no-removal
   control. Models on the kept exercises: lr_handcrafted_v4 and
   lr_embeddings_v4 (one fit_lr on the kept exercises' features side by
   side, PCA for embeddings), cnn_head_v4 and cnn_hmm_v4 (the equal-weight
   mean of v3's per-exercise test prob_sad over the kept exercises; v3
   trained those models on the same fold's training participants, so
   nothing is retrained and cnn_hmm_v4/top24 equals cnn_hmm_v3_fused/all24).
   A participant is SAD when P(SAD) >= 0.5. Headline, fixed now, before any
   v4 output exists: cnn_hmm_v4/top6 (the CNN-HMM is the thesis method;
   k = 6 is a quarter of the exercises). Everything else is descriptive,
   and no k is chosen after seeing the k curve. Reported: macro-F1,
   accuracy, balanced accuracy and ROC-AUC with 2,000-resample bootstrap CIs
   (seed 42) and the majority baseline for every (model, k); paired
   macro-F1 differences top6 - top24 for each model and headline vs
   cnn_hmm_fused/fused and lr_handcrafted/all; per exercise, the number of
   folds it made the top 6, its mean rank and score; a permutation test of
   the headline with N = 20 draws: in draw k, fold f the training labels are
   shuffled with permutation_seed(seed, k, f), the same shuffle v3's draw k
   used, then ranking, selection and LR refits are redone and the CNN rows
   fuse v3's cached draw k (v3 draws 0-19, D2). v1 stays the primary model;
   v2 and v3 stay exploratory; their outputs are not changed (SHA-256
   snapshot before and after, scripts/hash_tree.py). v4 writes only to v4
   paths, is labelled EXPLORATORY everywhere and is reported in full
   whatever its result. Implementation note: SelectV4Config is excluded from
   the pipeline runner's config fingerprint, like PerTaskV3Config. Reason:
   the author's request to test every exercise one by one, find the weak
   ones and focus on the stronger ones; v3 showed per-exercise results
   near chance with overlapping CIs, so the selection must be honest about
   its own noise. Real results seen: all v1, v2 and v3 results; no v4
   result exists.

8. 2026-11-28 — Exploratory analysis added after all v1-v4 results were
   seen: v5, signal boost. Two new frozen, label-free feature blocks are
   computed for every processed crop: style (channel-wise mean and std of
   ImageNet ResNet18 layer1-layer3 activations, 896 dims) and dinov2
   (DINOv2 ViT-S/14 CLS token and mean patch token, 768 dims; crops
   un-inverted to dark-on-white, long side resized to 434 px with the
   aspect ratio kept, padded with white to a multiple of 14). Feature
   sets: resnet18, style, dinov2 and all_v5 (all three), each the
   per-family participant mean concatenated over drawing, word and
   cursive. Models: lr_v5 (fit_lr with PCA on primary outer-train
   respondents, binary label) and ridge_v5 (StandardScaler, PCA with
   fit_lr's component rule, Ridge with alpha from 1, 10, 100, 1e3, 1e4,
   1e5 chosen by inner 5-fold CV (mean squared error) on all outer-train
   respondents including the middle band, target total_score, inner folds
   stratified on the true labels; predicted scores mapped to P(SAD) by a
   balanced 1-D logistic calibrator fit on the inner out-of-fold
   predictions of outer-train respondents). Same folds.csv, labels.csv,
   seed and 0.5 threshold as v1-v4. Middle-band respondents are used for
   training by ridge_v5 only and are never in a headline metric. Two
   pre-declared headlines, both ridge_v5/all_v5 on the same out-of-fold
   predictions: H1 the primary set; H2 the strict extreme group, the
   lowest 25% and highest 25% of total_score among all labeled
   respondents (25th percentile with method "lower", 75th with method
   "higher", ties kept; every low respondent must be SAD and every high
   respondent HAPPY). Each with bootstrap CIs, the majority baseline,
   paired differences vs lr_embeddings/concat and cnn_hmm_fused/fused on
   the same respondents, and a permutation test (N = 200; total_score and
   label shuffled together among outer-train respondents; statistic
   macro-F1, accuracy p reported alongside), Holm-corrected over H1 and
   H2. All 8 rows (4 feature sets x 2 models) are reported. Descriptive
   extremity curve for ridge_v5/all_v5 and lr_v5/all_v5 at
   boundary_distance >= 0, 3, 8, 13, 18 (from labels.csv only). Nothing
   is fit, selected or calibrated on outer-test respondents. v1 remains
   the primary model; v2-v4 stay exploratory; their outputs are not
   changed (hash_tree snapshot before and after). v5 is the last model
   version before the defense. Reason: v1-v4 showed that only frozen
   features with a linear model rose above chance and that fine-tuned and
   exercise-selected models did not; v5 tests whether richer frozen
   features and the full questionnaire score improve that model, and
   whether it separates clearly happy from clearly sad respondents. Real
   results seen: all v1-v4 results; no v5 result exists.

9. 2026-12-04 — Exploratory analysis added after all v1-v6 results were
   seen: v7, theory-based traits and within-person contrast. Three
   label-free feature blocks are computed once per respondent, with no
   threshold, constant or normaliser fit on the dataset. Ink mask (B1,
   B3): dark-on-white grayscale, Otsu threshold per image, pre-printed box
   rules near the crop edge cleared with the handcrafted rule
   (FeaturesConfig.border_band_px, border_line_frac), components smaller
   than 10 px removed; a crop with no ink gives NaN, counted and logged.
   drawing_proj (20 features per drawing exercise D1-D4, 80 dims) is
   measured on the raw drawing crops under raw-3Page (opened read-only,
   background-flattened as in handcrafted.py, whole crop, never rotated,
   deskewed or resized): ink bounding-box area, width
   and height fractions, centroid x and y, four margins, ink darkness mean
   and std, stroke width (2 x median distance transform on the skeleton),
   skeleton length / bbox diagonal, component and junction counts, fill
   ratio, contour-to-hull perimeter ratio, mirror IoU, principal-axis
   angle and dense-shading share (15 x 15 windows more than 50% ink).
   writing_graph (9 features per word and cursive crop, averaged over the
   right-hand, left-hand and uppercase word cells and over the cursive
   cells, 36 dims) is measured on the raw manual crops (opened read-only,
   background-flattened as in handcrafted.py, never rotated, deskewed or
   resized): baseline slope and residual (lowest ink pixel per column, top
   and bottom 10% trimmed, least squares), slant by vertical-projection
   shear search (-45..45 degrees, 1-degree steps), median and IQR of
   component height, median gap width (empty column runs of at least
   2 px), left margin, ink darkness and stroke width. contrast is computed
   from the existing handcrafted crop features (results/features/
   handcrafted_crop.csv, word and cursive feature columns): right-hand
   minus left-hand, uppercase minus right-hand (each averaged over word
   tasks with both cells), and least-squares slopes across the cursive and
   the right-hand word cells in form order; fewer than 2 pairs or points
   gives NaN. Feature sets: drawing_proj, writing_graph, contrast, theory
   (all three) and v7_all (theory plus the lr_handcrafted/all and
   lr_embeddings/concat features). Missing values are median-imputed
   inside the model pipeline, fit on training respondents only. Models,
   all on primary-set respondents only: lr_v7 (run_baselines.fit_lr, C by
   inner 5-fold CV, PCA only for feature sets with more than 200 columns,
   i.e. v7_all), ridge_v7 (v5's ridge on total_score with StandardScaler,
   PCA with fit_lr's component rule, alpha from 1, 10, 100, 1e3, 1e4, 1e5
   by inner 5-fold CV and a balanced logistic calibrator on the inner
   out-of-fold scores), rf_v7 (random forest, 500 trees, max_features
   sqrt, min_samples_leaf 5, class_weight balanced, random_state 42, no
   tuning) and fused_v7 (fixed equal-weight mean of lr_v7/v7_all and v1
   cnn_hmm_fused/fused out-of-fold P(SAD)). Inner CV folds are stratified
   on the true labels, also inside permutation draws. Same folds.csv,
   labels.csv, primary set, seed and 0.5 threshold as v1-v5; the middle
   band is not used for training, testing or any statistic. One
   pre-declared headline: lr_v7/v7_all on the primary set, statistic
   macro-F1, with accuracy, balanced accuracy and ROC-AUC, 2,000-resample
   bootstrap CIs (seed 42), the majority baseline, every fold, the
   confusion matrix, a permutation test (N = 1,000; labels shuffled among
   outer-train respondents with permutation_seed(seed, draw, fold), test
   labels true; accuracy p reported next to macro-F1 p) and paired
   macro-F1 differences vs lr_embeddings/concat and cnn_hmm_fused/fused.
   All 16 rows (lr_v7, ridge_v7 and rf_v7 on the five feature sets, and
   fused_v7/v7_all_cnnhmm) are reported; every row except the headline is
   descriptive. lr_v7 on drawing_proj, writing_graph and contrast get
   descriptive permutation tests (N = 1,000) with Benjamini-Hochberg q
   across the three. Also descriptive: the 10 largest mean standardized
   coefficients of lr_v7/drawing_proj and lr_v7/writing_graph over the 5
   folds, and per-class mean, SD and Cohen's d of every drawing_proj and
   writing_graph feature on the primary set (written in the report step
   only, never read by any fit or selection). Nothing is fit, selected or
   calibrated on outer-test respondents. v1 remains the primary model;
   v2-v6 stay exploratory and their outputs are not changed (hash_tree
   snapshot before and after; v7 writes only to v7 paths). v7 is the last
   model version. Reason: v1-v6 compared respondents' handwriting and
   drawings against each other with general image features and with
   handcrafted features pooled per task family (lr_handcrafted already
   included a baseline angle, slant, letter height, gap and margin for
   word and cursive crops, and drawing size, centroid, detail and empty
   space; no v1-v6 model input was deskewed). v7 tests whether trait
   definitions from the projective-drawing and graphology literature,
   measured per drawing and per hand, uppercase and cursive group, plus
   contrasts that cancel out part of each respondent's writing style,
   carry a signal for self-reported HAPPY vs SAD. Real results seen: all
   v1-v6 results; no v7 result exists.
   Amended 2026-12-06, before any v7 code read real data: drawing_proj
   reads the raw drawing crops instead of the processed drawings (first
   wording: processed drawings, measured inside the placed-crop region).
   Reason: on synthetic crops, marks 5-7 px across (D2 is the dots
   exercise) fall under the 10-px component cleaning at the processed
   0.44x scale and are erased. Set by V7Config.drawing_source = "raw".
   Amended again 2026-12-06, after the features step and the section 6
   debug check on real crops, before fit: no v7 result exists, no model
   has been fit, and no feature step reads labels (preflight read only the
   class counts). The debug image (respondents 001-004) showed three
   measurement faults, fixed once in the feature code (build note N10):
   (1) printed box-border and guide-rule pieces survived the handcrafted
   edge rule because scanned rules are broken or partly grey (well under
   half of a row or column is ink), so every D3 ink bounding box was the
   whole crop and some word baselines followed the rule; now, within the
   outer 8 px of every crop, ink runs of at least 20 px parallel to the
   edge and components lying wholly inside that band are cleared
   (V7Config.frame_band_px, frame_run_px); (2) most cursive answers wrap
   onto a second line and the single baseline was fitted across both
   lines; now each crop is split into text lines from its smoothed row
   profile (peaks at least 0.25 x crop height apart with prominence at
   least 0.15 x the maximum, separated when the valley between them is at
   most 0.35 x the smaller peak; each component goes to the line holding
   its centre row), the baseline is fitted per line and averaged weighted
   by fitted columns, and gaps are pooled over lines; (3) each baseline
   is refit once without points farther than 0.15 x crop height from the
   first fit, so a short wrapped word or a deep descender does not tilt
   it. All constants are fixed per image, not fit on the data, and set in
   V7Config (line_smooth_px, line_min_sep_frac, line_prominence_frac,
   line_valley_frac, baseline_outlier_frac). The three feature caches are
   recomputed once (--force) and the debug check is repeated before fit.
   No other part of v7 changes.

10. 2026-12-08 — Exploratory analysis added after all v1-v7 results were
   seen, although Deviation 9 named v7 the last model version: v8. The
   author added it after v7 showed that the only above-chance signal came
   from the v1 frozen ResNet18 embeddings and that v7_all diluted it among
   1,848 concatenated columns. v8 changes two things and nothing else: (1)
   block stacking: one logistic regression per cached feature block
   (embeddings of the drawing, word and cursive families, lr_handcrafted
   features, and v7's drawing_proj, writing_graph and contrast blocks,
   each fit as run_baselines.fit_lr), combined by a logistic meta-model
   (L2, C = 1.0, class_weight balanced, not tuned) fit on inner 5-fold
   out-of-fold logits of the training respondents; (2) the 80 middle-band
   respondents are added to the training folds (their folds.csv outer_fold)
   and never to a test set. Test sets are exactly the v1-v7 primary-set
   folds (n = 320). Same folds.csv, labels.csv, seed 42 and 0.5 threshold.
   One pre-declared headline: stack_v8/all7+mb, macro-F1, with accuracy,
   balanced accuracy, ROC-AUC, bootstrap CIs, the majority baseline, a
   permutation test (N = 1,000, labels shuffled within training
   respondents) and paired differences vs lr_embeddings/concat,
   lr_v7/v7_all and cnn_hmm_fused/fused. Three descriptive rows isolate
   each change. v1 remains the primary model; v2-v7 outputs are not
   changed. v8 is the last model version. Real results seen: all v1-v7
   results; no v8 result exists.

11. 2026-12-08 -- Exploratory analysis added after the v1-v7 results were
   seen, although Deviation 10 named v8 the last model version: v9, a
   two-level CNN-HMM that improves v1 (column sequences, Deviation 4) and
   v2 (task order, Deviation 5) and combines them. The author added it to
   return to the thesis method after v1 and v2 reached macro-F1 0.434 and
   0.480. Within-task level (improved v1): left-to-right layer3 column
   sequences of each word and cursive crop, extracted as in v1 but from
   the frozen ImageNet ResNet18 (no fine-tuning). Across-task level
   (improved v2): each respondent's 24 frozen ResNet18 embeddings in
   ALL_CELLS order, as in v2. Both levels get the same three changes: (1)
   residual frames: each cell's frames are z-scored with that cell's mean
   and SD over the fold's outer-train respondents; (2) fixed settings: 4
   states, 16 PCA components, diagonal covariance, left_right topology,
   5 restarts, no grid selection; (3) readout: one GaussianHMM per level
   (per family at the within-task level) is fit without labels on the
   outer-train respondents' sequences, each sequence is described by mean
   state occupancy, expected stay and move counts divided by its length
   minus 1, and the posterior-weighted mean PCA frame per state (75
   values; crop values averaged per respondent and family), and a
   balanced logistic regression (run_baselines.fit_lr, C by inner 5-fold
   CV on the outer-train respondents, no PCA) gives P(SAD) per part
   (across, word, cursive). within = mean of word and cursive; combined =
   mean of within and across; SAD when P(SAD) >= 0.5. Same folds.csv,
   labels.csv, primary set (n = 320), seed 42; middle-band respondents
   are not used. One pre-declared headline: cnn_hmm_v9/combined,
   macro-F1, with accuracy, balanced accuracy, ROC-AUC, 2,000-resample
   bootstrap CIs, the majority baseline, a permutation test (N = 1,000,
   outer-train labels shuffled with permutation_seed; the frozen CNN,
   residual stats and HMMs are label-free and identical under any
   shuffle, so each draw refits the three logistic regressions) and
   paired differences vs cnn_hmm_fused/fused, cnn_hmm_v2/task_order and
   lr_embeddings/concat. Descriptive rows: within, across, and
   combined_raw (no residual step). v1 remains the primary model; v2-v8
   outputs are not changed. v9 is the last model version. Real results
   seen: all v1-v7 results; no v8 or v9 result exists.

12. 2026-12-10 -- Exploratory analysis added after all v1-v7 results were
   seen and after v8 and v9 were built; the v8 and v9 results exist: v10,
   selective classification on the v1 lr_embeddings/concat model. No new
   model is trained. Per outer fold (folds.csv, primary set, n = 320), the
   v1 model is refit exactly as in run_baselines (and must reproduce the
   saved v1 test predictions), and inner 5-fold out-of-fold P(SAD) are
   computed for the outer-train respondents (StratifiedKFold, shuffle,
   random_state 42 + fold, true labels). Confidence is |P(SAD) - 0.5|. For
   a coverage c, the cut-off is the (1 - c) quantile of the outer-train
   inner out-of-fold confidence; test respondents at or above it are
   answered, the rest abstain; answered respondents are SAD when P(SAD) >=
   0.5. Coverages: 1.0, 0.5, 0.3, 0.2, 0.1. One pre-declared headline:
   accuracy on the answered respondents at coverage 0.30, with realized
   coverage, the HAPPY/SAD counts and majority rate of the answered
   respondents, balanced accuracy, macro-F1, per-class recall,
   2,000-resample participant bootstrap CIs and a permutation test (N =
   1,000; outer-train labels shuffled with permutation_seed, outer model,
   inner out-of-fold predictions and cut-off all refit on the shuffled
   labels, answered test respondents scored against true labels).
   Descriptive: the other coverages, a coverage curve (1.0 to 0.1 in steps
   of 0.1), a pooled top-30% variant, and the same pooled method applied
   to the saved predictions of cnn_hmm_fused/fused, lr_v7/v7_all and, if
   they exist, stack_v8/all7+mb and cnn_hmm_v9/combined. Every accuracy is
   reported with its coverage, the answered-set majority rate and the
   full-set accuracy. v1 remains the primary model; v2-v9 outputs are not
   changed. Reason: no version reached the 70% target on all respondents;
   v10 reports how accurate the study's best model is on the respondents
   it is most confident about, which is a reportable quantity only if the
   coverage is fixed in advance. Real results seen: all v1-v9 results; no
   v10 result exists.
   Amended 2026-12-11, after the snapshot and a failed preflight on real
   data, before fit: no v10 output and no v10 number exists. Preflight
   refit v1 lr_embeddings/concat with the unchanged recipe and stopped:
   in fold 0 the test P(SAD) differed from the saved v1 predictions by at
   most 1.1e-7 (e.g. respondent 139: 0.5343576 refit vs 0.5343577 saved),
   above the first tolerance of 1e-9. The difference is floating-point
   noise from newer library versions on Colab, not a different model. The
   reproduction check now requires a max abs difference of at most 1e-5
   per fold AND an identical HAPPY/SAD call (P(SAD) >= 0.5) for every
   test respondent; the max difference per fold is still reported. Set by
   V10Config.reproduce_tol = 1e-5. The recipe (features, folds, seeds,
   model) is unchanged. Approved by the author before the rerun. No other
   part of v10 changes.

13. 2026-12-14 -- Exploratory analysis added after all v1-v10 results were
   seen: v11, extreme groups with the two-level CNN-HMM. Pre-registered:
   every choice below was fixed by the author before any v11 code or
   number existed (plan: DOCS/plans/v11_plan.txt). Extreme set E: all
   labeled respondents ranked by total_score; low = at or below the 0.20
   quantile (numpy "lower"), high = at or above the 0.80 quantile
   ("higher"), ties included (v5 strict_groups rule); every low
   respondent must be SAD, every high respondent HAPPY, and no respondent
   of E may be in the middle band. Fold f (folds.csv unchanged): train =
   every labeled respondent with outer_fold != f (middle band and
   non-extreme respondents included); test = respondents of E with
   outer_fold == f; assert_no_leakage every fold. Headline model
   cnn_hmm_v11/combined: the v9 recipe unchanged (HMMV9Config; frozen
   ImageNet ResNet18 layer3 columns and frozen task embeddings, residual
   frames with training statistics, label-free shared HMM readout, fit_lr
   without PCA per part; within = mean of word and cursive, combined =
   mean of within and across; SAD when P(SAD) >= 0.5), residual variant
   only. Descriptive rows: cnn_hmm_v11/within, cnn_hmm_v11/across and
   lr_v11/emb_concat (the v1 lr_embeddings/concat recipe on the same
   training and test respondents). One pre-declared headline:
   cnn_hmm_v11/combined on E, macro-F1, with accuracy, balanced
   accuracy, ROC-AUC, 2,000-resample bootstrap CIs (seed 42), the
   majority rate of E, every fold, the confusion matrix, a permutation
   test (N = 1,000; training labels shuffled with permutation_seed, the
   three logistic regressions refit on the cached label-free features,
   inner folds stratified on the true labels, test labels true) and a
   paired macro-F1 difference vs lr_v11/emb_concat (descriptive). No
   other tail size, model or threshold is run. v1 remains the primary
   model; v2-v10 outputs are not changed. This is the second
   extreme-groups analysis: v5 H2 (lowest and highest 25%, n = 212)
   reached accuracy 0.547 [0.481, 0.613], p = 0.070, and v11 is
   reported beside it. Reason: the author asked whether the study's
   thesis method separates clearly happy from clearly sad respondents
   better than the whole primary set; accuracy on E describes those
   respondents only, not the sample, and the 0.70 target (Deviation 1)
   was set for the primary set. Real results seen: all v1-v10 results;
   no v11 result exists.

15. 2026-12-22 -- Exploratory analysis added after all v1-v11 results were
   seen (numbered after Deviation 14, the v6 permutation test on
   claude/strength-v6-perm): v12, score regression on stronger frozen
   embeddings. A ridge regression (scaler -> PCA 64 -> RidgeCV) predicts
   total_score, read verbatim from labels.csv and never recomputed; a
   respondent is predicted SAD when the predicted score is at or below
   the label cutoff 72. Labels are not changed. Features: frozen
   torchvision ConvNeXt-Tiny (IMAGENET1K_V1) 768-dim embeddings with the
   v1 input handling, family means concatenated. Test set: the primary
   set (n = 320); fold f trains on every labeled respondent outside the
   fold (middle band included) and tests the primary respondents in it;
   folds.csv unchanged. Headline, fixed now: ridge_v12/convnext_concat.
   Descriptive: ridge_v12/resnet18_concat, lr_v12/convnext_concat,
   lr_v12/resnet18_concat (the 2 x 2 of target and backbone) and the
   paired macro-F1 difference headline - lr_v12/resnet18_concat.
   Permutation test of the headline only, N = 1,000, training
   (score, label) pairs shuffled with permutation_seed(42, k, f).
   Bootstrap CIs (2,000, seed 42) and the majority baseline for every
   row. v1-v11 outputs are not changed (hash_tree snapshot and compare).
   Pre-registration: DOCS/plans/v12_plan.txt. Reason: the author asked
   for a better model version, choosing score regression and a stronger
   backbone together. Real results seen: all v1-v11 results; no v12
   result exists.

16. 2026-12-23 -- Exploratory analysis added after all v1-v12 results were
   seen: v13, a fixed equal-weight ensemble of the two primary-set
   headlines with a permutation signal, lr_v7/v7_all (v7, Deviation 9) and
   ridge_v12/convnext_tiny_concat (v12, Deviation 15). prob_sad = 0.5 x
   each component's out-of-fold P(SAD), read unchanged; SAD at >= 0.5.
   No weight, threshold, component or row is chosen from results; the two
   components were fixed by their own pre-declared headlines. Test set:
   the primary set (n = 320), folds.csv unchanged. Headline, fixed now:
   ens_v13/v7_v12; the components and the paired macro-F1 differences
   against each are descriptive. Permutation test of the headline only,
   N = 1,000, each component refit per draw as in its own runner with
   permutation_seed(42, k, f), the null P(SAD) averaged 50/50. Bootstrap
   CIs (2,000, seed 42) and the majority baseline for every row. v1-v12
   outputs are not changed (hash_tree snapshot and compare).
   Pre-registration: DOCS/plans/v13_plan.txt. Reason: the author asked for
   a version reaching at least 0.60; no design can promise that, and this
   one is reported whatever it gives. Real results seen: all v1-v12
   results; no v13 result exists.

17. 2026-12-24 -- Exploratory analysis added after all v1-v13 results were
   seen: v14, ConvNeXt-Tiny (IMAGENET1K_V1) fine-tuned end to end on
   total_score (verbatim from labels.csv), one model per outer fold shared
   by all task families; last downsampling and last stage trained, the
   rest frozen; Huber loss on the inner-train-standardized score; AdamW
   (backbone 1e-4, head 1e-3), cosine, at most 20 epochs, early stopping
   (patience 4) on inner-validation participant macro-F1 with SAD at a
   predicted score <= 72; project train transform only. Test set: the
   primary set (n = 320); fold f trains on every labeled respondent
   outside it; folds.csv unchanged. Headline, fixed now:
   score_v14/convnext_ft (mean over all crops); per-family rows and the
   paired differences against v13 and v12 are descriptive. Permutation
   test: N = 20 full retrains (minimum p 0.048), training (score, label)
   pairs shuffled with permutation_seed(42, k, f); no p is reported if
   fewer than 20 draws finish. Bootstrap CIs (2,000, seed 42) and the
   majority baseline for every row. v1-v13 outputs are not changed.
   Pre-registration: DOCS/plans/v14_plan.txt. Reason: the author asked for
   a better version after being told v1-v13 all reached 0.57-0.58 and v14
   is expected to as well. Real results seen: all v1-v13; no v14 result.

18. 2026-12-26 -- Exploratory analysis added after all v1-v14 results were
   seen: v15, a fixed equal-weight (1/3 each) ensemble of the stored
   out-of-fold P(SAD) of ridge_v5/all_v5, lr_v7/v7_all and
   ridge_v12/convnext_tiny_concat; nothing is fit for the ensemble.
   Components chosen by a rule stated in DOCS/plans/v15_plan.txt section 2
   (every pre-registered exploratory headline that is a linear model on
   fixed features on the primary set), not by their scores, though all
   scores were known. Test set: the primary set (n = 320); folds.csv
   unchanged. Headline, fixed now: ens_v15/v5_v7_v12; components and the
   paired differences against v13 and each component are descriptive.
   Permutation test: N = 1,000, each component refit as its own runner's
   draw with permutation_seed(42, k, f), test labels true. Bootstrap CIs
   (2,000, seed 42) and the majority baseline for every row. v1-v14
   outputs are not changed. Reason: the author asked for a better version
   reaching at least 0.60 after being told no design can promise it and
   v15 is expected near 0.58. Real results seen: all v1-v14; no v15 result.


19. 2026-12-27 -- Exploratory analysis added after all v1-v15 results were
   seen: v16, a fixed equal-weight (1/5 each) ensemble of the stored
   out-of-fold P(SAD) of lr_handcrafted/all, lr_embeddings/concat,
   ridge_v5/all_v5, lr_v7/v7_all and ridge_v12/convnext_tiny_concat;
   nothing is fit for the ensemble. Components chosen by a rule stated in
   DOCS/plans/v16_plan.txt section 2 (v15's rule widened to every
   pre-registered linear model on fixed features on the primary set,
   primary-protocol baselines included), not by their scores, though all
   scores were known. Test set: the primary set (n = 320); folds.csv
   unchanged. Headline, fixed now: ens_v16/all_linear; components and the
   paired differences against v15 and each component are descriptive.
   Permutation test: N = 1,000, each component refit as its own
   permutation draw with permutation_seed(42, k, f), test labels true.
   Bootstrap CIs (2,000, seed 42) and the majority baseline for every row.
   v1-v15 outputs are not changed. Reason: the author asked for a better
   version after v15 and, told that CLAUDE.md's PROJECT STATUS says no
   further versions without new data and that v16 is expected near
   0.57-0.59, chose to build it anyway. Real results seen: all v1-v15; no
   v16 result.