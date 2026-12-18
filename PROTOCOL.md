# Evaluation protocol (v1)

This file is locked with the git tag `protocol-v1` before any model is trained on real data.
Every result file stores the SHA-256 of this file (`meta.protocol_sha256`), so any later change is
visible. Changes after the lock are allowed only as dated entries under *Deviations* and must be
reported in the paper.

## Research question

Do frozen embeddings from open physiological foundation models beat classic HRV and EDA features for
stress detection from a wrist-worn sensor, when evaluated subject-independently, across datasets, and
against a window-position-only control? Is the best model light enough to run on a phone?

## Data

- **Signals:** Empatica E4 wrist only: BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz, ACC 32 Hz. Chest signals are
  never read.
- **WESAD** (Schmidt et al., ICMI 2018), 15 subjects (S2-S11, S13-S17). Labels: 1 baseline,
  2 stress (TSST), 3 amusement. Meditation (4), transient (0) and 5-7 are dropped.
- **Wearable Device Dataset** (PhysioNet, v1.0.1, ODC-By 1.0), STRESS sessions: cross-dataset test
  only. The mapping of its protocol phases to stress / non-stress is written here (Deviations, dated)
  after reading its documentation and **before** any model is evaluated on it.
- Raw data is never committed; `scripts/download_data.sh` downloads it and verifies SHA-256.

## Tasks

| Task | Classes | Primary |
| --- | --- | --- |
| `binary` | stress (2) vs non-stress (1 + 3) | yes |
| `three_class` | baseline / stress / amusement | secondary |

## Windows

- 60 s windows, 30 s step. A window is kept only if all its label samples are one condition, so no
  window crosses a condition boundary.
- Sensitivity analysis: 60 s step (no overlap).
- Fold boundaries are always between subjects in subject-wise schemes, so overlapping windows of one
  subject never sit on both sides of a split.

## Representations

| Code | Representation | Input |
| --- | --- | --- |
| P0_position | elapsed time since recording start (s) and its fraction of the session | none |
| F1_hrv | HR, time-domain HRV (NN mean/median/SD/IQR/MAD/min/max, RMSSD, SDSD, pNN50, pNN20, CVNN, CVSD), Poincare SD1, SD2, SD1/SD2, HF power 0.15-0.40 Hz, beat count. Peaks: NeuroKit2 Elgendi with artifact correction; RR kept in 300-2000 ms. LF and LF/HF are **not** used: 60 s is too short for LF (Task Force 1996) | BVP |
| F2_eda_temp_acc | EDA level stats and slope; tonic/phasic from cvxEDA (NeuroKit2); SCR count and amplitudes; TEMP stats and slope; ACC per-axis mean/SD and magnitude stats | EDA, TEMP, ACC |
| F3_classic_all | F1 + F2 | all |
| E1_papagei | PaPaGei-S, frozen: Chebyshev II 0.5-12 Hz, six 10 s segments, z-score, resample to 125 Hz, mean of the 512-d segment embeddings | BVP |
| E2_pulseppg | Pulse-PPG, frozen, only if its weights are public by the time E1 is done | BVP |
| E3_tsfm | Chronos-2 or MOMENT, frozen, per channel then concatenated | all |
| C_<E>+F3 | F3 + embedding | all |

Every window uses only its own samples. No step uses labels or other subjects' data.

## Classifiers and tuning

- Logistic regression, RBF-SVM, random forest, XGBoost. Each is `Pipeline(median imputer ->
  standard scaler -> classifier)`, fitted on training data of each fold only.
- Hyperparameters: `GridSearchCV` with MCC scoring, inner `GroupKFold(5)` over **training subjects
  only** (nested). Grids are in `src/models.py`.
- Decision threshold fixed at the classifier default; never tuned.
- Random forest and XGBoost: seeds 0-4, results averaged. LR and SVM: seed 0. (Reduced to seed 0
  only in later runs, see Deviation 1.)

## Evaluation schemes

1. **LOSO** on WESAD (15 folds): main result.
2. **Leakage audit:** random window split, stratified 5-fold, with the naive inner split by window.
   The gap `MCC_random - MCC_loso` is reported for every representation and classifier.
3. **Position control:** P0 under the same LOSO folds. A representation is called informative only if
   it beats P0. LOSO MCC is also reported separately for the two WESAD protocol orders
   (stress first / amusement first, detected from the labels).
4. **Cross-dataset:** train on all of WESAD, test on the Wearable Device Dataset, and the reverse.
   No adaptation on the test set.

## Metrics

- Primary: MCC. Supporting: macro-F1, AUC (one-vs-rest macro for three classes), balanced accuracy.
- LOSO: pooled over all test windows, and per subject (mean and SD across subjects).

## Statistics

- LOSO: paired two-sided Wilcoxon signed-rank on per-subject MCC (15 pairs), against P0 and against
  F3, Holm correction across comparisons within each classifier.
- 95 % CI: percentile bootstrap, 1,000 resamples of **subjects** (not windows).
- Cross-dataset: McNemar on predictions, DeLong on AUC (`src/stats_tests.py`).
- Significance level 0.05 after correction.

## Mobile prototype

Export the lightest well-performing model to ONNX (float32 and int8). Report file size, latency per
window and peak memory on one Android phone, and LOSO MCC after quantisation.

## Fixed after the lock

Task definitions, labels, window length and step, folds, primary metric, statistical tests.

## Deviations

1. **2026-12-07: one seed instead of five for random forest and XGBoost** in all runs after the
   first WESAD binary run (classic features + position control), to cut compute time on free
   Colab. In that completed five-seed run, the standard deviation of LOSO MCC across seeds was at
   most 0.010 for every representation and classifier (`MCC_seed_sd` in
   `results/exp1_binary_w60_s30.json`), so one seed changes the conclusions very little.
   For paired comparisons on binary, seed 0 of the five-seed run can be selected from its
   predictions file (column `seed`). Result files written after this edit record the SHA-256 of
   this edited file; the locked protocol is the git tag `protocol-v1`.
2. **2026-12-16: three-class PaPaGei runs use only logistic regression and SVM.** With real
   512-dimensional embeddings, random forest and XGBoost took 30 to 65 minutes per LOSO run on
   free Colab (nested tuning, 15 folds), which made the secondary three-class task with embeddings
   impractical. The binary task (primary) keeps all four classifiers. Earlier time estimates were
   based on a faulty embedding file and were too low.
3. **2026-12-18: Wearable Device Dataset (PhysioNet v1.0.1): phase labels and cross-dataset
   details.** Written after reading the dataset's `README.txt`, `data_constraints.txt`,
   `Stress_Level_v1.csv`, `Stress_Level_v2.csv` and the authors' notebook `Wearable_Dataset.ipynb`
   (its protocol figures and the tag intervals it shades as stress), and **before any model was
   trained or evaluated on this dataset**.
   - *Sessions:* `STRESS` folder only. Button presses in `tags.csv` are numbered 1..n in time
     order; times are relative to the session start (first row of each signal file).
   - *Version 1* (S01-S18, 13 presses): baseline = presses 1-2; Stroop 3-4; first rest 4-5;
     TMCT 5-6; second rest 6-7; real opinion 7-8; opposite opinion 9-10; subtraction 11-12.
     Press 13 and the gaps 2-3, 8-9, 10-11 (instructions, self-reports) are not used.
   - *Version 2* (f01-f18, 9 presses): baseline = the last 180 s before press 1 (the version 1
     baseline length; the version 2 figure gives no baseline length, and in some sessions more
     than 30 minutes of recording come before press 1); TMCT 2-3; first rest 3-4; real opinion
     4-5; opposite opinion 6-7; second rest 7-8; subtraction 8-9. Gaps 1-2 and 5-6 are not used.
   - *Labels:* stress = Stroop, TMCT, real opinion, opposite opinion, subtraction (the intervals
     the authors' notebook marks as stress). Non-stress = baseline, first rest, second rest.
     Windows follow the WESAD rule (60 s, step 30 s, inside one segment), so the 30 s tasks give no
     windows and stress windows come from Stroop and TMCT. Only the binary task is used.
   - *Subjects:* f07 is excluded (sensors for PPG and temperature covered, `data_constraints.txt`).
     S02: signals are cut at 1548 s, where the duplicated copy starts (EDA row 6,195 in
     `data_constraints.txt`); all its presses are before 1297 s. f14: the baseline is the last
     180 s of `f14_a`, the other segments come from `f14_b`; both files are placed on one time
     line and the gap between them stays empty. f13 is kept, because `data_constraints.txt` lists
     no problem for it. This gives 35 subjects. Same device and units as WESAD; no rescaling.
   - *Cross-dataset schemes:* (a) train on all WESAD binary windows (60 s, step 30 s), test on all
     PhysioNet windows; (b) the reverse. Hyperparameters by `GridSearchCV` with `GroupKFold(5)` over
     the training dataset's subjects; imputer and scaler fitted on the training dataset only;
     nothing is fitted on the test dataset. All four classifiers, seed 0. Representations P0, F1,
     F2, F3, E1 and C_E1+F3 (PhysioNet E1 extracted with the same code and weights as WESAD).
   - *Reference (added):* LOSO within PhysioNet (35 folds) with logistic regression and SVM only,
     for the same compute reason as Deviation 2, to show how much is lost by changing dataset.
   - *Metrics and tests:* MCC (primary), AUC, macro-F1 and balanced accuracy on the test dataset;
     95 % CI by bootstrap over test subjects. McNemar and DeLong for E1 vs F3, C_E1+F3 vs F3 and
     F3 vs P0, per classifier and direction, Holm-corrected over these three comparisons.
     PhysioNet LOSO: paired Wilcoxon with Holm, as for WESAD.
4. **2026-12-18: mobile prototype, quantisation check.** Written after the ONNX export. The classic
   models (F3 with logistic regression or SVM) are exported in float32 only: they are 1.8 kB and
   60 kB, and their ONNX LOSO MCC equals the scikit-learn one. int8 is applied to the PaPaGei-S
   encoder (ONNX Runtime static QDQ, per-channel weights), calibrated on 30 unlabelled windows of
   the Wearable Device Dataset drawn with seed 0. "LOSO MCC after quantisation" is measured with
   E1 on the Wearable Device Dataset (35 folds, logistic regression and SVM, McNemar against
   float32), not on WESAD, because the WESAD raw signals were not in the environment that ran the
   export. Latency is first measured on an x86 CPU with one thread; the phone measurement was
   made later (2026-12-18) on one phone, see `results/exp3_phone_benchmark.json`.
