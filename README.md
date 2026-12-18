# Wrist-Based Stress Detection: Foundation Model Embeddings vs Classic Features

> Do frozen embeddings from open physiological foundation models beat classic HRV and EDA features
> for stress detection from a wrist sensor, once evaluation is subject-independent, cross-dataset,
> and controlled for window position? And can the winner run on a phone?

[![tests](https://github.com/RusdiansyahAlief19/wrist-stress-foundation-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/RusdiansyahAlief19/wrist-stress-foundation-benchmark/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Protocol](https://img.shields.io/badge/protocol-v1%20locked-informational)](PROTOCOL.md)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RusdiansyahAlief19/wrist-stress-foundation-benchmark/blob/main/notebooks/01_wesad_colab.ipynb)

*Independent research project. Indonesian notes: [docs/README_id.md](docs/README_id.md).*

## Status

| Step | State |
| --- | --- |
| Evaluation protocol | locked as git tag [`protocol-v1`](PROTOCOL.md) before any run on real data |
| WESAD binary and three-class, classic features + position control | done |
| PaPaGei-S embeddings (E1) and E1 + classic features | done |
| Sensitivity: windows without overlap | done |
| Cross-dataset (PhysioNet Wearable Device Dataset), both directions | done |
| On-device prototype: ONNX export and CPU checks | done |
| On-device prototype: Android app for the phone measurement ([`android/`](android)) | built |
| On-device prototype: latency and memory on an Android phone (Galaxy Note10+) | done |

## Results on WESAD

Wrist signals only, 60 s windows from 15 subjects. Best classifier per representation under
leave-one-subject-out (LOSO); 95 % CI by resampling subjects; leakage gap = random-split MCC minus
LOSO MCC. Tables generated with `python src/make_tables.py results/<file>.json`.

**Binary (stress vs non-stress), 1,042 windows** (`exp1_binary_w60_s30_papagei_v2.json`)

| Representation | Best classifier (LOSO) | LOSO MCC [95% CI] | Random-split MCC | Leakage gap |
| --- | --- | --- | --- | --- |
| P0 window position only (no signal) | SVM | 0.973 [0.955, 0.989] | 0.977 | +0.005 |
| F3 all classic features | SVM | 0.862 [0.804, 0.917] | 0.970 | +0.109 |
| E1 PaPaGei-S + F3 | XGBoost | 0.813 [0.682, 0.923] | 0.972 | +0.159 |
| F2 EDA + temperature + ACC | SVM | 0.790 [0.656, 0.896] | 0.961 | +0.171 |
| F1 HRV from BVP | Logistic regression | 0.725 [0.641, 0.808] | 0.774 | +0.049 |
| E1 PaPaGei-S embedding | Logistic regression | 0.621 [0.523, 0.719] | 0.720 | +0.099 |

**Three-class (baseline / stress / amusement), 1,042 windows; PaPaGei rows with LR and SVM only**
(`exp1_three_class_w60_s30_papagei_v2.json`)

| Representation | Best classifier (LOSO) | LOSO MCC [95% CI] | Random-split MCC | Leakage gap |
| --- | --- | --- | --- | --- |
| P0 window position only | SVM | 0.979 [0.963, 0.993] | 0.986 | +0.006 |
| F2 EDA + temperature + ACC | SVM | 0.608 [0.507, 0.721] | 0.908 | +0.300 |
| E1 PaPaGei-S + F3 | SVM | 0.582 [0.516, 0.649] | 0.858 | +0.276 |
| F3 all classic features | SVM | 0.560 [0.473, 0.663] | 0.917 | +0.357 |
| F1 HRV from BVP | Logistic regression | 0.352 [0.305, 0.396] | 0.464 | +0.112 |
| E1 PaPaGei-S embedding | SVM | 0.333 [0.271, 0.399] | 0.638 | +0.305 |

**Sensitivity: binary without window overlap, 535 windows** (`exp1_binary_w60_s60.json`)

| Representation | Best classifier (LOSO) | LOSO MCC [95% CI] | Random-split MCC | Leakage gap |
| --- | --- | --- | --- | --- |
| P0 window position only | Random forest | 0.960 [0.937, 0.986] | 0.960 | +0.000 |
| F3 all classic features | Logistic regression | 0.888 [0.834, 0.938] | 0.903 | +0.014 |
| F2 EDA + temperature + ACC | SVM | 0.748 [0.629, 0.859] | 0.906 | +0.158 |
| F1 HRV from BVP | SVM | 0.737 [0.645, 0.827] | 0.780 | +0.043 |

Findings:

1. **Window position alone beats every physiological representation, even under LOSO**, in both
   tasks and without window overlap. In WESAD the protocol schedule gives away the label, so a
   representation has to be compared with this position-only control (see Tao et al., 2026).
2. **Frozen PaPaGei-S embeddings are weaker than classic HRV + EDA features.** In the binary task E1
   is below F3 for every classifier (paired Wilcoxon over subjects, Holm-corrected p ≤ 0.017 for
   LR, SVM and XGBoost; p = 0.12 for random forest). Adding E1 to F3 does not improve on F3.
3. **Random window splits inflate results**, by up to 0.24 MCC (binary) and 0.36 MCC (three-class)
   for physiological features. The gap stays without window overlap (up to 0.18 MCC for EDA features), so it is not
   only caused by overlapping windows.

Random forest and XGBoost use one seed after the first binary run, and three-class PaPaGei runs
use LR and SVM only (deviations 1 and 2 in `PROTOCOL.md`).

## Cross-dataset: WESAD and the Wearable Device Dataset

Trained on all of one dataset, tested on all of the other, nothing fitted on the test dataset
(`exp2_cross_dataset.json`). Wearable Device Dataset (PhysioNet v1.0.1): STRESS sessions,
35 subjects, 1,603 windows (231 stress); phase labels fixed in `PROTOCOL.md` (Deviation 3)
before any run on it. MCC:

| Representation | WESAD → WDD: LR | SVM | RF | XGBoost | WDD → WESAD: LR | SVM | RF | XGBoost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 window position only | -0.325 | -0.240 | -0.111 | -0.215 | -0.757 | -0.163 | -0.356 | -0.183 |
| F1 HRV from BVP | 0.226 | 0.175 | 0.074 | 0.103 | 0.609 | 0.602 | 0.123 | 0.232 |
| F2 EDA + temperature + ACC | 0.257 | 0.255 | 0.264 | 0.178 | 0.471 | 0.444 | 0.277 | 0.347 |
| F3 all classic features | 0.345 | 0.269 | 0.334 | 0.314 | 0.670 | 0.722 | 0.341 | 0.343 |
| E1 PaPaGei-S embedding | 0.089 | 0.074 | 0.098 | 0.092 | 0.042 | 0.067 | 0.067 | 0.091 |
| E1 PaPaGei-S + F3 | 0.274 | 0.294 | 0.200 | 0.252 | 0.247 | 0.038 | 0.146 | 0.181 |

Reference, LOSO inside the Wearable Device Dataset (35 folds): P0 0.295 / 0.446 (LR / SVM),
F3 0.323 / 0.329, F2 0.276 / 0.294, F1 0.205 / 0.196, E1 + F3 0.298 / 0.300, E1 0.132 / 0.162.

Findings:

1. **The position shortcut does not transfer.** P0 is below chance in both directions (AUC 0.11 to
   0.43): the phase order learned from one protocol predicts the opposite label in the other. F3 beats P0 for every
   classifier and direction (McNemar and DeLong, Holm-corrected p < 1e-24).
2. **PaPaGei-S embeddings drop to near chance** (MCC 0.04 to 0.10); their AUC is below F3 for every
   classifier and direction (DeLong, Holm-corrected p ≤ 4.1e-11). Adding them to F3 does not help.
3. **Classic features keep the most signal.** Trained on WESAD, F3 + LR reaches 0.345 on the
   Wearable Device Dataset, about the same as LOSO inside it (0.323).
4. Inside the Wearable Device Dataset, window position again beats every physiological
   representation with SVM (0.446 vs 0.329 for F3; Wilcoxon over subjects, p = 0.64 vs F3).

Subject f13 stays in, as the protocol fixes, although its EDA often drops to near zero (poor
electrode contact). Leaving its test windows out changes every MCC above by at most 0.019
(`exp2_without_f13.json`, post-hoc check).

## Export for the phone (ONNX)

`exp3_onnx_export.json`, `exp3_int8_physionet_loso.json`. Latency: median per 60 s window,
batch 1, one thread, ONNX Runtime on an x86 CPU (not a phone; phone numbers are still to be
measured). Feature extraction and BVP preprocessing are not included.

| Model | File size | Latency | Check against the original |
| --- | --- | --- | --- |
| F3 + logistic regression | 1.8 kB | 0.004 ms | LOSO MCC 0.837, same as scikit-learn (0 of 1,042 windows changed) |
| F3 + SVM | 60 kB | 0.009 ms | LOSO MCC 0.862, same as scikit-learn (0 windows changed) |
| PaPaGei-S encoder, float32 | 20.3 MB | 13.4 ms | cosine to PyTorch ≥ 0.9999998 |
| PaPaGei-S encoder, int8 (static QDQ) | 5.4 MB | 5.1 ms | cosine to float32 median 0.986 (min 0.83, 1,603 windows); LOSO MCC on the Wearable Device Dataset 0.108 vs 0.132 (LR) and 0.129 vs 0.162 (SVM), McNemar p ≥ 0.27 |

Before the model (`exp3_pipeline_timing.json`, Python, one thread, same CPU, 100 windows): the
F3 features take 13.8 ms per window (HRV 6.8 ms, EDA with cvxEDA 6.5 ms, temperature and ACC
0.2 ms) and PaPaGei preprocessing 0.9 ms. So in the classic pipeline the feature extraction, not
the classifier, takes almost all of the time.

ONNX Runtime fuses PaPaGei's zero `Pad` + `MaxPool` into a `MaxPool` that pads with -inf, which
changes the embeddings (cosine to PyTorch down to 0.84 with default graph optimisation).
`src/export_onnx.py` pads with `Concat` instead, which gives the PyTorch output.

## Android app

[`android/`](android) is a small app (Kotlin, Jetpack Compose, ONNX Runtime 1.29.0 for Android)
for the phone measurement the protocol asks for. It has two screens:

- **Benchmark** loads each exported model on the phone and reports the load time, the median and
  90th-percentile latency per 60 s window (10 warm-up runs, then 100 timed runs, batch 1, one
  thread), the memory added (PSS before loading against the maximum during the runs) and the peak
  resident memory of the process. It also checks the phone's outputs against ONNX Runtime on x86:
  the labels of all 1,603 Wearable Device Dataset windows for the classic models, and the cosine
  similarity of 30 embeddings for PaPaGei-S. Results are saved or shared as JSON.
- **Demo** replays subject f14 of the Wearable Device Dataset (54 windows) and classifies each
  window on the phone with F3 + logistic regression trained on WESAD. Its MCC on that session,
  0.343, is close to the 0.345 over all 1,603 windows.

**Phone result** (`results/exp3_phone_benchmark.json`: Samsung Galaxy Note10+, SM-N975F, Exynos 9825,
Android 12, ONNX Runtime 1.29.0, one thread, batch 1, 100 timed runs after 10 warm-up runs, one
run on one phone, thermal status "none" before and after). The classic models gave the same labels
as ONNX Runtime on x86 for all 1,603 windows.

| Model | Latency, median (p90) | Memory added (PSS) | Load time |
| --- | --- | --- | --- |
| F3 + logistic regression | 0.064 ms (0.115) | 2.5 MB | 1.7 ms |
| F3 + SVM | 0.089 ms (0.171) | 0.6 MB | 2.4 ms |
| PaPaGei-S encoder, float32 | 66.6 ms (66.8) | 35.7 MB | 422 ms |
| PaPaGei-S encoder, int8 | 25.9 ms (26.1) | 8.0 MB | 204 ms |

PaPaGei-S float32 matched the x86 embeddings (cosine 1.0). The int8 model differed from the float32
one as on x86 (cosine min 0.828, mean 0.962) and matched the x86 int8 model (cosine min 0.9999).

Features and pulse segments are computed beforehand by `src/app_assets.py`, so the phone runs the
models only and its latencies exclude feature extraction, as in the table above. PaPaGei-S is not
bundled, because its weights come from the PaPaGei authors: copy `papagei_s_window.onnx` and
`papagei_s_window_int8.onnx` from `src/export_onnx.py` to the phone and pick them in the app.

```bash
python src/app_assets.py --cache data/processed/physionet_binary_w60_s30.csv \
  --root data/raw/physionet_wearable --models models
cd android && ./gradlew assembleRelease     # JDK 17+, Android SDK platform 35
```

The APK (`android/app/build/outputs/apk/release/app-release.apk`, arm64-v8a) is signed with the
debug key so that it can be installed directly. `./gradlew assembleRelease -Pabi=x86_64` builds a
version for the Android Studio emulator; the app marks its results as emulator results, because
they come from the PC's processor and are not phone measurements. The `android` workflow builds the same APK on
every change under `android/`.

## Design

- **Data:** WESAD wrist (Empatica E4) signals only; Wearable Device Dataset (PhysioNet) for the
  cross-dataset test. Public data only. No WESAD data and no recordings are redistributed; the
  Android app's assets hold window features, preprocessed pulse segments and downsampled traces
  of Wearable Device Dataset windows, under that dataset's attribution licence.
- **Representations:** position-only control, HRV, EDA/TEMP/ACC, all classic features, frozen
  PaPaGei-S embeddings, and classic + embedding.
- **Evaluation:** leave-one-subject-out with nested tuning; random window split as a leakage audit;
  position-only control under the same folds; cross-dataset in both directions.
- **Statistics:** per-subject Wilcoxon with Holm correction, subject-level bootstrap CIs,
  McNemar and DeLong for cross-dataset tests.

The full protocol is in [PROTOCOL.md](PROTOCOL.md).

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/download_data.sh wesad
python src/run_experiments.py --task binary          # features + LOSO + random split + stats
python src/run_experiments.py --task three_class
```

PaPaGei embeddings (GPU recommended; see `notebooks/01_wesad_colab.ipynb`):

```bash
git clone https://github.com/nokia-bell-labs/papagei-foundation-model papagei
bash scripts/download_data.sh papagei
python src/embed_papagei.py --papagei-dir papagei --weights weights/papagei_s.pt \
  --windows data/processed/wesad_binary_w60_s30.csv --wesad-root data/raw/WESAD \
  --out data/processed/emb_papagei_binary_w60_s30.csv
python src/run_experiments.py --task binary \
  --embedding E1_papagei=data/processed/emb_papagei_binary_w60_s30.csv --tag _papagei
```

Cross-dataset test and export (CPU is enough; WESAD binary features and embeddings must exist):

```bash
bash scripts/download_data.sh physionet
python src/cross_dataset.py --features-only        # PhysioNet window table and features
python src/embed_papagei.py --papagei-dir papagei --weights weights/papagei_s.pt \
  --windows data/processed/physionet_binary_w60_s30.csv --dataset physionet \
  --root data/raw/physionet_wearable --out data/processed/emb_papagei_physionet_w60_s30.csv
python src/cross_dataset.py \
  --embedding-wesad E1_papagei=data/processed/emb_papagei_binary_w60_s30.csv \
  --embedding-physionet E1_papagei=data/processed/emb_papagei_physionet_w60_s30.csv
python src/export_onnx.py --wesad-cache data/processed/wesad_binary_w60_s30.csv \
  --papagei-dir papagei --weights weights/papagei_s.pt \
  --calibration-cache data/processed/physionet_binary_w60_s30.csv
python src/embed_papagei.py --onnx models/papagei_s_window_int8.onnx \
  --windows data/processed/physionet_binary_w60_s30.csv --dataset physionet \
  --root data/raw/physionet_wearable --out data/processed/emb_papagei_physionet_w60_s30_int8.csv
python src/quant_check.py --cache data/processed/physionet_binary_w60_s30.csv \
  --emb-float data/processed/emb_papagei_physionet_w60_s30.csv \
  --emb-int8 data/processed/emb_papagei_physionet_w60_s30_int8.csv
```

Results go to `results/` as JSON, CSV summaries and per-window predictions. All numbers reported
in the paper are copied from these files. Each result file records the SHA-256 of `PROTOCOL.md`
it was produced under. Data downloads are verified against `data/checksums.sha256`.

## Layout

| Path | Content |
| --- | --- |
| `src/wesad.py` | reads wrist signals and labels from WESAD pickles |
| `src/physionet_wearable.py` | reads the Wearable Device Dataset (STRESS sessions) and its phase labels |
| `src/windows.py` | 60 s windows inside one condition |
| `src/features.py` | HRV, EDA, TEMP, ACC and position-only features |
| `src/embed_papagei.py` | frozen PaPaGei-S embeddings per window |
| `src/models.py`, `src/evaluation.py`, `src/stats_tests.py` | classifiers, metrics, statistical tests |
| `src/run_experiments.py` | LOSO, leakage audit, statistics; resumes from per-run checkpoints |
| `src/cross_dataset.py` | cross-dataset test in both directions and LOSO inside the Wearable Device Dataset |
| `src/export_onnx.py`, `src/quant_check.py` | ONNX export, size and latency; effect of int8 on the stress results |
| `src/time_pipeline.py` | time per window of feature extraction and PaPaGei preprocessing |
| `src/drop_subject_check.py` | post-hoc check: cross-dataset results without one subject |
| `src/make_tables.py` | Markdown tables from a results JSON |
| `src/app_assets.py` | inputs and x86 reference outputs for the Android app |
| `android/` | Android app: phone benchmark and demo |
| `results/` | result JSON, summaries and per-window predictions |
| `tests/` | tests on synthetic WESAD-format data (`pytest -q`) |

## Data and licences

- WESAD: Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).
  Introducing WESAD, a multimodal dataset for wearable stress and affect detection. ICMI 2018,
  400-408. https://doi.org/10.1145/3242969.3242985 . Scientific, non-commercial use only, with
  credit to the dataset owners (terms on the dataset page).
- Wearable Device Dataset from Induced Stress and Structured Exercise Sessions, PhysioNet v1.0.1,
  ODC Attribution License v1.0. https://doi.org/10.13026/he0v-tf17 . Article: Hongn, A., Bosch, F.,
  Prado, L. E., Ferrández, J. M., & Bonomini, M. P. (2025). Wearable physiological signals under
  acute stress and exercise conditions. Scientific Data, 12(1). https://doi.org/10.1038/s41597-025-04845-9
- PaPaGei: Pillai et al., ICLR 2025. Code and weights under the PaPaGei repository's licence.
- Fonts in the app: Anton and Hanken Grotesk, SIL Open Font License 1.1
  (`android/app/src/main/assets/licenses/`).

Code in this repository: MIT licence.
