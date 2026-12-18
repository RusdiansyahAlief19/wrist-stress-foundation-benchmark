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
| Cross-dataset (PhysioNet Wearable Device Dataset) | planned |
| On-device prototype (ONNX, Android) | planned |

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

## Design

- **Data:** WESAD wrist (Empatica E4) signals only; Wearable Device Dataset (PhysioNet) for the
  cross-dataset test. Public data only; nothing is redistributed here.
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

Results go to `results/` as JSON, CSV summaries and per-window predictions. All numbers reported
in the paper are copied from these files. Each result file records the SHA-256 of `PROTOCOL.md`
it was produced under. Data downloads are verified against `data/checksums.sha256`.

## Layout

| Path | Content |
| --- | --- |
| `src/wesad.py` | reads wrist signals and labels from WESAD pickles |
| `src/windows.py` | 60 s windows inside one condition |
| `src/features.py` | HRV, EDA, TEMP, ACC and position-only features |
| `src/embed_papagei.py` | frozen PaPaGei-S embeddings per window |
| `src/models.py`, `src/evaluation.py`, `src/stats_tests.py` | classifiers, metrics, statistical tests |
| `src/run_experiments.py` | LOSO, leakage audit, statistics; resumes from per-run checkpoints |
| `src/make_tables.py` | Markdown tables from a results JSON |
| `results/` | result JSON, summaries and per-window predictions |
| `tests/` | tests on synthetic WESAD-format data (`pytest -q`) |

## Data and licences

- WESAD: Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).
  Introducing WESAD, a multimodal dataset for wearable stress and affect detection. ICMI 2018.
- Wearable Device Dataset from Induced Stress and Structured Exercise Sessions, PhysioNet v1.0.1,
  ODC Attribution License v1.0. https://doi.org/10.13026/he0v-tf17
- PaPaGei: Pillai et al., ICLR 2025. Code and weights under the PaPaGei repository's licence.

Code in this repository: MIT licence.
