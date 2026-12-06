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
| WESAD binary, classic features + position control | done ([results](results/exp1_binary_w60_s30.json)) |
| WESAD three-class | running (`scripts/run_all.sh`) |
| PaPaGei-S embeddings (E1) | running |
| Cross-dataset (PhysioNet Wearable Device Dataset) | planned |
| On-device prototype (ONNX, Android) | planned |

## Interim results: WESAD binary (stress vs non-stress)

Wrist signals only, 60 s windows, 1,042 windows from 15 subjects. Best classifier per
representation under leave-one-subject-out (LOSO); 95 % CI by resampling subjects. Generated with
`python src/make_tables.py results/exp1_binary_w60_s30.json`.

| Representation | Best classifier (LOSO) | LOSO MCC [95% CI] | Random-split MCC | Leakage gap |
| --- | --- | --- | --- | --- |
| P0 window position only (no signal) | SVM | 0.973 [0.955, 0.989] | 0.977 | +0.005 |
| F3 all classic features | SVM | 0.862 [0.804, 0.917] | 0.970 | +0.109 |
| F2 EDA + temperature + ACC | SVM | 0.790 [0.656, 0.896] | 0.961 | +0.171 |
| F1 HRV from BVP | Logistic regression | 0.725 [0.641, 0.808] | 0.774 | +0.049 |

Two findings so far:

1. **Random window splits inflate results.** Physiological features gain up to 0.17 MCC when
   windows of the same person appear in both training and test data.
2. **Window position alone beats every physiological feature set, even under LOSO.** In WESAD the
   protocol schedule gives away the label, so any representation has to be compared with this
   position-only control, not only with other features (see Tao et al., 2026).

These are interim numbers; the paper reports the final runs from `results/`.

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
