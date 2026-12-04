# Wrist-Based Stress Detection: Foundation Model Embeddings vs Classic Features

> Do frozen embeddings from open physiological foundation models beat classic HRV and EDA features
> for stress detection from a wrist sensor, once evaluation is subject-independent, cross-dataset,
> and controlled for window position? And can the winner run on a phone?

Status: protocol locked, pipeline tested on synthetic data, experiments on WESAD not run yet.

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
in the paper are copied from these files.

## Layout

| Path | Content |
| --- | --- |
| `src/wesad.py` | reads wrist signals and labels from WESAD pickles |
| `src/windows.py` | 60 s windows inside one condition |
| `src/features.py` | HRV, EDA, TEMP, ACC and position-only features |
| `src/embed_papagei.py` | frozen PaPaGei-S embeddings per window |
| `src/models.py`, `src/evaluation.py`, `src/stats_tests.py` | classifiers, metrics, statistical tests |
| `src/run_experiments.py` | LOSO, leakage audit, statistics |
| `tests/` | tests on synthetic WESAD-format data (`pytest -q`) |

## Data and licences

- WESAD: Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).
  Introducing WESAD, a multimodal dataset for wearable stress and affect detection. ICMI 2018.
- Wearable Device Dataset from Induced Stress and Structured Exercise Sessions, PhysioNet v1.0.1,
  ODC Attribution License v1.0. https://doi.org/10.13026/he0v-tf17
- PaPaGei: Pillai et al., ICLR 2025. Code and weights under the PaPaGei repository's licence.

Code in this repository: MIT licence.
