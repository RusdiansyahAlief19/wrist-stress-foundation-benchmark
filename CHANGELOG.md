# Changelog

## 2026-12-16 (later)
- Deviation 2: three-class PaPaGei runs use only LR and SVM (RF/XGBoost on 512-d embeddings are too slow).

## 2026-12-16
- Deviation 1: remaining runs use one seed for random forest and XGBoost (about 3 h instead of about 12 h).

## 2026-12-07
- Interim WESAD binary results (classic features, position control) added to `results/`.
- WESAD checksum recorded in `data/checksums.sha256`.
- CITATION.cff, CI workflow, `src/make_tables.py`, Indonesian notes.

## 2026-12-06
- Fix: embedding CSVs lost full precision of window start times, so most windows failed to join
  and were silently imputed. Window times are now written in full, a missing window stops the run,
  and checkpoint names include a hash of the embedding file. PaPaGei results produced before this
  fix are invalid and were not used.

## 2026-12-04
- Per-run checkpoints so interrupted Colab sessions resume.
- Initial pipeline; evaluation protocol locked as `protocol-v1`.
