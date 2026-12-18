# Changelog

## 2026-12-18
- All WESAD runs finished: binary and three-class with PaPaGei-S, and the no-overlap sensitivity
  run. Result files added to `results/`; README shows the final tables.
- `run_all.sh` fetches WESAD itself after a Colab runtime reset (from Drive if a copy is there, else
  the official link), so the no-overlap run no longer fails on a missing `S2.pkl`.
- `run_all.sh` ends with `FINISHED WITH ERRORS: ...` and exit code 1 when a step fails, instead of
  always `ALL DONE`; the progress cell lists the failed steps with their error line.
- PaPaGei model and weights are set up only while an embedding file is missing.
- Feature caches are written to a temporary file and then renamed.
- PaPaGei-S weights checksum committed to `data/checksums.sha256`.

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
