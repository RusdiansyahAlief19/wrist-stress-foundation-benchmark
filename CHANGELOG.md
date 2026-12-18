# Changelog

## 2026-12-18 (night)
- Phone measurement on a Galaxy Note10+ (`results/exp3_phone_benchmark.json`); README shows the table.
- Android app in `android/` for the phone measurement: a Benchmark screen (load time, latency,
  memory and an output check against x86 for each exported model, saved as JSON) and a Demo screen
  that replays one session of the Wearable Device Dataset. PaPaGei-S is loaded from a file the
  user picks, not bundled.
- `src/app_assets.py` writes the app's inputs and x86 reference outputs; `tests/test_app_assets.py`.
- Workflow `android` builds the APK.
- 0.1.1: `-Pabi=x86_64` builds an APK for the Android Studio emulator; results from an emulator
  are flagged (`is_emulator`) so they are not mistaken for phone measurements.

## 2026-12-18 (evening)
- `src/time_pipeline.py`: feature extraction and PaPaGei preprocessing time per window
  (`results/exp3_pipeline_timing.json`).
- `src/drop_subject_check.py`: post-hoc check without subject f13, whose EDA often drops to near
  zero (`results/exp2_without_f13.json`; largest change in MCC 0.019).
- README: WESAD terms of use and full citation.

## 2026-12-18 (later)
- Cross-dataset test finished (WESAD <-> Wearable Device Dataset, both directions, plus LOSO inside
  the Wearable Device Dataset): `results/exp2_cross_dataset*`. README shows the tables.
- ONNX export of the classic models and of the PaPaGei-S encoder (float32 and int8):
  `results/exp3_onnx_export.json`. The export pads with `Concat` instead of `F.pad`, because ONNX
  Runtime folds `Pad` + `MaxPool` into a `MaxPool` with -inf padding, which changed the embeddings.
- `src/quant_check.py`: effect of int8 on LOSO MCC (`results/exp3_int8_physionet_loso.json`).
- `embed_papagei.py --onnx` computes embeddings with an exported encoder.
- int8 calibration windows are drawn from the PhysioNet window table (`--calibration-cache`),
  so the calibration set can be rebuilt.
- Deviation 4 in `PROTOCOL.md` (quantisation check on the Wearable Device Dataset).
- PhysioNet download, phase labels (Deviation 3) and tests for them.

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
