#!/usr/bin/env bash
# Run every remaining WESAD experiment in order, skipping finished ones. Safe to start again at any
# time: finished result files are skipped and unfinished ones resume from per-run checkpoints.
#
#   DRIVE_DIR=/content/drive/MyDrive/stress-research bash scripts/run_all.sh
#
# Designed to run in the background (see notebook cell "Run everything in the background"), so a
# browser or network drop does not stop it. Progress: tail -f "$DRIVE_DIR/logs/run_all.log"
set -uo pipefail
# Deviation 1 (PROTOCOL.md): random forest and XGBoost use seed 0 only in the remaining runs.
# For the original five seeds: SEEDS="0 1 2 3 4" bash scripts/run_all.sh
SEEDS="${SEEDS:-0}"
cd "$(dirname "$0")/.."
: "${DRIVE_DIR:?set DRIVE_DIR}"
PROC="$DRIVE_DIR/processed"; RES="$DRIVE_DIR/results"
PAPAGEI_DIR="${PAPAGEI_DIR:-/content/papagei}"
mkdir -p "$PROC" "$RES" weights
export PYTHONWARNINGS=ignore

FAILED=()
step() { echo; echo "=== $(date '+%F %T') $*"; }
fail() { step "FAILED $1"; FAILED+=("$1"); }
run_exp() {  # run_exp <stem> <args...>
  local stem="$1"; shift
  if [ -f "$RES/$stem.json" ]; then step "skip $stem (done)"; return 0; fi
  step "run $stem"
  python src/run_experiments.py --cache-dir "$PROC" --out-dir "$RES" "$@" --seeds $SEEDS ${EXTRA_ARGS:-} || { fail "$stem"; return 1; }
}

# Raw WESAD is read only to build a feature cache or an embedding file that is not on Drive yet.
# After a runtime reset it is gone from local disk, so fetch it here instead of relying on a notebook cell.
WESAD_SUBJECTS="2 3 4 5 6 7 8 9 10 11 13 14 15 16 17"
wesad_ok() { local s; for s in $WESAD_SUBJECTS; do [ -f "data/raw/WESAD/S$s/S$s.pkl" ] || return 1; done; }
need_raw() {
  local f
  for f in wesad_binary_w60_s30.csv wesad_three_class_w60_s30.csv wesad_binary_w60_s60.csv \
           emb_papagei_binary_w60_s30_v2.csv emb_papagei_three_class_w60_s30_v2.csv; do
    [ -f "$PROC/$f" ] || return 0
  done
  return 1
}
get_wesad() {
  wesad_ok && return 0
  step "get WESAD (not on this runtime; about 2.5 GB, a few minutes)"
  rm -rf data/raw/WESAD                       # a half-finished unzip from an earlier runtime
  local try
  for try in 1 2; do
    # first try: a copy on Drive if there is one; second try: always the official link
    if [ "$try" = 1 ] && [ ! -f data/raw/WESAD.zip ] && [ -f "$DRIVE_DIR/WESAD.zip" ]; then
      cp "$DRIVE_DIR/WESAD.zip" data/raw/WESAD.zip
    fi
    CURL_OPTS="-sS" bash scripts/download_data.sh wesad && wesad_ok && { echo "WESAD ready"; return 0; }
    # broken zip (interrupted download): start clean once more; after the second try keep it for a look
    [ "$try" = 1 ] && rm -rf data/raw/WESAD.zip data/raw/WESAD
  done
  return 1
}

step "START run_all"
mkdir -p data/raw
if need_raw; then get_wesad || fail "get WESAD"; fi

# 1. classic features + position control
run_exp exp1_binary_w60_s30 --task binary
run_exp exp1_three_class_w60_s30 --task three_class

# 2. PaPaGei-S embeddings (model and weights are needed only while an embedding file is missing)
setup_papagei() {
  if [ ! -d "$PAPAGEI_DIR" ]; then
    git clone -q --depth 1 https://github.com/nokia-bell-labs/papagei-foundation-model "$PAPAGEI_DIR"
  fi
  [ -f weights/papagei_s.pt ] || cp "$DRIVE_DIR/papagei_s.pt" weights/papagei_s.pt 2>/dev/null || true
  bash scripts/download_data.sh papagei && cp data/checksums.sha256 "$DRIVE_DIR/checksums.sha256"
  [ -f "$DRIVE_DIR/papagei_s.pt" ] || cp weights/papagei_s.pt "$DRIVE_DIR/papagei_s.pt"
}
if [ ! -f "$PROC/emb_papagei_binary_w60_s30_v2.csv" ] || [ ! -f "$PROC/emb_papagei_three_class_w60_s30_v2.csv" ]; then
  setup_papagei
fi
# Deviation 2 (PROTOCOL.md): on 512-d embeddings, random forest and XGBoost take 1 to 2 hours per run
# (nested tuning x 15 folds), so for the secondary three-class task only LR and SVM are run.
for task in binary three_class; do
  emb="$PROC/emb_papagei_${task}_w60_s30_v2.csv"
  if [ ! -f "$emb" ]; then
    step "extract PaPaGei embeddings ($task)"
    python src/embed_papagei.py --papagei-dir "$PAPAGEI_DIR" --weights weights/papagei_s.pt \
      --windows "$PROC/wesad_${task}_w60_s30.csv" --wesad-root data/raw/WESAD --out "$emb.tmp" \
      && mv "$emb.tmp" "$emb" || fail "extract PaPaGei embeddings ($task)"
  fi
  if [ "$task" = "three_class" ]; then MODELS_ARG="--models LogisticRegression SVM"; else MODELS_ARG=""; fi
  run_exp "exp1_${task}_w60_s30_papagei_v2" --task "$task" --embedding "E1_papagei=$emb" --tag _papagei_v2 $MODELS_ARG
done

# 3. sensitivity: no window overlap
run_exp exp1_binary_w60_s60 --task binary --step 60

# 4. cross-dataset: WESAD <-> Wearable Device Dataset (PhysioNet), PROTOCOL.md Deviation 3
if [ -f "$RES/exp2_cross_dataset.json" ]; then
  step "skip exp2_cross_dataset (done)"
else
  step "run exp2_cross_dataset"
  PN=data/raw/physionet_wearable
  EMB_PN="$PROC/emb_papagei_physionet_w60_s30.csv"
  { bash scripts/download_data.sh physionet \
    && python src/cross_dataset.py --physionet-root "$PN" --cache-dir "$PROC" --features-only \
    && { [ -f "$EMB_PN" ] || { setup_papagei && python src/embed_papagei.py --dataset physionet --root "$PN" \
           --papagei-dir "$PAPAGEI_DIR" --weights weights/papagei_s.pt \
           --windows "$PROC/physionet_binary_w60_s30.csv" --out "$EMB_PN.tmp" && mv "$EMB_PN.tmp" "$EMB_PN"; }; } \
    && python src/cross_dataset.py --physionet-root "$PN" --cache-dir "$PROC" --out-dir "$RES" \
         --embedding-wesad "E1_papagei=$PROC/emb_papagei_binary_w60_s30_v2.csv" \
         --embedding-physionet "E1_papagei=$EMB_PN"; } || fail exp2_cross_dataset
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
  step "FINISHED WITH ERRORS: ${FAILED[*]} (the error message is above the FAILED line)"
  exit 1
fi
step "ALL DONE"
