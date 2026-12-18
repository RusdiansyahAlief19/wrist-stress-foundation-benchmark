#!/usr/bin/env bash
# Download the public data used in this project into data/raw/ (never committed to the repo).
#   bash scripts/download_data.sh wesad        # WESAD, ~2.5 GB zip (Schmidt et al. 2018)
#   bash scripts/download_data.sh physionet    # Wearable Device Dataset v1.0.1, STRESS sessions (ODC-By 1.0)
#   bash scripts/download_data.sh papagei      # PaPaGei-S weights (Zenodo record 13983110, BSD-3-Clause-Clear code)
#
# Checksums: the first download records SHA-256 hashes in data/checksums.sha256; commit that file.
# Every later download is verified against it, so a changed upstream file is detected.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw weights
SUMS=data/checksums.sha256
touch "$SUMS"

check() {  # check <file>
  local f="$1"
  if grep -q "  $f\$" "$SUMS"; then
    grep "  $f\$" "$SUMS" | sha256sum -c --quiet - 2>/dev/null || {
      echo "ERROR: checksum mismatch for $f: size $(stat -c %s "$f") bytes, sha256 $(sha256sum "$f" | cut -c1-16)..., expected $(grep "  $f\$" "$SUMS" | cut -c1-16)..."
      exit 1; }
  else
    sha256sum "$f" >> "$SUMS"
    echo "recorded checksum of $f in $SUMS (commit this file)"
  fi
}

case "${1:-}" in
  wesad)
    # Official link from the WESAD page (https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html)
    [ -f data/raw/WESAD.zip ] || curl -fL ${CURL_OPTS:-} -o data/raw/WESAD.zip "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
    check data/raw/WESAD.zip
    [ -d data/raw/WESAD ] || unzip -q data/raw/WESAD.zip -d data/raw/
    ;;
  physionet)
    # STRESS sessions + documentation of the Wearable Device Dataset v1.0.1, from PhysioNet's open
    # mirror on AWS (s3://physionet-open), checked against the dataset's own SHA256SUMS.txt
    base=https://physionet-open.s3.amazonaws.com/wearable-device-dataset/1.0.1
    d=data/raw/physionet_wearable
    mkdir -p "$d"
    [ -f "$d/SHA256SUMS.txt" ] || curl -fsSL -o "$d/SHA256SUMS.txt" "$base/SHA256SUMS.txt"
    check "$d/SHA256SUMS.txt"
    awk '{print $1"  "$2}' "$d/SHA256SUMS.txt" | grep -v -e '/AEROBIC/' -e '/ANAEROBIC/' > "$d/.stress_sums"
    awk '{print $2}' "$d/.stress_sums" | while read -r f; do
      [ -f "$d/$f" ] || { mkdir -p "$d/$(dirname "$f")"; curl -fsSL -o "$d/$f" "$base/$f"; }
    done
    ( cd "$d" && sha256sum -c --quiet .stress_sums ) && echo "PhysioNet STRESS files: SHA-256 ok"
    ;;
  papagei)
    [ -f weights/papagei_s.pt ] || curl -fL -o weights/papagei_s.pt \
      "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1"
    check weights/papagei_s.pt
    ;;
  *)
    echo "usage: $0 {wesad|physionet|papagei}"; exit 1 ;;
esac
