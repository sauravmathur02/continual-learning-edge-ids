#!/usr/bin/env bash
# Step 10: build the Edge Impulse C++ library with example-standalone-inferencing-linux
# and classify one held-out flow per class. Run inside WSL Ubuntu:
#   bash "/mnt/d/Projects/Continual Learning System for Adaptive Edge Intrusion Detection Without Catastrophic Forgetting/scripts/edge_impulse_linux_test.sh"
# Needs: build-essential git unzip  (sudo apt install -y build-essential git unzip)
set -euo pipefail

PROJECT="/mnt/d/Projects/Continual Learning System for Adaptive Edge Intrusion Detection Without Catastrophic Forgetting"
ZIP="${EI_ZIP:-/mnt/c/Users/saura/Downloads/cl-ids-cicids2017-cpp-mcu-v1-impulse-#1.zip}"
WORK="$HOME/example-standalone-inferencing-linux"
SAMPLES="$PROJECT/data/edge_impulse/standalone"
LOG="$PROJECT/experiments/reports/edge_impulse_linux_inference.txt"

for t in g++ make git unzip; do
  command -v "$t" >/dev/null || { echo "Missing $t. Run: sudo apt update && sudo apt install -y build-essential git unzip"; exit 1; }
done
[ -f "$ZIP" ] || { echo "Library zip not found: $ZIP"; exit 1; }

if [ ! -d "$WORK" ]; then
  git clone https://github.com/edgeimpulse/example-standalone-inferencing-linux "$WORK"
fi
cd "$WORK"
git submodule update --init --recursive

# Replace any previous model with this project's library
rm -rf edge-impulse-sdk model-parameters tflite-model
unzip -oq "$ZIP" -d .

APP_CUSTOM=1 make -j"$(nproc)"

# build/custom only treats its argument as a file if the path has no spaces,
# so copy the samples (and strip Windows CR line endings) into $WORK/samples.
mkdir -p "$WORK/samples"
for f in "$SAMPLES"/features_*.txt; do
  tr -d '\r' < "$f" > "$WORK/samples/$(basename "$f")"
done
SAMPLES="$WORK/samples"

{
  echo "Edge Impulse C++ library: $(basename "$ZIP")"
  echo "Host: $(uname -srm), built with APP_CUSTOM=1 (EON compiled, float32)"
  echo "Date: $(date -Is)"
  for f in "$SAMPLES"/features_*.txt; do
    echo
    echo "=== $(basename "$f")  (expected: $(basename "$f" .txt | sed 's/^features_//'))"
    ./build/custom "$f"
  done
} 2>&1 | tee "$LOG"

echo
echo "Saved output to $LOG"
