#!/bin/bash
# Fit or timing run for R0 (docs/BARS.md, amendment 2026-12-16): scripts/r0_fit.sh BATCH STEPS NAME
# Trains STEPS steps at batch BATCH through scripts/r0.sh (fp32 expert, the control's data) while nvidia-smi logs memory every 2 s,
# then prints the peak VRAM and the step time against the stops. Logs go to runs/NAME-logs/. Exit 1 over a stop or on any failure.
set -euo pipefail
(( $# == 3 )) || { echo "Usage: $0 BATCH STEPS NAME" >&2; exit 2; }
batch=$1 steps=$2 name=$3
logs=runs/$name-logs
[[ ! -e $logs ]] || { echo "FAIL: $logs exists" >&2; exit 1; }
mkdir -p "$logs"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$logs/smi.log" &
smi=$!
status=0
R0_BATCH=$batch bash scripts/r0.sh train "$steps" "$steps" "$name" > "$logs/train.log" 2>&1 || status=$?
kill "$smi" 2>/dev/null || true
echo "train exit $status"
(( status == 0 )) || { echo "FAIL: training exited $status; see $logs/train.log" >&2; exit 1; }
bash scripts/r0.sh limits "$logs/smi.log" "$logs/train.log"
