#!/bin/bash
# Execution-horizon test of docs/BARS.md (H1 amendments): scripts/r0_ksweep.sh
# Scores checkpoint A (the control, bf16-trained) and B (R0, fp32 expert, batch 6) at K = 50, 25, 10, 5 on the six control start seeds,
# fp32 served, through scripts/r0.sh a with R0_K. Logs go to runs/r0-ksweep-logs-NEW (a new folder; the first sweep's logs are in runs/r0-ksweep-logs).
set -euo pipefail
cd "$(dirname "$0")/.."
A=runs/20261211T190500Z-sort-memorize-train/sort_memorize_2-train/checkpoints/001000/pretrained_model
B=runs/r0-fp32-b6/sort_memorize_2-train/checkpoints/001334/pretrained_model
logs=runs/r0-ksweep-logs-$(date +%Y%m%dT%H%M%S)
mkdir "$logs"
for name in A B; do
  path=${!name}
  for k in 50 25 10 5; do
    echo "start $name K=$k $(date +%H:%M:%S)" | tee -a "$logs/ksweep.log"
    R0_K=$k bash scripts/r0.sh a "$path" > "$logs/$name.$k.out" 2>&1
    echo "end $name K=$k $(date +%H:%M:%S)" | tee -a "$logs/ksweep.log"
  done
done
echo ALLDONE | tee -a "$logs/ksweep.log"
