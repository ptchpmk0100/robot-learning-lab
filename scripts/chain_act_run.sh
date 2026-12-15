#!/bin/bash
# Trains one ACT run, then scores it by hand as runs G and I are scored (docs/BARS.md): four tune scorings, the picker,
# two fresh tune scorings of the picked step, dev unread. Training and scoring are the two existing scripts, unchanged.
#   TRAY=all bash scripts/chain_act_run.sh EXPORT_FOLDER MIX_FOLDER [SKIP_SEEDS]
# Stops with the trainer's exit code if training fails, and does not score. One FAIL line and exit 2 on a wrong call.
set -u
if (( $# < 2 || $# > 3 )); then
  printf 'FAIL: usage: %s EXPORT_FOLDER MIX_FOLDER [SKIP_SEEDS]\n' "$0" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 1
tray=${TRAY:-right}
export TRAY=$tray
log=$(mktemp) || exit 1
trap 'rm -f "$log"' EXIT
bash "$here/train_act_right.sh" "$@" | tee "$log"
status=${PIPESTATUS[0]}
if (( status != 0 )); then
  printf 'FAIL: training exited %s; not scoring\n' "$status" >&2
  exit "$status"
fi
# The run folder is the one the trainer script reports for itself ("Run folder: ..."), not the newest folder in runs/.
run=$(sed -n 's/^Run folder: //p' "$log" | tail -n 1)
if [[ -z $run ]]; then
  printf 'FAIL: training made no new runs/*-sort-act-%s folder\n' "$tray" >&2
  exit 1
fi
if [[ ! -f $run/started.txt ]]; then
  printf 'FAIL: training reported %s, which has no started.txt\n' "$run" >&2
  exit 1
fi
printf 'Scoring %s\n' "$run"
FINISH=tune2 bash "$here/score_act_run.sh" "$run"
exit "$?"
