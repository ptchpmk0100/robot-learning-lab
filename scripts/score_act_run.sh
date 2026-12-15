#!/bin/bash
# Scores a finished ACT run: tune seeds on every numbered checkpoint, the picker, then a finishing scoring of the picked step.
#   TRAY=all bash scripts/score_act_run.sh runs/<stamp>-sort-act-all            finish: one dev scoring (default)
#   FINISH=tune2 TRAY=all bash scripts/score_act_run.sh runs/<stamp>-sort-act-all   finish: two fresh tune scorings, dev unread
# FINISH=tune2 is the hand scoring of runs G and I (docs/BARS.md); the picker's own scoring is not one of the two.
set -u

if (( $# != 1 )) || [[ $1 == -* ]]; then
  printf 'FAIL: usage: %s RUN_DIR\n' "$0" >&2
  exit 2
fi

finish=${FINISH:-dev}
[[ $finish == dev || $finish == tune2 ]] || { printf 'FAIL: FINISH must be dev or tune2, not %s\n' "$finish" >&2; exit 2; }
tray=${TRAY:-right}
[[ $tray == left || $tray == middle || $tray == right || $tray == all ]] || { printf 'FAIL: TRAY must be left, middle, right or all, not %s\n' "$tray" >&2; exit 2; }
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
tray_args=(--tray "$tray")   # TRAY=all scores the three trays in one run: no --tray
[[ $tray == all ]] && tray_args=()
checkpoint_dir="${1%/}/sort-${tray}_act-train/checkpoints"
declare -A checkpoints=()
for model in "$checkpoint_dir"/*/pretrained_model; do
  [[ -d $model ]] || continue
  step=${model%/pretrained_model}
  step=${step##*/}
  [[ $step =~ ^[0-9]+$ ]] || continue
  # The picker prints the step as an integer, without the directory's leading zeros.
  step=${step#"${step%%[!0]*}"}
  step=${step:-0}
  if [[ -v checkpoints[$step] ]]; then
    printf 'FAIL: multiple checkpoint directories for step %s\n' "$step" >&2
    exit 2
  fi
  checkpoints[$step]=$model
done
if (( ${#checkpoints[@]} < 4 )); then
  printf 'FAIL: expected at least 4 numbered checkpoints with pretrained_model under %s\n' "$checkpoint_dir" >&2
  exit 2
fi
mapfile -t steps < <(printf '%s\n' "${!checkpoints[@]}" | sort -n)

rows=()
print_summary() {
  printf '\n%-4s  %-35s  %s\n' Exit Result Command
  printf '%s\n' "${rows[@]}"
}
trap print_summary EXIT

run_gated() {
  local mb=$1 status blocked last_line command_text row
  shift
  printf -v command_text '%q ' memgate run "$mb" -- "$@"
  while true; do
    # A launched command can also return 5. Mark that case so it is never rerun.
    output=$(memgate run "$mb" -- bash -c '
      "$@"
      status=$?
      if (( status == 5 )); then
        printf "\ncommand exited 5\n"
      fi
      exit "$status"
    ' bash "$@")
    status=$?
    blocked=0
    if (( status == 5 )); then
      if [[ $output == *$'\ncommand exited 5' ]]; then
        output=${output%$'\ncommand exited 5'}
        output=${output%$'\n'}
      else
        blocked=1
      fi
    fi
    last_line=${output##*$'\n'}
    result_folder=
    case $last_line in
      'PASS: '*|'FAIL: '*)
        if [[ -f ${last_line#*: }/result.json ]]; then
          result_folder=${last_line#*: }
        fi
        ;;
    esac
    printf -v row '%-4s  %-35s  %s' "$status" "${result_folder:--}" "$command_text"
    rows+=("$row")
    [[ -z $output ]] || printf '%s\n' "$output"
    if (( blocked )); then
      sleep 60
      continue
    fi
    if (( status == 0 )) && [[ -z $result_folder ]]; then
      printf 'FAIL: command did not report a result folder containing result.json\n' >&2
      return 1
    fi
    return "$status"
  done
}

python=(env -u PYTHONPATH MUJOCO_GL=egl uv run --project "$repo" python)
score=("${python[@]}" -m rll.sort_harness score)
tune_results=()
for step in "${steps[@]}"; do
  run_gated 4000 "${score[@]}" --policy "lerobot-cuda:${checkpoints[$step]}" "${tray_args[@]}" --seeds tune || exit "$?"
  tune_results+=("$result_folder")
done

results=$(IFS=,; printf '%s' "${tune_results[*]}")
run_gated 2000 "${python[@]}" "$repo/scripts/pick_checkpoint.py" --results "$results" --tray "$tray" || exit "$?"
chosen=
while IFS= read -r line; do
  if [[ $line =~ ^Chosen\ step:\ ([0-9]+)$ ]]; then
    chosen=${BASH_REMATCH[1]}
  fi
done <<< "$output"
if [[ -z $chosen ]] || [[ ! -v checkpoints[$chosen] ]]; then
  printf 'FAIL: picker did not report a scored checkpoint step\n' >&2
  exit 1
fi

if [[ $finish == tune2 ]]; then
  for _ in 1 2; do
    run_gated 4000 "${score[@]}" --policy "lerobot-cuda:${checkpoints[$chosen]}" "${tray_args[@]}" --seeds tune || exit "$?"
  done
  exit 0
fi
run_gated 4000 "${score[@]}" --policy "lerobot-cuda:${checkpoints[$chosen]}" "${tray_args[@]}" --seeds dev
exit "$?"
