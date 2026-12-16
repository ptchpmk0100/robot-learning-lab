#!/bin/bash
set -euo pipefail
shopt -s nullglob extglob

readonly CONTROL=runs/20261211T190500Z-sort-memorize-train/sort_memorize_2-train/checkpoints/001000/pretrained_model
readonly DATASET=runs/20261211T134612Z-lerobot-export/dataset
readonly EPISODES='[0,1,100,101,200,201]'
readonly -a TRAYS=(left middle right)
readonly -a SEEDS=(9400,9401 9507,9508 9611,9612)
readonly -a TRAINER=(memgate run 6000 -- env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run
  --project tools/lerobot_check python tools/smolvla_fp32_expert.py)

usage() {
  printf 'Usage: %s [--dry-run] {a [CHECKPOINT] | train STEPS SAVE_FREQ NAME | resume NAME STEPS | mechanism NAME}\n' "$0" >&2
  exit 2
}

fail() {
  printf 'FAIL: %s\n' "${1//$'\n'/\\n}" >&2
  exit 1
}

run() {
  if (( dry_run )); then
    printf '%q' "$1"
    shift
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

positive_integer() {
  [[ $1 =~ ^0*[1-9][0-9]*$ ]]
}

select_checkpoint() {
  local root=$1 required=$2 candidate number best_number=
  checkpoint=
  for candidate in "$root"/*; do
    number=${candidate##*/}
    [[ $number =~ ^[0-9]+$ && -d $candidate/$required ]] || continue
    number=${number##+(0)}
    if [[ -z $checkpoint ]] || (( ${#number} > ${#best_number} )) ||
      { (( ${#number} == ${#best_number} )) && [[ $number > $best_number ]]; }; then
      checkpoint=$candidate
      best_number=$number
    fi
  done
  if [[ -z $checkpoint && -d $root/last/$required ]]; then
    checkpoint=$root/last
  fi
}

score() {
  local model=$1 i path result output status
  local -a command
  local -A previous
  for i in "${!TRAYS[@]}"; do
    command=(memgate run 6000 -- env -u PYTHONPATH MUJOCO_GL=egl LEROBOT_FP32_EXPERT=1
      uv run python -m rll.sort_harness score --policy "lerobot-cuda:$model"
      --tray "${TRAYS[i]}" --seeds "list:${SEEDS[i]}")
    if (( dry_run )); then
      run "${command[@]}"
      continue
    fi

    previous=()
    for path in runs/*-sort-harness/result.json; do
      previous["$path"]=1
    done
    status=0
    output=$("${command[@]}") || status=$?
    if [[ -n $output ]]; then
      printf '%s\n' "$output"
    fi
    result=
    for path in runs/*-sort-harness/result.json; do
      [[ -f $path && ! ${previous["$path"]+found} ]] || continue
      # The harness announces its output folder. Prefer it if another score finished concurrently.
      if [[ $'\n'$output$'\n' == *$'\n'"PASS: ${path%/result.json}"$'\n'* ]]; then
        result=$path
        break
      fi
      if [[ -z $result || $path -nt $result ]]; then
        result=$path
      fi
    done
    if [[ -z $result ]]; then
      (( status == 0 )) || return "$status"   # the harness failed before writing a result: pass its code on
      fail "no new sort-harness result for ${TRAYS[i]}"
    fi
    if ! env -u PYTHONPATH python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['served_env']=={'LEROBOT_FP32_EXPERT':'1'}, d.get('served_env')" "$result" 2>/dev/null; then
      fail "result has no LEROBOT_FP32_EXPERT=1 (void): $result"
    fi
    if (( status != 0 )); then
      # `--seeds list:` is a diagnosis: the harness exits 1 for it even when nothing is wrong. Exit 1 is accepted only when the
      # result says the null checks passed (null_problems is an empty list); any other exit code, or a missing field, stops.
      (( status == 1 )) || return "$status"
      env -u PYTHONPATH python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['null_problems']==[]" "$result" 2>/dev/null ||
        fail "exit 1 and the null checks did not pass (or null_problems is missing): $result"
    fi
  done
}

dry_run=0
if [[ ${1-} == --dry-run ]]; then
  dry_run=1
  shift
fi
(( $# )) || usage
stage=$1
shift

case $stage in
  a)
    (( $# <= 1 )) || usage
    score "${1-$CONTROL}"
    ;;
  train)
    (( $# == 3 )) || usage
    positive_integer "$1" && positive_integer "$2" || fail "STEPS and SAVE_FREQ must be positive integers"
    [[ -n $3 && $3 != */* && $3 != . && $3 != .. ]] || fail "NAME must be a run folder name"
    batch=${R0_BATCH:-8}   # 8 is the control's batch; any other value needs its own line in docs/BARS.md
    positive_integer "$batch" || fail "R0_BATCH must be a positive integer"
    warmup_args=()
    if [[ -n ${R0_WARMUP:-} ]]; then   # the control's lr only ramps up (warmup 1000 = its 1000 steps); a longer run sets warmup = steps to keep that shape
      positive_integer "$R0_WARMUP" || fail "R0_WARMUP must be a positive integer"
      warmup_args=("--policy.scheduler_warmup_steps=$R0_WARMUP")
    fi
    folder=runs/$3
    [[ ! -e $folder && ! -L $folder ]] || fail "run already exists: $folder"
    if (( ! dry_run )); then
      mkdir -p runs 2>/dev/null || fail "cannot create runs directory"
      # Reserve the name before launching LeRobot. It creates the training subdirectory.
      mkdir -- "$folder" 2>/dev/null || fail "cannot reserve run folder: $folder"
    fi
    run "${TRAINER[@]}" \
      --dataset.repo_id=local/s1_sort_images --dataset.root="$DATASET" --dataset.episodes="$EPISODES" \
      --policy.path=lerobot/smolvla_base \
      '--policy.input_features={"observation.state":{"type":"STATE","shape":[6]},"observation.images.camera1":{"type":"VISUAL","shape":[3,256,256]},"observation.images.camera2":{"type":"VISUAL","shape":[3,256,256]}}' \
      --policy.empty_cameras=0 \
      "${warmup_args[@]}" \
      '--rename_map={"observation.images.front":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
      --policy.push_to_hub=false --steps="$1" --batch_size="$batch" --seed=0 --save_checkpoint=true --save_freq="$2" \
      --num_workers=2 --log_freq=100 --output_dir="$folder/sort_memorize_2-train" --policy.device=cuda
    ;;
  resume)
    (( $# == 2 )) || usage
    positive_integer "$2" || fail "STEPS must be a positive integer"
    folder=runs/$1/sort_memorize_2-train
    select_checkpoint "$folder/checkpoints" training_state
    [[ -n $checkpoint ]] || fail "no checkpoint with training_state in $folder/checkpoints"
    # The resume rule uses the checkpoint's pretrained_model directory and the original output directory.
    # This rule is unverified until the real timing run.
    run "${TRAINER[@]}" --resume=true --config_path="$checkpoint/pretrained_model" --steps="$2" --output_dir="$folder"
    ;;
  mechanism)
    (( $# == 1 )) || usage
    snapshots=~/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots
    base=
    for path in "$snapshots"/*; do
      [[ -d $path && ( -z $base || $path -nt $base ) ]] || continue
      base=$path
    done
    [[ -n $base ]] || fail "no base model snapshot in $snapshots"
    folder=runs/$1/sort_memorize_2-train
    select_checkpoint "$folder/checkpoints" pretrained_model
    [[ -n $checkpoint ]] || fail "no checkpoint with pretrained_model in $folder/checkpoints"
    run env -u PYTHONPATH uv run python scripts/expert_unchanged_share.py \
      "$base" "$checkpoint/pretrained_model" --max-percent 5
    ;;
  *) usage ;;
esac
