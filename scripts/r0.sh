#!/bin/bash
set -euo pipefail
shopt -s nullglob extglob

readonly CONTROL=runs/20261211T190500Z-sort-memorize-train/sort_memorize_2-train/checkpoints/001000/pretrained_model
readonly DATASET=runs/20261211T134612Z-lerobot-export/dataset
readonly EPISODES='[0,1,100,101,200,201]'
readonly -a TRAYS=(left middle right)
SEEDS=(9400,9401 9507,9508 9611,9612)   # the control's six starts; R0_SEEDS="L1,L2 M1,M2 R1,R2" replaces them (Kaggle A/B: the start seeds of that export's episodes 0,1,100,101,200,201)
if [[ -n ${R0_SEEDS+x} ]]; then
  [[ $R0_SEEDS =~ ^[0-9]{1,5},[0-9]{1,5}\ [0-9]{1,5},[0-9]{1,5}\ [0-9]{1,5},[0-9]{1,5}$ ]] || { printf 'FAIL: R0_SEEDS must be three pairs like "5600,5601 5706,5707 5816,5817"\n' >&2; exit 1; }
  read -r -a SEEDS <<< "$R0_SEEDS"
fi
readonly -a TRAINER=(memgate run 6000 -- env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run
  --project tools/lerobot_check python tools/smolvla_fp32_expert.py)
readonly -a TRAINER_BF16=(memgate run 6000 -- env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run
  --project tools/lerobot_check python -m lerobot.scripts.lerobot_train)   # the control's unmodified trainer, for the bf16 repeat (R0_BF16=1)

usage() {
  printf 'Usage: %s [--dry-run] {a [CHECKPOINT] | train STEPS SAVE_FREQ NAME | resume NAME STEPS | mechanism NAME | config NAME BATCH STEPS | limits SMI_LOG TRAIN_LOG}\n' "$0" >&2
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
  [[ -z ${R0_K+x} || $R0_K =~ ^([1-9]|[1-4][0-9]|50)$ ]] || fail "R0_K must be an integer from 1 to 50 without a leading zero"
  local -a command
  local -A previous
  for i in "${!TRAYS[@]}"; do
    command=(memgate run 6000 -- env -u PYTHONPATH MUJOCO_GL=egl LEROBOT_FP32_EXPERT=1
      uv run python -m rll.sort_harness score --policy "lerobot-cuda:$model"
      --tray "${TRAYS[i]}" --seeds "list:${SEEDS[i]}")
    # R0_K: actions executed per predicted chunk (the checkpoint's own K is used when unset); it needs its own line in docs/BARS.md
    [[ -z ${R0_K+x} ]] || command+=(--n-action-steps "$R0_K")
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
    # The scored K must be what was asked: result `execution` is {} (the checkpoint's own K) when R0_K is unset, else {"n_action_steps": K}.
    if ! env -u PYTHONPATH python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
want = {'n_action_steps': int(sys.argv[2])} if sys.argv[2] else {}
assert d['execution'] == want, d.get('execution')
" "$result" "${R0_K-}" 2>/dev/null; then
      fail "result execution does not match R0_K (void): $result"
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
    # No default: the control's batch 8 ran out of memory with the fp32 expert on this card, so the batch is always named.
    [[ -n ${R0_BATCH+x} && $R0_BATCH =~ ^[1-9][0-9]{0,2}$ ]] || fail "R0_BATCH must be set to a positive integer of 1 to 3 digits without a leading zero"
    batch=$R0_BATCH
    seed=${R0_SEED-0}   # the control's seed is 0; a seed-1 run states R0_SEED=1
    [[ $seed =~ ^(0|[1-9][0-9]{0,2})$ ]] || fail "R0_SEED must be an integer of 1 to 3 digits without a leading zero"
    [[ ${R0_BF16-0} == 0 || ${R0_BF16-0} == 1 ]] || fail "R0_BF16 must be 0 or 1"
    trainer=("${TRAINER[@]}")
    [[ ${R0_BF16-0} == 0 ]] || trainer=("${TRAINER_BF16[@]}")
    [[ -z ${R0_WARMUP+x} ]] || fail "R0_WARMUP is not used: LeRobot scales the warm-up to the run's steps (see docs/BARS.md)"
    folder=runs/$3
    [[ ! -e $folder && ! -L $folder ]] || fail "run already exists: $folder"
    if (( ! dry_run )); then
      mkdir -p runs 2>/dev/null || fail "cannot create runs directory"
      # Reserve the name before launching LeRobot. It creates the training subdirectory.
      mkdir -- "$folder" 2>/dev/null || fail "cannot reserve run folder: $folder"
    fi
    run "${trainer[@]}" \
      --dataset.repo_id=local/s1_sort_images --dataset.root="$DATASET" --dataset.episodes="$EPISODES" \
      --policy.path=lerobot/smolvla_base \
      '--policy.input_features={"observation.state":{"type":"STATE","shape":[6]},"observation.images.camera1":{"type":"VISUAL","shape":[3,256,256]},"observation.images.camera2":{"type":"VISUAL","shape":[3,256,256]}}' \
      --policy.empty_cameras=0 \
      '--rename_map={"observation.images.front":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
      --policy.push_to_hub=false --steps="$1" --batch_size="$batch" --seed="$seed" --save_checkpoint=true --save_freq="$2" \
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
  config)
    (( $# == 3 )) || usage
    positive_integer "$2" && positive_integer "$3" || fail "BATCH and STEPS must be positive integers"
    folder=runs/$1/sort_memorize_2-train
    select_checkpoint "$folder/checkpoints" pretrained_model
    [[ -n $checkpoint ]] || fail "no checkpoint with pretrained_model in $folder/checkpoints"
    # Prints what the run was really trained with, so a result cannot be read without its batch (a stale R0_BATCH shows here).
    env -u PYTHONPATH python3 -c "
import json, sys
try:
    c = json.load(open(sys.argv[1]))
    batch, steps, seed, root, eps = c['batch_size'], c['steps'], c['seed'], c['dataset']['root'], c['dataset']['episodes']
except (OSError, ValueError, KeyError, TypeError):
    print('FAIL: train_config.json is missing or malformed: ' + sys.argv[1], file=sys.stderr); sys.exit(1)
if batch != int(sys.argv[2]) or steps != int(sys.argv[3]) or seed != int(sys.argv[4]):
    print(f'FAIL: train_config.json says batch_size {batch}, steps {steps}, seed {seed}; expected {sys.argv[2]}, {sys.argv[3]} and {sys.argv[4]}', file=sys.stderr); sys.exit(1)
print(f'batch_size={batch} steps={steps} seed={seed} dataset={root} episodes={eps}')
" "$checkpoint/pretrained_model/train_config.json" "$2" "$3" "${R0_SEED-0}"
    ;;
  limits)
    (( $# == 2 )) || usage
    # Peak VRAM from the nvidia-smi log (MiB) and the step time (tqdm s/step at the second-to-last step), against the stops in docs/BARS.md.
    env -u PYTHONPATH python3 -c "
import re, sys
try:
    peaks = [int(x) for x in open(sys.argv[1]).read().split()]
    text = open(sys.argv[2], errors='replace').read().replace('\r', '\n')
except (OSError, ValueError):
    print('FAIL: cannot read the VRAM log or the training log', file=sys.stderr); sys.exit(1)
rows = re.findall(r'(\d+)/(\d+) \[[^\]]*?([0-9.]+)s/step\]', text)
if not peaks or not rows:
    print('FAIL: no VRAM samples or no step lines in the logs', file=sys.stderr); sys.exit(1)
last = int(rows[-1][1])
at = [float(r[2]) for r in rows if int(r[0]) == last - 1]
if not at:
    print('FAIL: no tqdm line at the second-to-last step', file=sys.stderr); sys.exit(1)
peak, step = max(peaks), at[-1]
if peak > 3891 or step > 8:
    print(f'FAIL: peak VRAM {peak} MiB (limit 3891) or step {step} s (limit 8) is over the stop in docs/BARS.md', file=sys.stderr); sys.exit(1)
print(f'limits ok: peak VRAM {peak} MiB, step {step} s')
" "$1" "$2"
    ;;
  *) usage ;;
esac
