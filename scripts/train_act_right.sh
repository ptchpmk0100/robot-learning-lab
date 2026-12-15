#!/bin/bash
# Right-tray ACT with 98 reactive scripted demos after excluding seeds 9653 and 9668,
# plus 27 human entries for 125 episodes. See docs/BARS.md for the training recipe.
if (( $# < 2 || $# > 3 )); then
  printf 'Usage: %s EXP MIX [SKIP_SEEDS]\n' "$0" >&2
  exit 2
fi
EXP=$1
MIX=$2
# TRAY (default right) names the tray to train. For right the mix must hold right-tray episodes only (strict, as in runs A to C).
# For left or middle the mix may hold all three trays: the other trays are left out, and no seeds are skipped by default.
# TRAY=all takes every episode of the three trays and no seeds are skipped by default.
TRAY=${TRAY:-right}
case $TRAY in
  right) DEFAULT_SKIP=9653,9668 ;;
  left|middle|all) DEFAULT_SKIP= ;;
  *) printf 'FAIL: TRAY must be left, middle, right or all, not %s\n' "$TRAY" >&2; exit 2 ;;
esac
export TRAY
STATE_DIM=6
[[ $TRAY == all ]] && STATE_DIM=9   # the export carries the tray as three extra state values (scripts/add_tray_state.py)
SKIP=${3-$DEFAULT_SKIP}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 1

selection=$(env -u PYTHONPATH uv run --project "$REPO" python - "$EXP" "$MIX" "$SKIP" "$STATE_DIM" <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def fail(message, status):
    print("FAIL: " + " ".join(str(message).splitlines()), file=sys.stderr)
    raise SystemExit(status)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def read_metadata(path, *, indexed=False):
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
        episodes = data["episodes"]
        if not isinstance(episodes, list):
            raise ValueError("expected a list of episodes")
        rows = []
        for i, episode in enumerate(episodes):
            index = episode["episode_index"] if indexed else i
            seed, sentence, digest = episode["seed"], episode["sentence"], episode["sha256"]
            if type(index) is not int or type(seed) is not int:
                raise ValueError("episode indices and seeds must be integers")
            if not isinstance(sentence, str) or not isinstance(digest, str):
                raise ValueError(f"episode {i}: expected a sentence and archive digest as strings")
            rows.append((index, seed, sentence, digest))
        tasks_digest = data["source"]["tasks_json_sha256"] if indexed else hashlib.sha256(raw).hexdigest()
        if not isinstance(tasks_digest, str):
            raise ValueError("expected source.tasks_json_sha256 as a string")
        return rows, tasks_digest
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as err:
        fail(f"{path}: {err}", 1)


sidecar = Path(sys.argv[1]) / "dataset/meta/rll_episodes.json"
tasks = Path(sys.argv[2]) / "tasks.json"
exported, source_digest = read_metadata(sidecar, indexed=True)
merged, tasks_digest = read_metadata(tasks)
if [row[:2] for row in exported] != [row[:2] for row in merged]:
    fail(f"episode order or seeds in {sidecar} do not match {tasks}", 2)

try:
    skip = {int(seed) for seed in sys.argv[3].split(",")} if sys.argv[3] else set()
except ValueError:
    fail("SKIP_SEEDS must be comma-separated integers", 2)
import os
tray = os.environ["TRAY"]
right = f"Put the green cube in the {tray} tray."
all_sentences = {f"Put the green cube in the {name} tray." for name in ("left", "middle", "right")}
selected = []
for index, seed, sentence, digest in merged:
    if seed in skip:
        continue
    if not 0 <= seed < 9900:
        fail(f"{tasks}: episode {index} has seed {seed}; training seeds must be from 0 to 9899 (9900-9999 are the tune seeds)", 2)
    if tray == "all":
        if sentence not in all_sentences:
            fail(f"{tasks}: episode {index} (seed {seed}) has the unknown sentence {sentence!r}", 2)
    elif sentence != right and tray != "right":
        continue
    elif sentence != right:
        fail(f"{tasks}: episode {index} (seed {seed}) must say {right!r}", 2)
    _, _, exported_sentence, exported_digest = exported[index]
    if (sentence, digest) != (exported_sentence, exported_digest):
        fail(f"episode {index}: sentence or archive digest in {sidecar} does not match {tasks}", 2)
    selected.append(str(index))
if not selected:
    fail("no episodes selected after applying SKIP_SEEDS", 2)
if source_digest != tasks_digest:
    fail(f"source.tasks_json_sha256 in {sidecar} does not match {tasks}", 2)
info = Path(sys.argv[1]) / "dataset/meta/info.json"
try:
    shape = json.loads(info.read_text(encoding="utf-8"))["features"]["observation.state"]["shape"]
    if not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int:
        raise ValueError("expected observation.state shape as a list of one integer")
except (OSError, ValueError, TypeError, KeyError, RecursionError) as err:
    fail(f"{info}: {err}", 1)
if shape[0] != int(sys.argv[4]):
    fail(f"{info}: state has {shape[0]} values but this run needs {sys.argv[4]} (TRAY={tray}; the all-tray run needs the export from scripts/add_tray_state.py)", 2)
print(len(selected), ",".join(selected))
PY
) || exit "$?"
read -r COUNT EPS <<< "$selection"
printf 'Selected %s episodes from %s\n' "$COUNT" "$EXP"

# Start only when no GPU job process exists and three readings, 20 s apart, are all at or under 1500 MiB; one busy reading
# starts the count again. A single reading could fall in the gap between two scorings of a chain and start training on top.
# One line per minute says what it waits for (a process id, or the GPU memory in use); there is no time cap.
quiet=0
while (( quiet < 3 )); do
  busy=
  if pids=$(pgrep -f -- '-m (lerobot\.scripts\.lerobot_train|rll\.sort_harness)( |$)'); then
    busy="pid ${pids%%$'\n'*}"
  else
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if awk '{exit !($1>1500)}' <<< "$used"; then busy="GPU memory ${used%%$'\n'*} MiB in use"; fi
  fi
  if [[ -n $busy ]]; then
    quiet=0
    printf 'waiting for GPU job: %s\n' "$busy"
    sleep 60
  else
    quiet=$((quiet + 1))
    (( quiet < 3 )) && sleep 20
  fi
done
F=$(env -u PYTHONPATH uv run --project "$REPO" python -c 'import sys; from pathlib import Path; from rll.run_folder import new_run_folder; print(new_run_folder(Path("runs"), "sort-act-" + sys.argv[1]))' "$TRAY") || exit "$?"
printf 'folder %s export %s episodes %s\n' "$F" "$EXP" "$EPS" > "$F/started.txt" || exit "$?"
printf 'Run folder: %s\n' "$F"

while true; do
  memgate run 4000 -- bash -c '
    printf "trainer started\n" >> "$1" || exit 1
    shift
    exec "$@"
  ' bash "$F/started.txt" env -u PYTHONPATH -u VIRTUAL_ENV "$REPO/tools/lerobot_check/.venv/bin/python" \
    -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/s1_sort_images --dataset.root="$EXP/dataset" --dataset.episodes="[$EPS]" \
    --policy.type=act --policy.push_to_hub=false \
    "--policy.input_features={\"observation.state\": {\"type\": \"STATE\", \"shape\": [$STATE_DIM]}, \"observation.images.front\": {\"type\": \"VISUAL\", \"shape\": [3, 240, 320]}, \"observation.images.wrist\": {\"type\": \"VISUAL\", \"shape\": [3, 240, 320]}}" \
    '--policy.output_features={"action": {"type": "ACTION", "shape": [6]}}' \
    --steps=40000 --batch_size=8 --seed=0 --num_workers=2 --log_freq=200 --save_checkpoint=true --save_freq=10000 \
    --output_dir="$F/sort-${TRAY}_act-train" --policy.device=cuda >> "$F/console.log" 2>&1
  status=$?
  if (( status != 5 )) || grep -qx 'trainer started' "$F/started.txt"; then
    break
  fi
  sleep 60
done
printf 'exit %s\n' "$status" >> "$F/console.log"
date -u >> "$F/console.log"
exit "$status"
