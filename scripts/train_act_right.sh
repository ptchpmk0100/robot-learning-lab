#!/bin/bash
# Right-tray ACT with 98 reactive scripted demos after excluding seeds 9653 and 9668,
# plus 27 human entries for 125 episodes. See docs/BARS.md for the training recipe.
if (( $# < 2 || $# > 3 )); then
  printf 'Usage: %s EXP MIX [SKIP_SEEDS]\n' "$0" >&2
  exit 2
fi
EXP=$1
MIX=$2
SKIP=${3-9653,9668}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 1

selection=$(env -u PYTHONPATH uv run --project "$REPO" python - "$EXP" "$MIX" "$SKIP" <<'PY'
import json
import sys
from pathlib import Path


def fail(message, status):
    print("FAIL: " + " ".join(str(message).splitlines()), file=sys.stderr)
    raise SystemExit(status)


def read_episodes(path, *, indexed=False):
    try:
        episodes = json.loads(path.read_text(encoding="utf-8"))["episodes"]
        if not isinstance(episodes, list):
            raise ValueError("expected a list of episodes")
        rows = [(episode["episode_index"] if indexed else i, episode["seed"]) for i, episode in enumerate(episodes)]
        if any(type(index) is not int or type(seed) is not int for index, seed in rows):
            raise ValueError("episode indices and seeds must be integers")
        return rows
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as err:
        fail(f"{path}: {err}", 1)


sidecar = Path(sys.argv[1]) / "dataset/meta/rll_episodes.json"
tasks = Path(sys.argv[2]) / "tasks.json"
exported = read_episodes(sidecar, indexed=True)
merged = read_episodes(tasks)
if exported != merged:
    fail(f"episode order or seeds in {sidecar} do not match {tasks}", 2)

try:
    skip = {int(seed) for seed in sys.argv[3].split(",")} if sys.argv[3] else set()
except ValueError:
    fail("SKIP_SEEDS must be comma-separated integers", 2)
selected = [str(index) for index, seed in merged if seed not in skip]
if not selected:
    fail("no episodes selected after applying SKIP_SEEDS", 2)
print(len(selected), ",".join(selected))
PY
) || exit "$?"
read -r COUNT EPS <<< "$selection"
printf 'Selected %s episodes from %s\n' "$COUNT" "$EXP"

while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{exit !($1>1500)}'; do sleep 60; done
F=$(env -u PYTHONPATH uv run --project "$REPO" python -c 'from pathlib import Path; from rll.run_folder import new_run_folder; print(new_run_folder(Path("runs"), "sort-act-right"))') || exit "$?"
printf 'folder %s export %s episodes %s\n' "$F" "$EXP" "$EPS" > "$F/started.txt" || exit "$?"

while true; do
  memgate run 4000 -- bash -c '
    printf "trainer started\n" >> "$1" || exit 1
    shift
    exec "$@"
  ' bash "$F/started.txt" env -u PYTHONPATH -u VIRTUAL_ENV "$REPO/tools/lerobot_check/.venv/bin/python" \
    -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/s1_sort_images --dataset.root="$EXP/dataset" --dataset.episodes="[$EPS]" \
    --policy.type=act --policy.push_to_hub=false \
    '--policy.input_features={"observation.state": {"type": "STATE", "shape": [6]}, "observation.images.front": {"type": "VISUAL", "shape": [3, 240, 320]}, "observation.images.wrist": {"type": "VISUAL", "shape": [3, 240, 320]}}' \
    '--policy.output_features={"action": {"type": "ACTION", "shape": [6]}}' \
    --steps=40000 --batch_size=8 --seed=0 --num_workers=2 --log_freq=200 --save_checkpoint=true --save_freq=10000 \
    --output_dir="$F/sort-right_act-train" --policy.device=cuda >> "$F/console.log" 2>&1
  status=$?
  if (( status != 5 )) || grep -qx 'trainer started' "$F/started.txt"; then
    break
  fi
  sleep 60
done
printf 'exit %s\n' "$status" >> "$F/console.log"
date -u >> "$F/console.log"
exit "$status"
