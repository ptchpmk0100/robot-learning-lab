#!/bin/bash
# ACT, right tray: 100 reactive scripted demos (seeds 9653 and 9668 left out) + the 9 human demos x3 = 125 episodes, 40000 steps, batch 8,
# a checkpoint every 10000. Rules: docs/BARS.md (2026-12-12 afternoon + correction). Run: memgate-gated, GPU free; ran as runs/20261212T130452Z-sort-act-right.
cd /home/pmkhoi/robot-learning-lab
MIX=runs/20261212T112720Z-sort-combined
EXP=$(ls -d runs/*lerobot-export | while read d; do [ "$(python3 -c "import json;print(json.load(open('$d/dataset/meta/info.json'))['total_episodes'])" 2>/dev/null)" = "127" ] && echo $d; done | tail -1)
[ -z "$EXP" ] && { echo "no 127-episode export yet"; exit 3; }
EPS=$(python3 - <<PY
import json
t=json.load(open("$MIX/tasks.json"))["episodes"]
skip={9653,9668}
print(",".join(str(i) for i,e in enumerate(t) if e["seed"] not in skip))
PY
)
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{exit !($1>1500)}'; do sleep 60; done
F=$(env -u PYTHONPATH uv run python -c "from pathlib import Path; from rll.run_folder import new_run_folder as n; print(n(Path('runs'),'sort-act-right'))" 2>/dev/null | tail -1)
echo "folder $F export $EXP episodes $EPS" > $F/started.txt
while true; do
  memgate run 4000 -- env -u PYTHONPATH -u VIRTUAL_ENV tools/lerobot_check/.venv/bin/python -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/s1_sort_images --dataset.root=$EXP/dataset --dataset.episodes=[$EPS] \
    --policy.type=act --policy.push_to_hub=false \
    '--policy.input_features={"observation.state": {"type": "STATE", "shape": [6]}, "observation.images.front": {"type": "VISUAL", "shape": [3, 240, 320]}, "observation.images.wrist": {"type": "VISUAL", "shape": [3, 240, 320]}}' \
    '--policy.output_features={"action": {"type": "ACTION", "shape": [6]}}' \
    --steps=40000 --batch_size=8 --seed=0 --num_workers=2 --log_freq=200 --save_checkpoint=true --save_freq=10000 \
    --output_dir=$F/sort-right_act-train --policy.device=cuda > $F/console.log 2>&1
  c=$?; [ $c -ne 5 ] && break; sleep 60
done
echo "exit $c" >> $F/console.log; date -u >> $F/console.log
