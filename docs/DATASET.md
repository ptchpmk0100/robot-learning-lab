# Dataset card: SO-101 lift and place demonstrations

Three datasets from a MuJoCo simulation of the SO-101 arm, written in the LeRobot v3.0 format. Every number in the two
tables below is compared with the export folders by `tools/check_dataset_card.py` (command at the end); a hand-edited number
makes that command exit 1.

## What the data is

| task | who made the episodes | how |
|---|---|---|
| lift | a human, 100 episodes | hand tracking from a webcam steers the simulated arm; a grasp assist finishes the grasp; the recorded joints and cube pose are the data |
| lift, copies | a program, 798 episodes | each human demo's gripper path moved to a new cube position and replayed (`teleop_il.transform`) |
| place | a scripted expert, 100 episodes | `rll.place_demos` runs `PlaceExpert` on the place demo seeds; no human recorded these |

The place demos are not human demonstrations. The lift demos are, with the grasp assist closing the last step.

## Sizes and format

<!-- card-facts -->
| export | task | provenance | episodes | frames | fps | state dim | action dim | image | seeds |
|---|---|---|---|---|---|---|---|---|---|
| `20261208T185319Z-lerobot-export` | lift | human+assist | 100 | 16075 | 20 | 6 | 6 | 96x128x3 | 600-723 |
| `20261123T220050Z-lerobot-export` | lift | transformed | 798 | 116742 | 20 | 6 | 6 | none | 1001-1999 |
| `20261123T220107Z-lerobot-export` | place | expert | 100 | 20671 | 20 | 6 | 6 | none | 5000-5099 |
| `20261209T135325Z-lerobot-export` | lift | human+assist | 100 | 16075 | 20 | 6 | 6 | 96x128x3 | 600-723 |
| `20261209T140721Z-lerobot-export` | place | expert | 100 | 20671 | 20 | 6 | 6 | 96x128x3 | 5000-5099 |
<!-- /card-facts -->

Folders are under `runs/` (not committed; each holds a `run.json` with the export command). The human lift demos exist twice:
the folder above has the camera image, `20261123T220035Z-lerobot-export` has the same episodes without it.

- `observation.state` is the six joint positions (shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper).
- `action` is the six joint targets the controller commanded at that step, in the same order.
- `observation.environment_state` is the cube pose (x, y, z, then a quaternion), seven numbers. It is simulator state, not
  something a camera policy sees.
- `observation.images.policy` is the policy camera, 96 by 128 pixels, three channels, in the first, fourth and fifth rows of the table.
  The images are rendered by the simulator from the recorded states. They are not webcam photos.
- The control rate is 20 steps per second in all three datasets.

## Sentences

One sentence per episode, chosen from three paraphrases of the task. The sentence is trusted only for an episode whose arrays
perform the task (K1).

<!-- card-sentences -->
| task | sentence |
|---|---|
| lift | Pick up the green cube and lift it. |
| lift | Lift the green cube off the table. |
| lift | Grasp the green cube and hold it up. |
| place | Put the green cube on the blue marker. |
| place | Move the green cube onto the blue marker. |
| place | Pick up the green cube and set it down on the blue marker. |
| 20261209T135325Z-lerobot-export | Pick up the green cube and lift it. |
| 20261209T135325Z-lerobot-export | Lift the green cube off the table. |
| 20261209T140721Z-lerobot-export | Put the green cube on the blue marker. |
| 20261209T140721Z-lerobot-export | Move the green cube onto the blue marker. |
<!-- /card-sentences -->

The last two exports are the training sets for ACT (S1/A4). Each holds one paraphrase out (lift: "Grasp the green cube and hold it up.",
place: "Pick up the green cube and set it down on the blue marker."), so every episode carries one of the other two and all 100 demos are kept.
Their sentence lists above are listed under the export folder, the checker uses that list for that export.

## Seeds

Demos and training data use seeds below 10000: the checker fails a dataset with a seed at or above 10000. No dataset here
contains a held-out seed (10000-10099, 30000-30099) or a development seed (20000-20099, 40000-40099). The human demo seeds
are the seeds that were recorded, so they are not a contiguous block.

## Known limits

- Images: the 100 human lift episodes (two exports of the same episodes, with and without held-out wording) and the 100 place demos
  (`20261209T140721Z-lerobot-export`, rendered by `rll.place_render` with the target marker drawn). The 798 copies and the older place
  export have simulator states only, so a camera policy cannot train on them.
- Place has no human demonstrations. A place policy trained here imitates a scripted program, not a person.
- The human demos were recorded with a grasp assist, so the closing of the gripper is not purely the human's.
- One simulated scene: a green cube, a blue marker, one camera. The data says nothing about a real arm or a real camera.
- The sentence is one of three fixed paraphrases per task; no other wording was recorded.

## License

The `LICENSE` file in this repository covers the code only. No license is granted for the data. [confirm: Khoi chooses before the data is shared.]

## Check

```
env -u PYTHONPATH uv run python tools/check_dataset_card.py docs/DATASET.md \
  runs/20261208T185319Z-lerobot-export runs/20261123T220050Z-lerobot-export runs/20261123T220107Z-lerobot-export \
  runs/20261209T135325Z-lerobot-export runs/20261209T140721Z-lerobot-export
```
