# robot-learning-lab

A breadth-first extension of [teleop-il](https://github.com/ptchpmk0100/webcam-teleop-imitation): webcam hand teleop of
a simulated SO-101 arm, demonstrations, and imitation policies that lift a cube (100/100 held-out in simulation).

This repository builds on that finished project, pinned as a git submodule (`vendor/teleop-il`), and extends it one
verified step at a time: stress testing, data generation, policy designs, deployment and more. Work in progress.

```
git clone --recurse-submodules <this repo>
env -u PYTHONPATH uv sync
(cd vendor/teleop-il && ./scripts/fetch_assets.sh)      # robot model, hand model, ONNX Runtime (pinned)
env -u PYTHONPATH uv run pytest
```

## Stress suite (A1)

Named stress conditions on the same pick-and-lift task, so that policies can fail again and progress can be measured.
Each condition is a pure function of condition and seed, is proven solvable by a scripted expert before any policy is
scored on it, and is checked against the null policies. Code: `src/rll/`, tests: `tests/`.

```
env -u PYTHONPATH uv run python -m rll.stress_scores     # every condition, expert gate, null checks (about 12 min)
env -u PYTHONPATH uv run python -m rll.sweep             # noise and delay sweep and the camera accuracy budget (about 8 min)
```

Both write a new folder under `runs/` and exit 0 only if every kept gate and null check passes. Seeds: development v2
40000-40099 for every gate; held-out v2 30000-30099 is declared and not scored yet.

**Result** (verified: `stress_scores`, exit 0, `runs/20261116T162305Z-stress-scores`; 100 seeds each, null checks pass in
every row):

| condition | range kept | gate expert | foundation expert (unmodified) |
|---|---|---|---|
| standard | default | 100/100 | 100/100 |
| turned | cube yaw ±45° | 100/100 | 100/100 |
| size | cube half-edge 1.5 to 2.5 cm | 100/100 | 100/100 |
| heavy_slippery | mass ×0.5 to ×3, gripper friction ×0.5 to ×1.5 | 100/100 | 100/100 |
| start_pose | five arm joints ±0.2 rad | 98/100 | 98/100 |
| push | cube velocity 0.675 m/s at a control step in 20 to 60, random direction | 100/100 (reactive) | 20/100 |
| noise | 5 mm per axis on the observed cube position (halved once from 10 mm) | 94/100 (reactive) | 95/100 |
| delay | observed cube pose 2 control steps old | 100/100 (reactive) | 100/100 |

The reactive expert also lifts 100/100 on standard.

**Camera accuracy budget** (verified: `rll.sweep`, exit 0, `runs/20261116T161640Z-stress-sweep`): the reactive expert
lifts 100/100 at 0 and 2 mm of position noise, 94/100 at 5 mm, 66/100 at 10 mm and 22/100 at 20 mm, so the budget (the
largest noise with at least 95 of 100, every smaller noise also passing) is **2 mm**. A delay of 1, 2 or 4 control steps
costs nothing (100/100 each), because the cube is at rest until pushed.

### Why these choices
- **Gate of 90 of 100, halving at most three times.** A condition is only worth scoring policies on if a scripted expert
  can solve it. A condition under 90 has every range halved toward its default (at most three times, else dropped and
  reported), so no range is tuned by eye. Standard is never halved: missing there fails the run.
- **Push strength by a rule written before the run.** The foundation expert must need reaction on `push` (at most 50 of
  100). At the proposed 0.2 m/s the cube slides about 2 mm and the foundation expert lifted 30 of 30 seeds (claim: a probe
  on 30 development v2 seeds, not a scored result), so the rule raises the speed ×1.5, at most three times, and never
  loosens the gate. It stopped at 0.675 m/s, where the foundation expert lifts 20 of 100.
- **Reactive expert follows the cube until step 85,** when the gripper starts closing. The foundation expert starts
  descending at step 40 and a push may land up to step 60, so following only until descent would miss pushes that land
  during it.
- **Friction acts on the gripper, not the cube.** The gripper's geoms outrank the cube's in MuJoCo, so the cube geom's
  friction is ignored in the grasp (verified by reading the contact friction in a test). `friction_scale` therefore scales
  the gripper's priority geoms.
- **Noise needed halving** because the reactive expert follows each noisy reading (66 of 100 at 10 mm in the sweep); a
  smoother expert would likely do better than the 2 mm budget, which is a finding about this expert, not a hard limit.
- **Standard is bit-identical to the frozen environment** (tested on 100 development v1 seeds and on cube-pose traces), so
  the suite cannot change recorded results unnoticed.
- **Not built yet:** an optional `--policy` argument on the command (ticket 30, once policy loading is defined), and any
  scoring of held-out v2.
