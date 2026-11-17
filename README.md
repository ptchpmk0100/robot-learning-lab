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

## Robust state policy (B2)

The state policy of teleop-il (80 demos plus 626 transformed copies) scored 84/100 on `size` and 93/100 on `start_pose`.
B2 retrains it with copies made under the stress conditions and with push-recovery copies, three training seeds, and
scores it on the same conditions. The pass rule was fixed before any retrained number existed: on the mean of the three
seeds, every condition whose baseline mean is under 90/100 must reach 90, `standard` loses at most 3 points, and the
null checks pass. Only `size` was bound (baseline mean 84.0).

```
env -u PYTHONPATH uv run python -m rll.copies vendor/teleop-il/datasets/human_demos_100              # condition copies, seeds 2000-2999
env -u PYTHONPATH uv run python -m rll.copies vendor/teleop-il/datasets/human_demos_100 --recovery   # recovery copies, seeds 3000-3999
env -u PYTHONPATH uv run python -m rll.train_b2 --seed N --old-copies vendor/teleop-il/datasets/transformed_copies_798 \
    --condition-copies <condition-copies>/dataset --recovery-copies <recovery-copies>/dataset            # N = 0, 1, 2
env -u PYTHONPATH uv run python -m rll.policy_scores --conditions-from runs/20261116T162305Z-stress-scores/result.json --policy <folder> ...
env -u PYTHONPATH uv run python -m rll.b2_verdict <baseline result.json> <new result.json>               # exit 0 pass, 10 fail, 2 inputs differ
```

Each command writes a new folder under `runs/`. Training took about 26 minutes per seed on the local CPU with the three
seeds in parallel (verified: `seconds` in each `run.json`, e.g. 1562 s for seed 0).

**Training data** (verified: `runs/20261116T182532Z-b2-policy/run.json`, identical for the three seeds): 80 demos, 626 old
copies, 624 condition copies and 526 recovery copies, 256292 rows of which 1242 are left out (the rows inside a push).
Only copies of the 80 training demos are used; the 20 validation demos have no copies in training. Condition copies keep
797 of 1000 tries (`turned`, `size`, `heavy_slippery`, `start_pose`, 250 tries each); recovery copies keep 688 of 1000
(verified: the `counts` in each dataset manifest).

**Result** (verified: `rll.policy_scores`, exit 0 for both, 100 development v2 seeds 40000-40099 per cell, null checks pass
in every row; baseline `runs/20261116T172821Z-policy-scores`, new `runs/20261117T101612Z-policy-scores`). Cells are the
three training seeds, then the mean:

| condition | baseline | new |
|---|---|---|
| standard | 100 100 100 → 100.0 | 100 100 100 → 100.0 |
| turned | 100 100 99 → 99.7 | 100 100 100 → 100.0 |
| size (bound) | 85 91 76 → 84.0 | 100 100 99 → **99.7** |
| heavy_slippery | 100 100 100 → 100.0 | 100 100 100 → 100.0 |
| start_pose | 97 89 94 → 93.3 | 100 95 98 → 97.7 |
| push | 98 99 97 → 98.0 | 100 100 99 → 99.7 |
| noise | 100 100 88 → 96.0 | 87 97 90 → 91.3 |
| delay | 100 100 100 → 100.0 | 100 100 100 → 100.0 |

**Verdict:** PASS (verified: `rll.b2_verdict` on the two files above, exit 0, `runs/20261117T102537Z-b2-verdict`). `size`
rose from 84.0 to 99.7 and `standard` stayed at 100.0. The held-out v2 seeds 30000-30099 were not scored: B2 has no
chosen configuration yet.

**A cost we did not fix: noise.** The mean fell from 96.0 to 91.3 and one seed scored 87. The rule does not bind it (its
baseline was above 90) and no noise data was trained. The drop is smaller than the spread between seeds inside either
set (baseline 88 to 100, new 87 to 97), and the reactive expert itself lifts only 94/100 at this noise level, so we
read it as within seed spread (claim: a reading of the table above, not a test). Noise-aware training is left for the
slice that sets the camera accuracy budget, so that the policy's noise tolerance is measured before it is changed.

### Why these choices
- **Pass rule fixed first, and per-seed minima printed but not ruled on.** With three seeds of 100 episodes the mean is
  the steadier number; the minima are shown so a bad seed cannot hide.
- **Recovery copies are re-anchored, not replayed open loop.** The push lands at the drawn step, the path is blended over
  10 steps to the settled cube, and the copy is kept only if the cube moved at least 2 cm at the settle point and then
  lifts. Rows from the push step to the settle step are never labels, because the arm there is reacting to a cube the
  demo never saw. Claim (earlier session, no command in this one): replaying the original path open loop under a push
  lifted 19 of 60 copies.
- **The displacement is measured at the settle point.** Claim (earlier session): a first version counted movement
  during the grasp and 79 of 767 kept copies had never moved 2 cm; that run is discarded and not used.
- **Copies store plain state, not environment snapshots.** Claim (earlier session): snapshots from the condition
  environment did not survive the dataset round trip, so each episode stores plain state and replays from it.
- **Noise and delay get no copies, push goes to recovery.** Noise and delay corrupt what the policy sees, not the path a
  demo takes, so a transformed path cannot teach them.
- **The verdict is a command, not a reading.** It exits 2 on unreadable files, a file without a `standard` row, or two
  files scored on different seeds, episode counts or condition ranges, so a mismatch can never look like a pass.
- **Not done:** noise-aware training, a held-out v2 score for the new policies, and Kaggle or Colab training (not needed:
  the local CPU was enough).
