# robot-learning-lab

**Simulation only. No physical robot was used.** A simulated SO-101 arm (MuJoCo) learns to lift a cube, put it on a marker, or sort a cube into a named tray (the three-tray ACT results are in the table below).

![A simulated SO-101 arm, driven by the trained ACT policy, picks up a green cube](docs/media/act_lift.gif)

The ACT lift policy trained on 100 demos, running alone: camera image and joint positions in, no human and no assist while
it runs (in its training demos the grasp itself was done by a grasp assist). One success, not the success rate (see the table):
seed 40000, the lowest successful one. The view is a viewer camera, not the policy's own. GIF made from
`docs/media/lift_seed40000_success.mp4`.

**The question.** A new robot task needs demonstrations and a trained policy. How far can a webcam and free GPUs get in
simulation, and where does it fail? Motivation only, nothing here reproduces these papers: camera-based teleoperation as a
low-cost way to collect demonstrations ([AnyTeleop](https://arxiv.org/abs/2307.04577)) and cheaper vision-language-action
training ([SmolVLA](https://arxiv.org/abs/2506.01844)).

```mermaid
flowchart LR
  A["1. Demonstrate<br>lift: webcam hand teleop + grasp assist<br>place: scripted expert"] --> B["2. Data<br>LeRobot dataset<br>96x128 image, 6 joints"]
  B --> C["3. Train<br>ACT, SmolVLA<br>free GPUs"]
  C --> D["4. Score<br>closed loop in MuJoCo<br>null checks"]
  S["Separate: an earlier state policy<br>(reads the true cube pose, not the policies above)<br>runs in ONNX/C++, ROS 2, browser"]
```

Code: [teleop](https://github.com/ptchpmk0100/webcam-teleop-imitation) · [export](src/rll/lerobot_export.py) · [ACT training](tools/colab_train.py) · [SmolVLA training](tools/kaggle_smolvla.py) · [harness](src/rll/policy_harness.py) · [ROS 2](ros2/rll_ros2)

| Stage | Result | Source |
|---|---|---|
| Data | 100 human lift demos (with grasp assist), 16075 frames; 100 scripted place demos | [2] |
| ACT from the camera, lift | **58/100** (bar 80, not reached); 62/100 executing 50 actions per prediction | [1], [7] |
| ACT from the camera, place | **52/100** (bar 80, not reached); 46/100 executing 50 actions per prediction | [1], [7] |
| SmolVLA (a vision-language-action model), LoRA, 2000 steps | lift 1/100, place 0/100: it has not learned the task (that scoring's sampling noise was not seeded, so a rerun can differ) | [3] |
| SmolVLA, action expert only (`frozen_100`), one scoring on development seeds | lift 28/100, place 4/100: below the bar. VLA work is in progress | [6] |
| ACT from two cameras, sorting into a named tray (one model per tray) | right 61, left 36, middle 49 of 100 on development seeds (bar 80, not reached; go-on bar 30 met) | [8] |
| ACT from two cameras, sorting, one model for all three trays (run F) | left 63, middle 72, right 66 of 100 on development seeds (bar 80, not reached; go-on bar 30 met); a second scoring of the same checkpoint gave 70, 77, 66 | [10] |
| SmolVLA, sorting memorize test (replay of 6 training demonstrations; training seeds, not a score on development seeds) | 0 of 6, three times: it has not learned to start the task | [9] |
| Scripted expert (reads simulator state) | 100/100 on both tasks | [4] |
| Do-nothing and random policies | 0/100 | [5] |

Success is read from simulator state. Development seeds, not held-out; one training seed.

In words: **bar 80** is the target of 80 successes out of 100 episodes; **go-on bar 30** is the lowest score that was judged worth continuing with; **development seeds** are simulator seeds used to score during development (the **held-out** seeds are kept for one final score); **null checks** are the do-nothing and random policies, which must score about 0. Seed blocks: **tune** seeds choose a checkpoint, **development** seeds score it, **held-out** seeds are for one score at the end; no held-out ACT or SmolVLA score exists yet. Every score in the table above is on development seeds (the sorting checkpoints were chosen on tune seeds), except the memorize test.

**Not done:** no real robot, no working VLA result yet (SmolVLA fails even the sorting memorize test), no ACT score of 80 on lift, place or any sorting tray, no held-out score for ACT or SmolVLA, no `ros2_control` controller.

[Architecture](docs/ARCHITECTURE.md) · [Failure and fix log](docs/FIXLOG.md) · [Data card](docs/DATASET.md)

## Demo videos

| Video | What it shows | What it is not |
|---|---|---|
| [human_teleop_replay_seed4216.mp4](docs/media/human_teleop_replay_seed4216.mp4) | A recorded human demonstration: webcam hand tracking steers the SO-101 arm to put the green cube in the right tray (312 steps; top, front and wrist views). Replayed from the stored episode. Script: `scripts/human_demo_video.py`. | Not a live run and not a learned policy. |
| [sort_expert_illustration.mp4](docs/media/sort_expert_illustration.mp4) | The scripted expert (it reads simulator state) putting the green cube in each of the three trays, first development seed once per tray, front and wrist views. Script: `scripts/sort_video.py`. | An illustration, not a score and not a learned policy. |

The ACT policy clips (one success and one failure per task) are listed under [Policy videos](#policy-videos-s1a7b).

<details>
<summary>Commands behind the numbers</summary>

The `runs/` folders are not committed, so these commands run only on the machine that made them.

- [1] verified (`env -u PYTHONPATH uv run python -m rll.demo_curve table runs/20261209T162046Z-policy-harness runs/20261209T162151Z-policy-harness runs/20261209T183302Z-policy-harness runs/20261209T183415Z-policy-harness runs/20261209T183340Z-policy-harness runs/20261210T124316Z-policy-harness runs/20261210T212512Z-policy-harness runs/20261210T220541Z-policy-harness`, exit 0).
- [2] verified (`env -u PYTHONPATH uv run python tools/check_dataset_card.py docs/DATASET.md runs/20261208T185319Z-lerobot-export runs/20261123T220050Z-lerobot-export runs/20261123T220107Z-lerobot-export runs/20261209T135325Z-lerobot-export runs/20261209T140721Z-lerobot-export`, exit 0).
- [3] verified (`cat runs/20261209T235625Z-policy-harness/table.txt`, exit 0).
- [4] verified (`cat runs/20261209T120118Z-policy-harness/table.txt`, exit 0).
- [5] verified (`grep -h '^null ' runs/20261209T162046Z-policy-harness/table.txt runs/20261209T162151Z-policy-harness/table.txt runs/20261209T183302Z-policy-harness/table.txt runs/20261209T183415Z-policy-harness/table.txt runs/20261209T183340Z-policy-harness/table.txt runs/20261210T124316Z-policy-harness/table.txt runs/20261210T212512Z-policy-harness/table.txt runs/20261210T220541Z-policy-harness/table.txt runs/20261209T235625Z-policy-harness/table.txt`, exit 0).
- [6] verified (`cat runs/20261211T100756Z-policy-harness/table.txt`, exit 0).
- [7] verified (`cat runs/20261211T101411Z-policy-harness/table.txt runs/20261211T102344Z-policy-harness/table.txt`, exit 0).
- [8] verified (right: `bash scripts/score_act_run.sh runs/20261212T185842Z-sort-act-right-noisy`, left: `TRAY=left bash scripts/score_act_run.sh runs/20261213T073219Z-sort-act-left`, middle: `TRAY=middle bash scripts/score_act_run.sh runs/20261213T130023Z-sort-act-middle`, exit 0 each; the dev-seed folders are `runs/20261213T001546Z-sort-harness`, `runs/20261213T125928Z-sort-harness`, `runs/20261213T181049Z-sort-harness`). One run per tray; run C, right tray without human demonstrations, scored 55.
- [9] claim (source: the memorize entries in the S1 section below, each with its command and run folder).
- [10] verified (`TRAY=all bash scripts/score_act_run.sh runs/20261213T213102Z-sort-act-all`, exit 0; `cat runs/20261214T033550Z-sort-harness/table.txt`, exit 0). The second scoring (70, 77, 66) is verified (`cat runs/20261214T100207Z-sort-harness/table.txt`, exit 0).

</details>

## Summary (updated 2026-12-14)

An SO-101 arm in the MuJoCo simulator lifts a green cube or puts it on a blue marker. Everything below is simulation; no
real robot has run these policies. Success is read from the simulator's state, never from the policy.

Letters and numbers like B2, C1 or S1 in this README name the build steps; see [Architecture](docs/ARCHITECTURE.md). **LoRA** is a way to train only small added layers of a large model; `frozen_100` is a SmolVLA run that trains only its action part.

**Terms.** **ACT** is a transformer that predicts a chunk of future moves; in training it also learns a hidden code z (a VAE), which is set to zero at run time so the output is repeatable. **ONNX** is a portable file format for a trained network. Slices with a letter and number that are not in the progress table (C2, C3, D3, D4, E3) are planned and not built.

**What each policy sees** differs, so scores from different groups do not compare:
- **Privileged simulator state:** the small state policies (B2, C1, D2, J1, I1, O2) read the cube's true pose; the place
  policy (G1) also reads the true target; the PPO reach policy (H1) reads the joints, the gripper position and the true target.
- **Camera estimate:** E1 replaces the true cube pose with a geometric estimate from the simulated camera.
- **Camera image:** the LeRobot ACT and SmolVLA policies below read the simulated camera image and the six joint positions
  (SmolVLA also reads the task sentence). The ACT-style transformer of C1 is a different model, on simulator state.

**ACT from the camera image** (one model per task, 20000 training steps, one training seed per point; 100 development seeds,
not held-out):

| training demos | lift | place |
|---|---|---|
| 100 | 58/100 | 52/100 |
| 50 | 39/100 | 17/100 |
| 25 | 36/100 | 12/100 |
| 10 | 15/100 | 1/100 |

None reaches the bar of 80 declared before scoring. Lift demos are human webcam
teleop with grasp assist; place demos come from a scripted expert. The table is verified
(`env -u PYTHONPATH uv run python -m rll.demo_curve table runs/20261209T162046Z-policy-harness runs/20261209T162151Z-policy-harness runs/20261209T183302Z-policy-harness runs/20261209T183415Z-policy-harness runs/20261209T183340Z-policy-harness runs/20261210T124316Z-policy-harness runs/20261210T212512Z-policy-harness runs/20261210T220541Z-policy-harness`, exit 0).

**SmolVLA is not working yet.** The first configuration scored in the simulator (LoRA, 100 demos per task, one model for both
tasks, 2000 steps) lifts 1/100 and places 0/100, verified (`cat runs/20261209T235625Z-policy-harness/table.txt`, exit 0). On
its own training frames its action error is 0.97 (lift) and 0.90 (place) of the error from holding still; the ACT models
score 0.34 and 0.13 on the same frames (lower is better), verified (`cat runs/20261210T134131Z-frame-check/table.txt`, exit 0).
Too little training is the leading explanation, not a proven one. A second configuration (`frozen_100`, action expert
only) does better in one scoring on the development seeds, lift 28/100 and place 4/100, still below the bar:
verified (`cat runs/20261211T100756Z-policy-harness/table.txt`, exit 0).

**Sorting a cube into a named tray (three trays, ACT from two cameras).** One ACT model per tray, trained on 100 noisy scripted
demonstrations of that tray (noisy: 5 mm Gaussian noise added to the expert's hand target while the clean action is stored as the training label; the right tray also with 9 webcam demonstrations in one of its two runs), scored on the 100
development seeds, one run per recipe, do-nothing and random policies 0/100 each:

| tray | dev score | against the bars (go-on 30, working 80) |
|---|---|---|
| right | 61 (with webcam demos), 55 (without) | go-on met, working not met |
| left | 36 | go-on met, working not met |
| middle | 49 | go-on met, working not met |

The two right-tray runs are not a controlled comparison: the one with webcam demonstrations has 127 training episodes, the one without has 100. The webcam demonstrations are not shown to help (6 points apart, under the 15-point rule written before the runs: a difference under 15 points on 100 seeds is not called a difference, because one scoring of the same checkpoint moves by up to about 9 points; the rule is in `docs/BARS.md`). The same checkpoint
scores up to about 9 points differently from one scoring run to the next. Sorting the failed episodes by how far they got:
the hand reached the cube in every failed episode on all three trays, and most failures stop at "cube grasped but never
lifted" (20 of 35 right, 37 of 69 left; 23 of 52 on the middle tray, where 21 more lifted it but did not reach the tray), so
the approach is not where this recipe fails. Held-out seeds are not used yet. Claim (source: the entries "ACT on the right tray
...", "ACT on the left tray ...", "ACT on the middle tray ..." and "Where the failed episodes stop" in the S1 section below,
each with its command and run folder).

One model for all three trays (run F) scored 63, 72 and 66 of 100 on the development seeds, see the first table; v1, v2 and v3 in the lines below name separate blocks of seeds, listed in `docs/BARS.md` and `src/rll/seeds.py`.

**Null-policy checks.** The nine harness runs behind the ACT and LoRA SmolVLA scores also score a do-nothing and a random policy,
which succeed 0/100 on every task scored (the allowance is 0 and at most 2): verified
(`grep -h '^null ' runs/20261209T162046Z-policy-harness/table.txt runs/20261209T162151Z-policy-harness/table.txt runs/20261209T183302Z-policy-harness/table.txt runs/20261209T183415Z-policy-harness/table.txt runs/20261209T183340Z-policy-harness/table.txt runs/20261210T124316Z-policy-harness/table.txt runs/20261210T212512Z-policy-harness/table.txt runs/20261210T220541Z-policy-harness/table.txt runs/20261209T235625Z-policy-harness/table.txt`, exit 0).
The scripted expert, which reads simulator state, scores 100/100 on both tasks, verified (`cat runs/20261209T120118Z-policy-harness/table.txt`, exit 0).
The run folders under `runs/` are not in the repository, so these commands work only on the machine that made them.

```
git clone --recurse-submodules https://github.com/ptchpmk0100/robot-learning-lab.git
cd robot-learning-lab
env -u PYTHONPATH uv sync
(cd vendor/teleop-il && ./scripts/fetch_assets.sh)      # robot model, hand model, ONNX Runtime (pinned)
env -u PYTHONPATH uv run pytest                  # everything
env -u PYTHONPATH uv run pytest -m 'not slow'    # without the slowest tests (marked `slow`), about 10 minutes on the development machine (a GTX 1650 PC)
```

## Progress

One thin, verified level per development path, in the order A1, B2, C1, D2, E1, F1, G1, H1, I1, J1, K1, L1, N1, O2, P1, then the S1 series.
Each result and the command that prints it are in the section linked.

| Slice | What it adds | Result | Section |
|---|---|---|---|
| A1 | Named stress conditions, expert gate, null checks | merged | [Stress suite](#stress-suite-a1) |
| A2 | Progress metrics beyond lift or no lift (closest approach, time to lift, slips, joint-limit hits, smoothness) | PASS: metrics agree with the harness's success flag on every episode (4 policies x 100 seeds); expert and state policy 100 of 100, do-nothing 0, random 0 | [Progress metrics](#progress-metrics-a2) |
| A3 | Sequential comparison of two policies: stop scoring when the evidence decides, at a fixed error rate | PASS: over 10 000 simulated comparisons per case a winner is declared for equal policies in at most 2.8 percent (bound 5), the wrong winner in at most 0.07 percent; policy v2 beats random after 9 of 100 seeds | [Sequential comparison](#sequential-comparison-a3) |
| B2 | Retraining with condition and recovery copies | PASS: `size` 84.0 to 99.7, `standard` 100.0; the mean fell on noise (96.0 to 91.3) | [Robust state policy](#robust-state-policy-b2) |
| C1 | Swappable policy designs, ACT-style transformer | gate passed: mlp 100, act 100, 97, 100 of 100 | [Policy designs](#swappable-policy-designs-and-an-act-style-transformer-c1) |
| D2 | Injected latency, 0 to 300 ms | seven policies scored | [Injected latency](#injected-latency-d2) |
| E1 | Cube position from the camera | six of eight rows lift 96-100 of 100; the gate fails on two ACT seeds | [Camera estimator](#cube-position-from-the-camera-e1) |
| F1 | Teleop quality numbers | controller error 1.50 mm and lag pass; jitter 1.62 mm fails; the webcam's distance scale (checked against a ruler on the desk) not measured | [Teleop quality](#teleop-quality-numbers-f1) |
| G1 | Place at a marked target | held-out v2: 94, 98 and 99 of 100 (bar 50) | [Place at a target](#place-at-a-marked-target-g1) |
| H1 | PPO (a reinforcement-learning algorithm) on CPU learns to reach a point | held-out v2: 100, 100 and 100 of 100 (bar 90) | [Reinforcement learning: reach](#reinforcement-learning-reach-a-point-h1) |
| I1 | ROS 2 policy node and simulator bridge in lock step | equal to the C++ rollout on 100 of 100 seeds, height gap 0 m; a stale command is caught | [ROS 2 bridge](#ros-2-policy-node-and-simulator-bridge-i1) |
| J1 | Joint, speed and workspace limits as a filter around any policy | state never past a limit on 11 rows of 100 seeds for two policies (B2, ACT); lifts not lower fails: ACT loses 1 to 4 lifts on seven rows | [Safety filter](#safety-filter-j1) |
| K1 | One task sentence per episode, stored beside the data | PASS: 100 lift demos, 798 lift copies and 100 place demos labelled and checked (exit 0 each); the wrong task fails (exit 1) | [Task sentences](#task-sentences-k1) |
| L1 | Physics randomisation (timestep, solver, contact softness) as stress conditions | PASS: expert lifts 96 to 100 of 100 on all four; solver and the combined condition needed one halving | [Physics conditions](#physics-conditions-l1) |
| N1 | LeRobot v3.0 export of the demo datasets, with a round trip through LeRobot's own loader | PASS: 100 lift demos, 798 lift copies and 100 place demos exported and read back (exit 0 each), largest difference 1.2e-07 against a 1e-6 bar | [LeRobot export](#lerobot-export-n1) |
| O2 | The state policy running in a browser (MuJoCo WebAssembly and onnxruntime-web), checked against Python | PASS: success flag and step count equal on 10 of 10 development seeds, height gap 4.4e-07 m (bar 5 mm); do-nothing and random equal on 100 of 100 | [Policy in the browser](#policy-in-the-browser-o2) |
| P1 | Sensor fusion: a Kalman filter that tracks the cube through a 1 s occlusion | part A PASS in simulation: fused error at most 8.02 mm through the occlusion on 100 of 100 seeds (budget 10 mm); the calibration pipeline passes against a known synthetic camera (reprojection 0.187 px); marker tracking passes two of the three bars its command gates on synthetic frames and fails the dropout bar (63 mm against 10 mm with 3 mm position noise); printing the sheet, photographing it and recording marker clips need your hands and are not done | [Kalman filter and cube tracking](#kalman-filter-and-cube-tracking-p1) |
| S1/A1 | Colab feasibility spike: do ACT, SmolVLA and Diffusion Policy train on the lift image export on a free T4 | PASS: ACT, SmolVLA with LoRA and Diffusion Policy trained; SmolVLA with every weight trained ran out of memory (exit 1, recorded as a result) | [Colab spike](#colab-feasibility-spike-s1a1) |
| S1/A2 | Closed-loop harness for policies that see an image, the joints and a sentence (LeRobot policies run in a second environment) | PASS: do-nothing 0/100 and random 0/100 on lift and place; the scripted expert 100/100 on both, over three paraphrases | [Policy harness](#policy-harness-s1a2) |
| S1/A1c | A dataset card for the lift and place demos, with a check that compares every number in it with the exports | PASS: 50 fields matched in 5 exports (exit 0); a card with one frame count edited fails (exit 1); the place demos are scripted, the lift demos human | [Dataset card](#dataset-card-s1a1c) |
| S1/A7c | A failure and fix log, checked against git: each row names the fix commit, its evidence and the command that checks it again | PASS: 20 fixes checked (7 seeded from the repo's FIX commits, F8 to F20 added since) (exit 0); a wrong hash fails (exit 1) | [Failure and fix log](#failure-and-fix-log-s1a7c) |
| S1/A3b | An architecture diagram of the closed loop (sentence, image and state in, joint targets out, success read from the simulator), checked against the code | PASS: 22 citations matched (exit 0); a name that is not in its file fails (exit 1) | [Architecture diagram](#architecture-diagram-s1a3b) |
| S1/A3 | Bars, seeds, data-efficiency points, parameter-study rows and the held-out rule, declared before any trained policy is scored | DECLARED: `docs/BARS.md` committed; `tools/check_bars_first.py` exits 0 and would exit 1 for an older score folder | [Bars first](#bars-first-s1a3) |
| S1/A4 (prep) | Colab notebook, runner and checker that train ACT per task at 10, 25, 50 and 100 demos; one 8-step run trained, checked and scored locally | local end to end: summary exit 0, harness exit 0; since run on Colab (100, 50 and 25 demos) and on Kaggle (10 demos) | [ACT training bundle](#act-training-bundle-s1a4) |
| S1/A4 core | ACT from the camera image, one model per task, 100 demos, scored in the closed loop | lift 58/100, place 52/100; both below the bar of 80; do-nothing and random 0/100 | [ACT closed-loop scores](#s1a4-core-how-the-two-act-policies-score-in-the-closed-loop) |
| S1/A4b | ACT success against the number of demos | lift 15, 36, 39, 58 and place 1, 12, 17, 52 of 100 at 10, 25, 50, 100 demos | [Demo curve](#s1a4b-act-success-against-the-number-of-demos-development-v2) |
| S1/A6 | SmolVLA with LoRA: first closed-loop score and a check on its own training frames | lift 1/100, place 0/100; it has not learned its demos | [SmolVLA first result](#s1a6-first-result-smolvla-with-lora-scores-near-zero) |
| S1/A7 | One table of success and latency per trained policy, task and sentence, built from the harness runs and compared with this README | PASS on development v2: the table below matches nine harness runs (exit 0); it holds no held-out score | [Policy comparison table](#policy-comparison-table-s1a7) |
| S1/sorting | ACT from two cameras sorts the green cube into a named tray (one model per tray, then one model for all three) | 36 to 72 of 100 on development seeds; working bar 80 not reached | [Sorting scene](#sorting-scene-s1) |
| S1/A7b | Clips of the 100-demo ACT policies, one success and one failure per task, with labels checked against the harness | PASS: 4 clip labels match simulator state (exit 0 for each manifest); the check needs the local run folders | [Policy videos](#policy-videos-s1a7b) |

## Stress suite (A1)

Named stress conditions on the same pick-and-lift task, so that policies can fail again and progress can be measured.
Each condition is a pure function of condition and seed, is proven solvable by a scripted expert before any policy is
scored on it, and is checked against the null policies. Code: `src/rll/`, tests: `tests/`.

```
env -u PYTHONPATH uv run python -m rll.stress_scores     # every condition, expert gate, null checks (about 12 min)
env -u PYTHONPATH uv run python -m rll.sweep             # noise and delay sweep and the camera accuracy budget (about 8 min)
```

Both write a new folder under `runs/` and exit 0 only if every kept gate and null check passes. Seeds: development v2
40000-40099 for every gate; held-out v2 30000-30099 is declared and not scored in this slice (G1 and H1 later scored it for
place and reach).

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
- **Friction acts on the gripper, not the cube.** A geom is a collision shape in MuJoCo; the gripper's shapes take priority over the cube's, so the cube geom's
  friction is ignored in the grasp (verified by reading the contact friction in a test). `friction_scale` therefore scales
  the gripper's priority geoms.
- **Noise needed halving** because the reactive expert follows each noisy reading (66 of 100 at 10 mm in the sweep); a
  smoother expert would likely do better than the 2 mm budget, which is a finding about this expert, not a hard limit.
- **Standard is bit-identical to the frozen environment** (tested on 100 development v1 seeds and on cube-pose traces), so
  the suite cannot change recorded results unnoticed.
- **Not built yet:** an optional `--policy` argument on the command (ticket 30, once policy loading is defined), and any
  scoring of these conditions on held-out v2.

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

## Swappable policy designs and an ACT-style transformer (C1)

A policy design is a network and its loss behind one contract: raw state `(B, 6)` in, a raw chunk `(B, 20, 4)` out (moves in
metres and a closed logit), normalisation inside, the contract of `teleop_il.policy_v2`. The harness policy, the ONNX export
and the scorer therefore take any design unchanged. Two designs exist: `mlp` (the foundation's network, wrapped) and `act`
(a transformer encoder-decoder trained as a conditional VAE; z = 0 and no chunk read at inference, so the graph is
deterministic).

The **expert-clone gate** (a pass bar set in the earlier teleop-il project, its ticket 20, unchanged): train on the 80 training demos of the scripted-expert
data, then lift at least 90 of 100 development seeds 20000-20099, null checks passing, and the exported ONNX within 1e-4 of
PyTorch. `rll.design_gate` exits 0 only if all three hold, and only if it trained on exactly 80 demos and scored exactly 100
seeds (checks added in review; the four runs below satisfy them: `train_episodes` 80 and `n` 100 in each `result.json`).

```
D=<teleop-il checkout>/runs/expert_data_20261114_235944        # 100 expert demos, 80 train / 20 val; made in teleop-il, not committed
env -u PYTHONPATH uv run python -m rll.design_gate --design act --data $D --seed N       # N = 0, 1, 2; exit 0 pass, 1 fail
env -u PYTHONPATH uv run python -m rll.design_gate --design mlp --data $D --seed 0       # control: the foundation's design
env -u PYTHONPATH uv run python -m rll.train_design --design act --data DIR --seed N     # training only
env -u PYTHONPATH uv run python -m rll.policy_latency --policy <policy folder>          # one ONNX call, median and p95
```

**Result** (verified: each `rll.design_gate` command above, exit 0, `result.json` in the folder named; 100 development seeds,
null checks pass in every row; the gate may be tried at most 3 times (cycles); it passed on the first, and the network and its training
settings were not changed after any gate score; the exact command of each row is in the `command` field of its `result.json`):

| design | seed | lifts of 100 (95% CI) | ONNX max difference | training | folder |
|---|---|---|---|---|---|
| mlp | 0 | 100 (0.96-1.00) | 9.2e-05 | 22 s | `runs/20261117T133035Z-design-gate` |
| act | 0 | 100 (0.96-1.00) | 3.6e-05 | 2477 s | `runs/20261117T133138Z-design-gate` |
| act | 1 | 97 (0.92-0.99) | 4.2e-05 | 3028 s | `runs/20261117T141427Z-design-gate` |
| act | 2 | 100 (0.96-1.00) | 2.7e-05 | 2188 s | `runs/20261117T150555Z-design-gate` |

Size and speed (verified: `rll.policy_latency` on the seed-0 folders, exit 0, `runs/20261117T154354Z-policy-latency` and
`runs/20261117T154356Z-policy-latency`): the MLP has 88,144 parameters and takes a median 0.047 ms per call (p95 0.065);
the ACT has 948,676 and takes 0.970 ms (p95 1.323), on the CPU provider of ONNX Runtime.

**What this does and does not say.** The transformer clones the expert as well as the MLP does on this task (97 to 100 against
100), at about 11 times the parameters, 20 times the time per call and 100 to 140 times the training time. On a 6-number
state observation a transformer has little to add; the comparison that matters (stress conditions, three seeds each) is C3,
and the image-input versions come later. The three misses of seed 1 were not analysed. Training ran on the local CPU; no
Kaggle, Colab or GPU build was used.

### Why these choices
- **The seam is `rll.designs`, outside the frozen foundation.** Its training loop copies `teleop_il.policy_v2.train` (same
  seeding order, batches, optimiser); a test checks the MLP trained through it equals the foundation's own output within 1e-6.
- **The latent is dropped at inference (z = 0).** The exported graph takes the observation alone, so it keeps ONNX contract v2
  and is deterministic. The KL term is kept so that the z = 0 prediction is meaningful; the overfit test's 0.75 limit checks it. An earlier scratch measurement of this is dropped, because its script was not kept.
- **The graph keeps a dynamic batch size.** A first version fixed it at 2 (built zeros and queries from the batch length); a
  test that runs the graph at batch sizes 1 and 37 caught it.
- **Not done:** flow matching (C2), the three-design comparison (C3), image inputs, held-out scoring, C++ parity of the ACT graph.

## Injected latency (D2)

The rollout can make every chunk arrive late: a chunk requested from the observation of step t arrives at step t+k and is
played from index k, anchored at the gripper position the network saw at the request; until the first chunk arrives the arm
holds the pose it started in. Delays are whole 50 ms control steps of simulated time, 0 to 300 ms (0 to 6 steps); a value
between steps is refused. Requests keep the plain policy's schedule (every step for the ensemble), so only latency changes,
not network speed. This is not the stress suite's `delay` condition, which makes the *observed cube pose* old; here the
observation is fresh and the answer is old. Code: `src/rll/delayed_policy.py`, `src/rll/latency_scores.py`.

```
env -u PYTHONPATH uv run python -m rll.latency_scores --policy <policy folder> [--policy ...]    # about 15-25 min per policy
```

It scores the standard task on development v2 seeds 40000-40099 at 0, 50, ..., 300 ms, runs the null checks, writes a new
folder under `runs/`, and exits 0 only if the null checks pass and the 0 ms row equals the plain policy's seed for seed.
A low score at a long delay is a measurement, not a failure. No new seed block; held-out seeds are not used.

**Result** (verified: `rll.latency_scores` once per policy, exit 0 each, null checks pass, 0 ms row equal to the plain policy
in every folder; lifts of 100 per delay, 0 / 50 / 100 / 150 / 200 / 250 / 300 ms; the exact command is in each `result.json`):

| policy | 0 | 50 | 100 | 150 | 200 | 250 | 300 | folder |
|---|---|---|---|---|---|---|---|---|
| B2 robust MLP seed 0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | `20261117T181345Z-latency-scores` |
| B2 robust MLP seed 1 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | `20261117T181438Z-latency-scores` |
| B2 robust MLP seed 2 | 100 | 100 | 100 | 100 | 99 | 98 | 98 | `20261117T181426Z-latency-scores` |
| MLP (C1 control) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | `20261117T181717Z-latency-scores` |
| ACT seed 0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | `20261117T182154Z-latency-scores` |
| ACT seed 1 | 100 | 100 | 99 | 100 | 100 | 100 | 100 | `20261117T182231Z-latency-scores` |
| ACT seed 2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | `20261117T182150Z-latency-scores` |

**What this says.** Up to 300 ms of pipelined latency costs these policies at most 2 lifts of 100 (B2 seed 2 from 200 ms),
and the ACT seed 1 miss at 100 ms (99) sits between two 100s, so it reads as noise rather than a delay effect (claim: a
reading of the table, not a test). The task is easy to delay: the cube is at rest, and chunks are 20 steps (1 s) long, so a
6-step-old chunk still points at the right place. This does not show that latency is harmless: the model is pipelined (a new
request every step, each arriving late), the standard task has no push or noise, and real asynchronous execution, where one
inference runs at a time, is D3. A harder test of latency, where it costs something, needs a moving cube or a shorter chunk.

### Why these choices
- **Latency in the policy wrapper, not the environment.** The harness policy sees an observation and returns a command, so
  a subclass of `PolicyV2` (no edit to the vendored foundation) can hold requests in flight; the environment stays frozen.
  The cost is that the blend and hysteresis lines are a copy of `PolicyV2.__call__`; the test that the commands at delay 0
  equal `PolicyV2`'s exactly, and the scorer's seed-for-seed check, are what keep the copy honest.
- **Delay 0 must equal the plain policy.** The scorer fails if it does not, so a wrapper that changed behaviour at no delay
  cannot produce a table.
- **Settings the plain policy cannot play are refused.** A re-plan interval above the 20-step chunk crashes `PolicyV2`
  (found in review: an extra trigger of mine hid that), and a delay of a whole chunk or more would hold the arm forever.
- **Not done:** asynchronous execution (D3), real-time chunking (D4), latency combined with stress conditions, held-out
  scoring. The review's lower findings were left: the policy loader and table code repeat their sibling `policy_scores`,
  and the 0 ms check compares outcomes, not commands (commands are compared in the unit test).
- **Review note.** The scoring ran on the first commits; review afterwards only added validation for settings outside the
  scored range (ensemble, 0 to 6 steps), so no scored path changed.

## Cube position from the camera (E1)

Until now every policy read the cube pose straight from the simulator. `rll.cube_estimator.CubeEstimator` reads it from the
policy camera instead (96x128, the vendored `Env.render`): the cube is the only pure-green object, so its pixels give a ray
from the camera, which meets the table plane at the cube's height. The camera's pose is taken as known (a calibration; a
wrong one is the camera-shift condition, E3). `rll.estimated_env.EstimatedEnv` feeds that estimate to a policy in place of
`cube_pose` (orientation: identity; success still read from MuJoCo state). The estimator also gets the arm's own state, the
gripper position and whether the jaws are closed, to tell a cube that is held and rising from one that is only hidden by the
gripper, and one that slid along the table. Details and the reasons are in the module docstring. No training: the estimator
is geometry.

```
env -u PYTHONPATH uv run python -m rll.estimator_scores --policy <policy folder> [--policy ...]    # about 55 min for 7 policies
```

It scores on development v2 seeds 40000-40099, runs the null checks on the camera env, writes a new folder under `runs/`
and exits 0 only if (1) the first-picture rms error in x and y is at most 2 mm (the A1 camera accuracy budget), (2) the null
checks pass (do-nothing 0/100, random at most 2/100), and (3) the scripted expert and every policy lift at least 95 of 100
through the camera. Settings were chosen on tuning seeds 4000-4099 (new block, training range, a test says it shares nothing
with the others); held-out seeds are not used.

**Result** (verified: `rll.estimator_scores` with the seven policies of D2, exit 1 (exit 1 is the result: the gate failed on two ACT seeds, as the table shows), `runs/20261118T033245Z-estimator-scores`;
the exact command is in its `result.json`; 100 development v2 seeds; null checks pass):

| | lifts of 100 through the camera (95% CI) | same policy on true state |
|---|---|---|
| scripted expert | 100 (0.96-1.00) | 100 |
| B2 robust MLP seed 0 / 1 / 2 | 100 / 100 / 96 | 100 / 100 / 100 |
| MLP (C1 control) | 99 | 100 |
| ACT seed 0 / 1 / 2 | 96 / **85** / **94** | 100 / 100 / 100 |

- **The estimate is accurate where nothing is in the way:** from the first picture (cube at rest, 100 seeds) the rms error is
  0.70 mm in x and 0.53 mm in y (largest single error 1.98 and 1.31 mm); the height is the table height by construction, so
  it is not a measurement. That passes the 2 mm budget.
- **The command exits 1 because two ACT policies fall under 95:** ACT seed 1 lifts 85 and ACT seed 2 lifts 94 of 100 through
  the camera, against 100 and 100 on true state. The gate was not loosened. The other six rows pass.
- **Error during the episode is larger than at the first picture** (`episode_error` in `result.json`: rms 1.4-2.3 mm in x,
  1.6-3.2 mm in y, 1.9-7.3 mm in height), because the gripper hides part of the cube while it descends and closes, and the
  jaw slides the cube a few millimetres. Why the policies on true state recover and these do not was not isolated.

**How it got here** (verified: each folder below is a full scoring of the seven policies by `rll.estimator_scores`, exit 1;
only the last is the final code). A first estimator that kept the first-picture position for the whole episode lifted B2
seed 2 82 of 100 (`runs/20261118T014058Z-estimator-scores`): that policy knocks the cube along the table and a kept
position cannot follow. Telling slides from lifts with the gripper's own state fixed that (97) and moved the ACT seeds to
86 and 93 with a jaw threshold of 0.5 (`runs/20261118T023500Z-estimator-scores`); the threshold was too tight for a cube held
turned (readings up to 0.52) and was moved to 0.65, which gave the table above.

### Why these choices
- **Geometry, not a network.** On 100 resting cubes the plain centroid-and-plane estimate already had sub-millimetre rms
  error (the kept test and the first-picture row above measure the same thing), so training one would have added nothing at the budget. A learned estimator is the comparison in E6.
- **The gate is on the first picture, not on every step,** because during a grasp the gripper hides the cube and no single
  camera can promise 2 mm there; the lift rate through the camera is the check on that.
- **The camera sees the cube, the policy sees only the estimate.** A test checks that success comes from simulator state even
  when the estimate says otherwise, and that the observed orientation is the identity.
- **Not done:** noise-aware training (the open question from B2: the estimator's real error is now measured, about 1-3 mm in
  the episode, but a trained-in tolerance was not tried), a tracker that follows the cube through occlusion (E5), a turned or
  resized cube, a pushed cube under the stress suite, camera shift, held-out scoring.
- **Review notes.** Two fresh reviewers (Standards, Spec) found that the height axis of the gate was trivially zero (now
  reported, not gated), a test that could not fail (`success` read from the estimate; now discriminating) and untested
  grasp-phase occlusion (now tested). After these fixes the scorer stayed unchanged; the estimator changed three times, each time with
  a new full scoring.

## Teleop quality numbers (F1)

How well does the webcam teleop track a hand, measured against the simulator instead of by eye? `rll.teleop_quality` scores
a session log (the `--log` of the live demo, `.npz`) with four numbers and a replay check:

```
env -u PYTHONPATH uv run python -m rll.teleop_quality runs/f1-session/ruler-3.npz
```

It writes a new folder under `runs/` (`result.json`, `table.txt`) and exits 0 only if every gate below holds and no marker
problem is found. The gates were written down before any real number was seen and were not changed afterwards.

**Taking a session** (about 5 minutes, needs a webcam and a person; the log is written only when you quit with `q`):

```
env -u PYTHONPATH uv run python -m teleop_il.live --no-assist --attempt-secs 1800 --secs 1800 --log runs/f1-session/<name>.npz
```

The two long timeouts matter: without them the demo ends an attempt after 30 s and resets the arm. Fix two marks exactly
10 cm apart on the desk for each axis (a ruler held in the hand drifts), keep the wrist inside the picture, and press
SPACE once. Then press `1` with the hand held still at the start mark, move 10 cm, hold still and press `2`; repeat at least
7 times (a repeat that reaches the workspace limit is not counted, 5 usable ones are needed). The same with `3` and `4`
for up-down, starting low in the picture so the arm has room to rise. Last, hold the hand completely still, press `5`, wait
20 s, press `6`, and press `q`. Do not press `n`, `w`, `s`, `g` or `r`. Rehearse for a minute and score that log first:
the scorer's marker errors show a wrong key order at once.

| Number | Gate | What is compared |
|---|---|---|
| Controller error | median <= 3 mm (p95 reported) | commanded gripper target against `ee`, MuJoCo's own gripper position read live |
| Ruler scale | 0.7-1.4 arm cm per hand cm, per axis; 5 usable repeats; repeats within 30% of their mean | a hand move of exactly 10 cm (marked with keys 1/2 left-right, 3/4 up-down) against the arm's move |
| Lag | <= 100 ms | `teleop_il.diagnose.estimate_lag_s`, hand against gripper |
| Standing jitter | <= 1 mm rms | the gripper while the hand is held still (keys 5/6) |
| Replay | the targets must reproduce exactly | landmarks fed through `Teleop` again |

**Result** (verified: `env -u PYTHONPATH uv run python -m rll.teleop_quality runs/f1-session/ruler-3.npz`, exit 1,
`runs/20261118T142840Z-teleop-quality`; log of 2536 frames, 164.6 s, 15.4 FPS; its SHA-256 is in `result.json`; `runs/` is not
in the repository, so the log is not either):

| | gate | measured | |
|---|---|---|---|
| Controller error, median (p95) | <= 3 mm | 1.50 mm (11.70 mm), 2323 frames | pass |
| Lag | <= 100 ms | 10 ms left-right, 0 ms up-down | pass |
| Replay targets against the log | exact | 0.000000 mm | pass |
| Standing jitter | <= 1 mm | **1.62 mm** rms over 375 frames | **fail** |
| Ruler scale | 0.7-1.4 | **not measured** | the scorer refuses, see below |

- **The command exits 1 and F1 is a partial result.** Jitter is above its gate, and the ruler scale was not measured.
  Neither gate was loosened and the still stretch was not recorded again to look for a pass. Why the jitter is 1.62 mm
  (landmark noise that the One-Euro filter passes, the way the hand was held, or the low frame rate are all untested
  candidates) was not isolated.
- **The ruler scale is unmeasured because the scorer refused to print one.** The scorer needs the markers to read
  1, 2, 1, 2 ... once per repeat; the third session logged `2121212121212121212121` (a press at both ends of every stroke,
  and no `1` before the first `2`), and the scorer printed that instead of a scale. Separately, Khoi could not keep the
  ruler in place for the whole session, so the hand moves were not held to 10 cm (claim: Khoi, after the session; the
  scorer cannot check a distance, it relies on the person). A scale from that log would not have been a measurement. The
  ruler check of ticket 05 therefore stays open.
- **What the strokes looked like** (verified: `env -u PYTHONPATH uv run python scripts/ruler_strokes.py runs/f1-session/ruler-3.npz`,
  exit 0): the 21 left-right strokes moved the hand 0.13 to 0.45 of the image width and the arm 7.8 to 24.5 cm, and the
  arm's target sat on a workspace limit in 9 of them; the 17 up-down strokes moved the hand 0.46 to 0.62 of the image height
  and the arm 6.3 to 23.3 cm, with 11 clipped. One distance cannot give a threefold spread, which agrees with the ruler not
  being held in place.
- **The simulator side is exact, the replayed gripper is not.** Replaying the landmarks reproduces every commanded target
  (0 mm). The replayed gripper differs from the logged one (median 0.20 mm, p95 14.46 mm, max 46.74 mm on this log) because
  the time the live loop gave the physics is not in the log; that is why controller error reads the logged `ee` and the
  replayed gripper is only a timing cross-check, not gated.
- **Frame rate.** This session ran at 15.4 FPS and the demo's own recording-mode check (>= 25 FPS) printed FAIL; the
  earlier sessions ran at 15.7 and 21.6 FPS (claim: the demo's summary line in the terminal, not in `result.json`). The
  lag and error numbers are for that frame rate.

**How it got here** (verified: each folder is one run of the command above on the named log, exit 1).
`ruler-1` (`runs/20261118T104505Z-teleop-quality`) gave one usable left-right repeat and no usable up-down repeat (one was
clipped), had no jitter marker, and had an `n` press that reset the arm (its `table.txt` prints the repeats and the missing
marker). Scoring it showed that a repeat which reached a workspace limit mid-move was counted, because only the frame
of the second press was checked; that was fixed (its own commit, with the test written first) and the whole move is now
checked. `ruler-2` (`runs/20261118T112627Z-teleop-quality`) mixed left-right and up-down repeats under one key pair
(`121212122121`), so the scorer was changed to one key pair per block (1/2, 3/4, 5/6) and to refuse a pair whose arm moved
more along the other axis. Re-scoring `ruler-2` with that mapping fails loudly (`runs/20261118T114822Z-teleop-quality`).
The third session is the table above.

### Why these choices
- **The simulator is the ground truth.** `ee` is read from MuJoCo during the session, not recomputed, so controller error does
  not depend on the replay's timing.
- **Every number has a gate before it has a value,** and a marker problem makes the command fail instead of printing a scale.
- **Null checks.** In the tests: a still hand with the markers pressed fails the scale gate and shows jitter under 0.1 mm;
  shuffled markers fail the scale gate; a log without markers still reports its controller error but fails; tampered targets
  fail the replay (24 tests, `tests/test_teleop_quality.py`). On the real sessions the shuffled-markers null check could not
  run on `ruler-3`, because no valid marker order was found.
- **Not done:** the ruler scale (needs the ruler fixed to the desk and one press per end), a repeat of the jitter stretch,
  any change to the teleop code (`vendor/teleop-il` is frozen), lift runs, held-out seeds.

## Place at a marked target (G1)

The first step up the task ladder: instead of lifting the cube, put it on a marked spot. `rll.place.PlaceEnv` is the frozen
simulator plus a flat blue disc on the table that collides with nothing (the cube stays the only green object). The target
is drawn from the seed, inside the spawn rectangle and at least 8 cm from the cube, and is in the observation as `target_xy`.
**Placed** means, for one second in a row and read from MuJoCo state: the cube's centre is within 2 cm of the target centre
in x and y; the cube rests on the table (bottom under 5 mm, speed under 1 cm/s, spin under 0.1 rad/s); and nothing but the
floor touches it, so a cube still held in the jaws does not count.

The roadmap check for this level is: scripted expert at least 90 of 100, learned policy at least 50 of 100 held-out.

```
env -u PYTHONPATH uv run python -m rll.place_scores                          # expert gate and null checks on development v2 (365 s)
env -u PYTHONPATH uv run python -m rll.place_demos                           # 100 expert demos, seeds 5000-5099 (125 s)
env -u PYTHONPATH uv run python -m rll.train_place --data <demos>/dataset --seed N        # N = 0, 1, 2 (about 600 s each, three in parallel)
env -u PYTHONPATH uv run python -m rll.place_scores --policy <folder> [--policy ...]      # the same, plus each policy
env -u PYTHONPATH uv run python -m rll.place_checkpoint --dev-result <place_scores result.json> --policy <folder> ...   # held-out v2, once
```

Each command writes a new folder under `runs/`. `place_scores`, `place_demos` and `place_checkpoint` exit 0 only if their gates
hold; `train_place` exits 0 when it has trained (a policy is judged by the scoring commands). Timings are the `seconds` field
of each `result.json` or `run.json`. Policies are the foundation's MLP (88,912 parameters, verified: `parameters` in `run.json`) reading 9 values: its 6 cube-relative ones plus the gripper minus the place point. They run with PyTorch weights;
ONNX is not part of this level.

**Result** (verified: the commands above, exit 0 each, 100 development v2 seeds 40000-40099, null checks pass):

| | places of 100 (95% CI) | folder |
|---|---|---|
| scripted place expert | 100 (0.96-1.00) | `runs/20261118T175141Z-place-scores` (exit 0) |
| foundation lift expert, unmodified | 0 (0.00-0.04) | same folder: lifting alone is never placing |
| MLP, training seed 0 (`runs/20261118T180913Z-place-policy`) | 96 (0.90-0.98) | `runs/20261118T182201Z-place-scores` (exit 0) |
| MLP, training seed 1 (`runs/20261118T180912Z-place-policy`) | 96 (0.90-0.98) | same |
| MLP, training seed 2 (`runs/20261118T180913Z-2-place-policy`) | 96 (0.90-0.98) | same |

The expert finishes in 206 to 221 of the 300 control steps (verified: `env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/place_expert_steps.py`, 100 of 100 placed on the tuning seeds 5000-5099, exit 0). Demos:
`runs/20261118T175645Z-place-demos` (100 of 100 placed, exit 0). Policies: seed 0 `runs/20261118T180913Z-place-policy`, seed 1
`runs/20261118T180912Z-place-policy`, seed 2 `runs/20261118T180913Z-2-place-policy` (80 training demos, 200 epochs, chunk 20,
about 600 s each on the local CPU; the exact command is in each `run.json`). The development budget was 3 cycles; cycle 1
already cleared the bar, so nothing was changed and cycles 2 and 3 were not used.

**Where the policies fail** (verified: `env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/place_failures.py runs/20261118T184121Z-place-scores/result.json`,
exit 0; the same scoring repeated after the review fixes, same 96 / 96 / 96, which lists each policy's failed seeds). The
three scores are not the same four seeds: 40022 and 40095 fail for all three, 40001 and 40010 for two, 40067 and 40077 for one.
Four of those six seeds have the cube and target 8.2 to 8.9 cm apart, near the 8 cm minimum, while only 22 of the 100 seeds are
under 10 cm apart (median 12.8 cm). So the policies fail most where the target is closest to the cube. The scripted expert
places all of them. Why was not isolated (claim: a reading of six seeds, not a test).

**G1 checkpoint: held-out v2 (30000-30099), scored once** (verified: `env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.place_checkpoint
--dev-result runs/20261118T184121Z-place-scores/result.json --policy runs/20261118T180913Z-place-policy --policy
runs/20261118T180912Z-place-policy --policy runs/20261118T180913Z-2-place-policy`, exit 0, `runs/20261118T184908Z-place-checkpoint`;
null checks pass). The configuration was chosen on development v2 in cycle 1 and nothing was changed afterwards; the review
fixes that came before were to the checkpoint's own guard and to the result files, not to the environment, expert or policies.

| | places of 100 (95% CI) | bar of 50 |
|---|---|---|
| MLP, training seed 0 | 94 (0.88-0.97) | met |
| MLP, training seed 1 | 98 (0.93-0.99) | met |
| MLP, training seed 2 | 99 (0.95-1.00) | met |

Held-out v2 had never been scored before this run. The roadmap check for G1 holds: expert 100 of 100 (at least 90) and every
policy at least 50 of 100 held-out. Both held-out and development scores are of the same three trained policies, so they are
not independent confirmations of one another: held-out is the one that was kept unseen while the choice was made.

### Why these choices
- **Success needs the cube free of the arm.** A first test of "cube held on the target" passed for the wrong reason: the cube
  sat on the target while the arm was still approaching, so success had already latched. The contact rule is therefore
  tested on the instantaneous rule (`is_placed`), and the latch is tested separately.
- **The target is at least 8 cm from the cube,** so doing nothing, and lifting without putting down, can never succeed by
  accident (do-nothing 0 of 100, random at most 2 of 100, foundation lift expert 0 of 100: the gate command checks all three).
- **The grasp offset is evaluated at the target.** The jaw offset turns with the pan joint, so the gripper point that puts a
  held cube's centre on the target is the grasp point of the target, not of the cube.
- **Same policy design as C1's cheaper one.** C1 showed the transformer gives nothing on a state observation (verified: the C1 table above, `rll.design_gate`
  exit 0: ACT 97-100 of 100 against 100 for the MLP, at 20 times the time per call), so only the MLP was trained. The place features change only the observation width; `rll.designs` still uses the foundation's own class at 6.
- **Held-out is guarded by the command.** `place_checkpoint` refuses seeds outside the block, a development result that did
  not pass, and a policy folder an earlier checkpoint already scored.
- **Not done:** stress conditions on place, reading the target from the camera, ACT or ONNX or C++ for place, human demos,
  and the next levels (stack, insertion).

## Reinforcement learning: reach a point (H1)

The first reinforcement-learning level: a PPO written in plain torch learns, on the CPU, to move the gripper to a point in
space. `rll.reach.ReachEnv` is the frozen simulator plus a red sphere that collides with nothing, with the cube parked out of
the arm's reach. The target is drawn from the seed, inside the spawn rectangle (x 0.17-0.30 m, y +-0.15 m) at 5 to 15 cm height
and at least 8 cm from the home gripper position, so doing nothing cannot succeed. **Reached** means, read from MuJoCo state:
the gripper frame stays within 2 cm of the target for 10 control steps in a row (0.5 s), and that hold is complete inside the
first 100 control steps (5 s). The horizon is part of the rule, so the foundation's scorer, which runs 300 steps, cannot be
flattered by a longer episode.

The roadmap check for this level is: success at least 90 of 100.

```
env -u PYTHONPATH uv run python -m rll.reach_scores                       # IK expert gate and null checks on development v2 (40 to 43 s)
env -u PYTHONPATH uv run python -m rll.train_reach --seed N               # N = 0, 1, 2; 1,000,000 steps, 1,281 to 1,291 s each, three in parallel
env -u PYTHONPATH uv run python -m rll.reach_scores --policy <folder> [--policy ...]       # the same, plus each policy
env -u PYTHONPATH uv run python -m rll.reach_checkpoint --dev-result <reach_scores result.json> --policy <folder> ...   # held-out v2, once
env -u PYTHONPATH uv run python scripts/reach_steps.py <folder> ...       # how fast, and how close at the moment of success
```

Each command writes a new folder under `runs/`. `reach_scores` and `reach_checkpoint` exit 0 only if their gates hold;
`train_reach` exits 0 when it has trained (a policy is judged by the scoring commands). The network is an actor and a critic of
two 64-unit tanh layers (10,379 parameters); the policy reads 12 values (6 joint
positions, the gripper position times 5, the vector from gripper to target times 10) and outputs 5 changes of at most 0.1 rad
per control step for the arm joints, clipped to the joint limits; the gripper stays at its home value. The reward is minus 10
times the distance in metres, minus 0.01 times the mean squared action, plus 1 on the success step. It trains the policy and
nothing else: success and termination come from the environment's state, and tests show that extreme reward weights (a bonus
of 1000, weights of 10^9, weights of minus 10^9) neither end an episode nor make one succeed, and change the step an episode ends at by nothing.

**Result** (verified: the commands above, exit 0 each, 100 development v2 seeds 40000-40099, null checks pass):

| | reaches of 100 (95% CI) | folder |
|---|---|---|
| IK expert | 100 (0.96-1.00) | `runs/20261119T101125Z-reach-scores` (exit 0) |
| PPO, training seed 0 (`runs/20261119T102007Z-reach-policy`) | 100 (0.96-1.00) | `runs/20261119T104248Z-reach-scores` (exit 0) |
| PPO, training seed 1 (`runs/20261119T102009Z-reach-policy`) | 100 (0.96-1.00) | same |
| PPO, training seed 2 (`runs/20261119T102012Z-reach-policy`) | 100 (0.96-1.00) | same |

The development budget was 3 cycles; cycle 1, with the default settings (learning rate 3e-4, 1,000,000 steps, 8 environments,
episode seeds 6000-6999), already cleared the bar, so nothing was changed and cycles 2 and 3 were not used (verified: `ls -d
runs/*-reach-policy` lists exactly these three folders, and `python3 -c "import json; r=json.load(open('<folder>/run.json'));
print(r['parameters'], round(r['seconds']), r['steps'], r['config']['lr'])"` prints `10379`, a time of 1,281 to 1,291 s, `1000000`
and `0.0003` for each, exit 0).

**How fast** (verified: `env -u PYTHONPATH uv run python scripts/reach_steps.py runs/20261119T102007Z-reach-policy
runs/20261119T102009Z-reach-policy runs/20261119T102012Z-reach-policy`, exit 0): the policies complete the hold at control step
11 to 17 (median 13) of the 100, and the gripper is at most 2.0 mm from the target at that moment; the IK expert needs 12 to 16.
The task is therefore easy: the horizon is about six times what it needs. This level shows that the PPO, the wrapper and the
scoring work end to end; it says nothing yet about whether RL can beat imitation on a hard task (that is H2 and later).

**H1 checkpoint: held-out v2 (30000-30099), scored once** (verified: `env -u PYTHONPATH uv run python -m rll.reach_checkpoint
--dev-result runs/20261119T104248Z-reach-scores/result.json --policy runs/20261119T102007Z-reach-policy --policy
runs/20261119T102009Z-reach-policy --policy runs/20261119T102012Z-reach-policy`, exit 0, `runs/20261119T120125Z-reach-checkpoint`;
null checks pass). The configuration was chosen on development v2 in cycle 1 and nothing was changed afterwards.

| | reaches of 100 (95% CI) | bar of 90 |
|---|---|---|
| PPO, training seed 0 | 100 (0.96-1.00) | met |
| PPO, training seed 1 | 100 (0.96-1.00) | met |
| PPO, training seed 2 | 100 (0.96-1.00) | met |

Held-out v2 had never been scored for this task before this run (verified: `ls -d runs/*-reach-checkpoint` lists only the folder
cited above). Development and held-out are the same three trained
policies, so they are not independent confirmations of one another: held-out is the one that was kept unseen while the
choice was made.

### Why these choices
- **PPO written here, not a library.** No RL package is installed and none was added. The pieces that are easy to get wrong
  are checked on their own: advantage estimation against worked numbers (a truncated episode is bootstrapped, a terminated one
  is not, nothing carries across an episode boundary), the clipped loss, and a one-step toy problem that the trainer learns
  and that fails when the learning rate is set to 0, so the test can fail.
- **Delta actions.** The foundation takes absolute joint targets, which are awkward to explore with noise; the wrapper turns
  small changes into targets and leaves the foundation untouched. A delta-action IK expert reaches inside the horizon in a
  test, so 0.1 rad per step is fast enough.
- **The observed gripper position is the current one.** After a physics step the foundation's site positions lag the joints by
  one 5 ms substep; the observation recomputes them first, and a test compares it with a fresh forward pass.
- **The horizon is part of the success rule,** so the 300-step foundation scorer and the 100-step training episodes agree.
- **Held-out is guarded by the command.** `reach_checkpoint` refuses seeds outside the block, a development result that did
  not pass, a policy folder an earlier checkpoint already scored, and fewer than the three training seeds. The last guard was
  added in the review after the checkpoint above had run (with exactly three policies), so it did not change that run.
- **Not done:** the gripper, the cube, cameras, residual RL on the cloned policy (H2), GPU-parallel simulation (H3), a
  teacher-student pair (H4), and the stress conditions.

## ROS 2 policy node and simulator bridge (I1)

The first deployment level: the trained state policy runs as a ROS 2 node, and the simulator runs as a second node that plays
the hardware. Each control step the bridge publishes the arm's six joint positions and the cube pose (`rll_interfaces/SimState`),
waits for the joint command with the same episode and step number (`JointCommand`), applies it and steps the physics exactly
as the foundation's C++ rollout does. Reliable, keep-all messages; a command that is late (default 10 s), carries other
numbers or arrives twice stops the run with an error, and so does a policy node that never appears on the graph. Nothing is
retried or skipped. `ros2 launch` itself exits 0 even when the bridge dies (measured: bridge exit 1, launch exit 0), so the bridge
writes `<results>.status` (`ok` or `error: <reason>`) and the check requires `ok`. The workspace is `ros2/` (packages `rll_interfaces` and `rll_ros2`, ROS 2 Jazzy, both nodes in C++), and
one launch file starts the graph.

The roadmap check for this level is: 100 of 100 outcomes equal to the plain C++ rollout.

```
env -u PYTHONPATH uv run python -m rll.ros2_parity [--n 100] [--policy DIR]      # builds ros2/ with colcon (every run, incremental), then the check
env -u PYTHONPATH uv run python -m rll.ros2_parity --fault stale-command         # on purpose wrong: must exit 1
source /opt/ros/jazzy/setup.bash && source ros2/install/setup.bash               # the graph by itself, with files a check run left:
R=runs/<stamp>-ros2-parity/policy/vendor
ros2 launch rll_ros2 lockstep.launch.py scene:=$R/scene.mjb episodes:=$R/episodes.txt results:=<new file> \
  controller_model:=$R/controller.mjb params:=$R/params.txt policy:=vendor/teleop-il/models/state_policy_v2/copies_seed0/policy.onnx
env -u PYTHONPATH uv run pytest tests/test_ros2_core.py tests/test_ros2_parity.py       # 23 tests, 16 fast and 7 slow
```

`rll.ros2_parity` runs the foundation's `policy_v2_rollout` and the ROS graph on the same scene, episodes, controller model and
parameter files, for the trained policy and for the two null policies (do-nothing, random), and compares seed by seed: the
success flag identical, the final cube height within 1e-6 m, the same number of steps. Success is the simulator's own state, as
everywhere in this repo. It exits 0 only if every seed is equal for all three policies, the ROS do-nothing policy lifts 0 and the
ROS random policy at most 2 (the frozen limits), at the default `--n 100`; with a smaller `--n` the same rules hold for that many
seeds (the output prints the count). A missing, extra or duplicated seed, a results file that is not exactly the requested seeds in order,
a truncated results file, a bridge status other than `ok` or a timeout fails it. It
writes a new folder under `runs/` (inputs, both results files, launch logs, `result.json`).

**Result** (verified: `env -u PYTHONPATH uv run python -m rll.ros2_parity`, exit 0, `runs/20261119T181249Z-ros2-parity`, 91 s;
policy `models/state_policy_v2/copies_seed0`; development seeds 20000-20099):

| policy | vendor C++ lifts | ROS lifts | seeds equal | largest cube height gap |
|---|---|---|---|---|
| state policy, copies, seed 0 | 100 of 100 | 100 of 100 | 100 of 100 | 0 m |
| do-nothing | 0 of 100 | 0 of 100 | 100 of 100 | 0 m |
| random (seed 0) | 0 of 100 | 0 of 100 | 100 of 100 | 0 m |

The gap is exactly 0, not just under the tolerance: the controller and policy code is the foundation's, copied unchanged, and
both programs use the same MuJoCo and ONNX Runtime builds, so the ROS messages carry the numbers through without loss. The
held-out seeds were not used (this is a parity check, not a score), and no real-time or latency claim is made.

**The check can fail** (verified: `env -u PYTHONPATH uv run python -m rll.ros2_parity --fault stale-command`, exit 1,
`runs/20261119T181420Z-ros2-parity`): with the policy node answering each step with the previous step's command, all 100 episodes
still end in a lift (100 of 100 in both programs), yet 0 of 100 seeds are equal: cube heights differ by up to 5.0 cm and the
step counts differ on every seed, by -18 to +19 control steps. A comparison of success flags alone would have passed; the height and step comparison is
what makes it a check. A dropped command (the tests, `--fault drop-command`) fails by the bridge's timeout, not by hanging, and the failure names the
reason (`no command for episode 0 step 5 within 2 s`).
The graph also runs without the check's driver (verified: the `ros2 launch` command above on the files of
`runs/20261119T181249Z-ros2-parity`, exit 0; its results file is identical to the one the check read, `cmp` exit 0).

Tests (verified: `env -u PYTHONPATH uv run pytest tests/test_ros2_core.py tests/test_ros2_parity.py`, exit 0, 23 passed in 74 s): the
comparison rejects a flipped success, a height gap of 2e-6 m (5e-7 m passes), a different step count, and a missing, extra,
duplicate, empty or NaN result; the seed block is the foundation's development block and overlaps no held-out or training
block; the ROS policy core contains the foundation's code byte for byte and, built here, matches the foundation's executable (ONNX
within 1e-6, controller within 1e-9); the random policy's actuator ranges are the same in the scene and in the controller model; a
truncated results file and a seed set that is not the requested one are reported, not crashed on; the 10-seed run passes; and five
faults fail the check: a stale command (caught only by height and step counts), a dropped command (timeout), a command for the
wrong step, a second answer to one state, and a policy node that never appears (the bridge alone gives up after its discovery timeout).

### Why these choices
- **Two nodes, one step at a time.** The split (simulator as hardware, policy as controller) is the shape the next levels need:
  I2 replaces the bridge with a `ros2_control` hardware interface and the policy node becomes its controller.
- **The foundation's code is copied, not rewritten.** Its controller and network sit in an anonymous namespace of a program
  that cannot be linked, and the submodule is never edited. `ros2/tools/make_policy_core.sh` regenerates the header from the
  pinned commit, and a test fails if the header and the foundation's file drift apart. The consequence: this level tests the
  transport and the lock step, not an independent reimplementation of the policy.
- **Strict equality.** A tolerance of 1e-6 m on cube height and equal step counts, because lock step with lossless messages should be
  exact, and the stale-command run shows what a looser check would miss.
- **ROS runs on the system Python.** The Python driver calls every ROS command through a bash that sources Jazzy itself and does
  not see the uv environment, so `env -u PYTHONPATH` stays true for our own commands.
- **Not done:** `ros2_control` and MoveIt (I2, I3), rosbag2 recording (I4), a container and CI (I5), latency and quantisation (I6),
  the camera policy, any real-time rate.

## Safety filter (J1)

A filter wraps any harness policy (observation in, six joint targets out) and enforces three limits: every joint stays inside its
range, the five arm joints do not move faster than 3.5 rad/s, and the gripper frame stays inside a box over the table. Each run
counts, per episode, the steps on which each limit changed the command. A separate monitor, which shares nothing with the filter
but the numbers, reads the simulator's state after every control step (joint positions, the real gripper-frame position, the
real joint speed) and counts the steps on which a limit was broken; the joint ranges come from the model's own joint ranges.
Code: `src/rll/limits.py`, `safety_filter.py`, `limit_monitor.py`, `command_faults.py`, `safety_scores.py`.

```
env -u PYTHONPATH uv run python -m rll.safety_scores --conditions-from runs/20261116T162305Z-stress-scores/result.json --policy <folder> [--policy ...]
env -u PYTHONPATH uv run python scripts/safety_lost_seeds.py --result runs/<stamp>-safety-scores --stress-result runs/20261116T162305Z-stress-scores/result.json
env -u PYTHONPATH uv run python -m rll.safety_scores ... --trial 10     # first 10 seeds, to try margins; marked a trial, always exits 1
env -u PYTHONPATH uv run python scripts/check_readme_runs.py             # every runs/ folder the README cites exists (local only); below the label-check marker every "verified" names its exit status
```

The first scores each policy on the eight stress conditions at their final ranges and on three faults added to the standard task,
once as it is and once behind the filter, on development v2 seeds 40000-40099. The faults act on the policy's command before the
filter: Gaussian noise of 0.05 rad on all six targets (`noise`), three consecutive random targets in the joint range from a drawn step
(`spike`), and the arm's error from the measured joints multiplied by 4 (`gain`). It also runs the do-nothing and random policies
through the filter on every stress condition. It exits 0 only if (1) the filtered runs break no limit, (2) the null checks pass
(do-nothing 0 of 100, random at most 2), (3) no filtered score is below its unfiltered one, and (4) every limit was broken somewhere
by the unfiltered run, so none is untested. The second command replays the seeds a policy lost behind the filter.

**Result** (verified: `env -u PYTHONPATH uv run python -m rll.safety_scores --conditions-from runs/20261116T162305Z-stress-scores/result.json
--policy runs/20261116T182532Z-b2-policy` (B2 seed 0), exit 1, `runs/20261120T010142Z-safety-scores`; the same with `--policy
runs/20261117T133138Z-design-gate/20261117T141256Z-act-policy` (ACT seed 0), exit 1, `runs/20261120T011439Z-safety-scores`; 100 seeds
per row; each folder's `table.txt` prints the lifts and the limit-break counts below, and `scripts/safety_lost_seeds.py --result <folder>
--stress-result runs/20261116T162305Z-stress-scores/result.json`, exit 0 for both, prints the lost and gained seeds and the worst
state excess per row). Checks (1), (2) and (4) pass for both policies; check (3) fails for both.

| row | B2 lifts plain, filtered | ACT lifts plain, filtered |
|---|---|---|
| standard | 100, 100 | 100, 99 |
| turned | 100, 100 | 99, 98 |
| size | 100, 100 | 100, 99 |
| heavy_slippery | 100, 100 | 100, 100 |
| start_pose | 100, 100 | 100, 98 |
| push | 100, 99 | 99, 96 |
| noise | 87, 86 | 0, 0 |
| delay | 100, 100 | 100, 96 |
| fault noise | 2, 2 | 0, 0 |
| fault spike | 99, 97 | 91, 89 |
| fault gain | 0, 9 | 0, 0 |

Limit breaks in the state, counted in control steps of the 100 seeds of a row (joint, speed, workspace; the worst case over all
rows is in the `worst` fields of `result.json`):
- **Filtered: 0, 0, 0 on every row, both policies.** The largest state excess past a joint range with the filter on was 0.0194 rad
  (gain fault), under the 0.02 rad allowed, and the largest joint speed 3.06 rad/s, under 3.5.
- **Unfiltered**, the stress conditions: B2 passes a joint range by more than the allowed 0.02 rad on 8 steps of `start_pose` (peak
  0.027 rad) and nowhere else; ACT does so on 3 steps of `push`. B2 breaks the speed limit once (`push`, 3.90 rad/s);
  ACT breaks it on 101 to 107 steps per row, about one per episode (peak 4.76 rad/s, on `start_pose`, verified (`jq -c '.policies[0].rows[] | [.name, .unfiltered.worst.speed]' runs/20261120T011439Z-safety-scores/result.json`, exit 0); the cause is not examined). Neither breaks
  the workspace box.
- **Unfiltered**, the faults: speed breaks 40 to 2064 steps and workspace breaks 6 to 4824 steps per fault and policy (up to 0.24 m
  outside the box, 9.2 rad/s), so each limit is exercised.

**What fails, and why (check 3).** Over the eight stress rows B2 loses 3 lifts the filter changed from yes to no and gains 1, which
is not distinguishable from noise. ACT loses 12 and gains 0 (`scripts/safety_lost_seeds.py` on
`runs/20261120T011439Z-safety-scores` replays all 12; the split below is claim (a reading of the printed gripper and cube positions of that scoring)): in eight of them the cube was knocked to the edge of the
region the filter allows (x 0.32, |y| 0.18, or beyond it) and the gripper frame stops there, which is the filter doing what it
is for; in four the gripper hovers above or half-lifts the cube with the joint margin clipping on about 290 of 300 steps, so
the margin on `wrist_flex` still costs reach at the far lateral positions.

### Why these choices
- **The monitor reads state, not commands.** A first filter that only clipped commands left the state past the limits (a stand-in policy that
  slammed the arm between random targets broke the speed and workspace limits with state well past the command limits; the
  numbers are in the message of commit `e7b2859` and are not reproduced here, because the script that produced them was not kept). Servos carry momentum and droop. That is why the monitor
  exists as a separate module and a test checks it does not import the filter.
- **Margins come from the state.** Joint margin 0.003 rad plus 0.02 s times the joint's speed toward the limit; arm commands at
  most half the speed limit per step and the gripper at most 2 rad/s per step; a blocked arm is sent back toward the last pose
  seen inside the box (holding it let droop carry it farther out). The sources are in the commit messages of `e7b2859`,
  `1ce5827` and `36b314d` (found with short trials on the first 10 of the scoring seeds that were not kept as scripts, so no number from
  them is quoted here and the scored numbers are not independent of the margins; held-out seeds were not touched).
- **A fixed joint inset failed.** With 0.04 rad, B2 had no filtered joint or speed break but one filtered workspace step in
  `fault noise` and one in `fault spike` (verified (`cat runs/20261119T210818Z-safety-scores/table.txt`, exit 0)), and ACT lifted
  0 of 100 behind the filter on every row except `start_pose` (7): its controller pins `wrist_flex` at
  its limit for the whole reach, and the filter held it 40 mrad short (verified: the `rll.safety_scores` command above for ACT, with the fixed 0.04 rad inset of commit `1ce5827`, exit 1, `runs/20261119T213325Z-safety-scores`).
- **Joint-range tolerance 0.02 rad (Khoi's decision).** MuJoCo's joint limits are soft: the unfiltered B2 policy passes a joint range by 10 to 15 mrad
  in every stress row but `start_pose` (27 mrad), verified by `scripts/safety_lost_seeds.py` above. Speed and workspace keep zero tolerance.
- **The box is the agreed one plus the filter's slack.** The monitor's box is x 0.12-0.34, y +-0.20, z 0-0.24 m (floor at the table
  plane); the filter keeps the gripper frame in x 0.14-0.32, y +-0.18, z 0.01-0.23. With the smaller box as both the limit and the
  filter region the clean policy could not reach a large cube at x = 0.30.
- **Not done:** dynamics-aware filtering (the filter cannot promise a state limit, only keep margins that held on these policies and
  faults), the failure monitor (J2), the hand stop (J3), a barrier-function filter (J4), the place and reach policies, a gripper-frame
  speed limit, held-out scoring. A limit tuned on B2 and ACT may not hold for another policy or fault.

<!-- label-check -->
## Task sentences (K1)

Level 1 of the language path: every episode of a dataset gets one sentence that says which task it shows ("Pick up the green
cube and lift it."), stored so that later steps (the LeRobot export, a language-conditioned policy) can read it. The foundation's
episode format has no task field and is frozen, so the sentence is not written into the dataset. A new folder under `runs/`
holds `tasks.json`: the source folder, the SHA-256 (a fingerprint of the file) of its manifest, and per episode the file, its SHA-256, the cube seed, the
task and the sentence. The source is only read. Code: `src/rll/tasks.py` (registry), `src/rll/task_sentences.py` (command).

```
env -u PYTHONPATH uv run python -m rll.task_sentences label DATASET --task lift|place    # writes runs/<stamp>-task-sentences
env -u PYTHONPATH uv run python -m rll.task_sentences check runs/<stamp>-task-sentences/tasks.json
```

Two tasks have episodes: `lift` and `place`, three paraphrases each, chosen per episode from (task, cube seed, position in the
dataset), so labelling twice gives the same sentences; `check` accepts any of a task's registered sentences, it does not
recompute the choice. Reach (H1) has no episodes and no entry. No new seed block, and no policy is scored here, so there is no
do-nothing or random run to check: the negative cases are episodes built by hand in `tests/test_tasks.py` (a cube left on the table,
a lift that stops under the threshold, a lift that comes back down, a cube held over the target).

`check` exits 0 only if the sidecar and the source list the same episodes with the same hashes, the source has not changed since
labelling, every sentence is one of the registry's sentences for its task, and every episode's arrays perform the task it is
labelled with. The arrays are read, not the label: `lift` is a cube bottom above the foundation's 5 cm threshold in the last
row and, where the start state stores a target, not over it; `place` is a cube resting on the table within 2 cm of the target stored in the start state. A place episode that goes up and
comes down is not a lift. `label` writes nothing for data that fails this, then reads back what it wrote with `check`.

**Result.** Labelled with `env -u PYTHONPATH uv run python -m rll.task_sentences label DATASET --task TASK` (each folder's `run.json`
holds the exact command) and read back with `env -u PYTHONPATH uv run python -m rll.task_sentences check <folder>/tasks.json`:

| dataset | task | episodes | folder | `check` |
|---|---|---|---|---|
| `vendor/teleop-il/datasets/human_demos_100` | lift | 100 | `runs/20261120T154256Z-task-sentences` | verified (`check`, exit 0) |
| `vendor/teleop-il/datasets/transformed_copies_798` | lift | 798 | `runs/20261120T154304Z-task-sentences` | verified (`check`, exit 0) |
| `runs/20261118T175645Z-place-demos/dataset` | place | 100 | `runs/20261120T154308Z-task-sentences` | verified (`check`, exit 0) |

With the wrong task the command fails and writes nothing: verified (`label vendor/teleop-il/datasets/human_demos_100 --task place`,
exit 1, prints `FAIL: 100 problem(s)`); verified (`label runs/20261118T175645Z-place-demos/dataset --task lift`, exit 1, same
line). `tests/test_task_sentences.py` also hand-edits a sidecar (other task, other task's sentence, missing, extra or wrong-hash
entry, a changed source episode or manifest, a malformed file) and expects exit 1 each time: verified (`env -u PYTHONPATH uv run
pytest tests/test_tasks.py tests/test_task_sentences.py -q`, exit 0, 40 passed).

What this does not do: it does not export LeRobot data (N1 will read `tasks.json` for that), and it does not say that a sentence
is a good instruction for a model, only that it is attached to the right episodes.

## Physics conditions (L1)

Three physics settings become stress axes of the same pick-and-lift task, so that a policy (or the expert) can be asked whether
it still works when the simulator itself is a little different. Each is drawn per episode from the seed, like the A1 axes, and
applied from the stored frozen values at every reset, so an episode never inherits the last one's settings. Code:
`src/rll/condition.py` (axes), `src/rll/condition_env.py` (applied at reset), `src/rll/stress_scores.py` (the same gate).

- **Timestep.** `substeps` physics steps per 50 ms control step, 5 to 20 (10 ms down to 2.5 ms; the frozen environment uses 10, which is 5 ms).
  The control step and the 1 s success hold are unchanged: the hold is still 20 control steps.
- **Solver.** `solver_iters`, the constraint solver's iterations, 3 to 10 (the frozen environment uses 10).
- **Contact softness.** `softness`, a scale on the contact `solref` time constant of the cube and gripper geoms, 0.5 to 3 (above 1 is softer).
  MuJoCo raises a contact time constant to at least two timesteps, which at the frozen 5 ms is 0.01, the value the gripper geoms
  start at. So below 1 the axis does nothing at the frozen timestep and only stiffens the grasp when the timestep is shorter:
  verified (`env -u PYTHONPATH uv run python scripts/physics_softness_effect.py`, exit 0) prints a deepest gripper-cube penetration of
  3.33 mm at softness 0.5 and 3.31 mm at 1.0 with 10 substeps, 1.39 mm and 3.33 mm with 20, and 5.02 and 6.09 mm at softness 2 and 3
  with 10. In `physics_softness` alone the effective range is therefore about 1 to 3; in `physics` the stiff half bites only on
  episodes that also draw a short timestep. A longer timestep makes even softness 1 softer than the frozen setting.
- `physics` draws all three together. The starting ranges were written before any run (claim: the ranges are in commit `eb7ecb8`, which comes before the stress-run commits `9b37ede` and `6af16bd`; a trial run before that commit would not show in the history). The new axes are drawn last, so every
  earlier condition draws what it drew before (a test pins literal draws printed before the change).

```
env -u PYTHONPATH uv run python -m rll.stress_scores     # the same command as A1, now twelve conditions (34 min 22 s of wall time in the real run)
```

**Result** (verified (`env -u PYTHONPATH uv run python -m rll.stress_scores`, exit 0): `runs/20261123T170501Z-stress-scores`; 100 development
v2 seeds each, null checks pass in every row, the reactive expert lifts 100/100 on standard). Only the expert is scored, not a trained policy:

| condition | range kept | gate expert | foundation expert (unmodified) |
|---|---|---|---|
| physics_timestep | 5 to 20 substeps | 100/100 | 100/100 |
| physics_solver | 6.5 to 10 iterations (halved once from 3 to 10) | 100/100 | 100/100 |
| physics_softness | softness ×0.5 to ×3 | 96/100 | 96/100 |
| physics | 7.5 to 15 substeps, 6.5 to 10 iterations, softness ×0.75 to ×2 (halved once from all three full ranges) | 100/100 | 100/100 |

The eight A1 rows give the same counts as the A1 run: verified (`jq -c '[.conditions[:8][]|.successes]' runs/20261123T170501Z-stress-scores/result.json`,
exit 0) prints `[100,100,100,100,98,100,94,100]`, the same as for `runs/20261116T162305Z-stress-scores`.

**What this shows and does not show.** The scripted expert is not bothered by the full timestep or softness range. The solver
range 3 to 10 missed the 90 of 100 gate and was halved by the rule, which is the gate working (the run does not record the
first score, so no number is claimed for it, nor which end of the range caused it); the three axes together at full range were
also halved once.
One gap, shared with the A1 model axes: `snapshot` and `restore` of the foundation do not store the timestep, solver or softness,
so a restore taken in one episode and replayed after a reset to a different draw would run under the wrong physics (no code here
does that today). It says nothing about learned policies, which are the point of the next step: scoring B2 and ACT under these conditions. A second
simulator (L2) is not built, held-out v2 is not scored, and gravity, damping and other physics axes are not included.

## LeRobot export (N1)

Level 1 of the ecosystem path: a dataset in this project's format becomes a LeRobot v3.0 dataset in a new folder, and a separate
command opens that folder with LeRobot's own loader and compares everything it returns with the source. Code:
`src/rll/lerobot_export.py` (the exporter), `tools/lerobot_check/check_roundtrip.py` (the check).

```
env -u PYTHONPATH uv run python -m rll.lerobot_export export DATASET TASKS_JSON      # writes runs/<stamp>-lerobot-export
env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_check/check_roundtrip.py runs/<stamp>-lerobot-export
```

`TASKS_JSON` is the K1 sidecar of that dataset. The export writes nothing and exits 1 unless that sidecar passes the K1 `check`
against this very dataset and every episode's recorded success flag is true. The run folder holds `dataset/` (the LeRobot root:
`meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, one episodes file, one data file, 20 fps, no video) and `run.json`.

- **Features.** `observation.state` is the six joints (`qpos[:, :6]`, shoulder_pan to gripper, the order of the actuators),
  `action` is the recorded joint targets, `observation.environment_state` is the cube pose (x, y, z, quaternion w x y z), all float32.
  The task sentence of each episode comes from `tasks.json`. Seed, source, success, source file and SHA-256 per episode are in
  `meta/rll_episodes.json`, which LeRobot ignores.
- **Not exported.** Joint velocities, the tracking and assist flags and the initial simulator state. An exported episode therefore
  cannot be replayed in the simulator, and there is no video.
- **Stats.** LeRobot's loader needs per-episode and aggregate stats, so the exporter computes them. Min, max, mean and population
  std equal LeRobot's own to float rounding. Quantiles do not: LeRobot estimates them from a histogram, and the exporter writes exact
  ones instead (`scripts/lerobot_quantile_difference.py` prints the difference: up to 1.4 at q01 on 100 random frames, exit 0,
  from `env -u PYTHONPATH uv run --project tools/lerobot_check python scripts/lerobot_quantile_difference.py`). The aggregate quantiles follow LeRobot's rule
  (a minimum or maximum over the episodes' estimates, not a global quantile). Nothing here trains on them; a quantile-normalised
  policy would see numbers that differ from a dataset LeRobot wrote itself.
- **Two environments.** LeRobot 0.7.0 needs `numpy<2.3` and this project runs numpy 2.5, so the exporter (pyarrow and pandas, group
  `export`) never imports LeRobot and the check is its own uv project with its own lock and CPU torch. The check reads the source
  `.npz` files with numpy only and imports nothing from `rll` or `teleop_il`, so it shares no code with the exporter. Run
  `env -u PYTHONPATH uv sync --project tools/lerobot_check` once; the slow tests skip with a message without it.

`check_roundtrip.py` exits 0 only if: LeRobot's `LeRobotDataset` opens the folder offline; episode count and order equal the source's;
every episode has the source's number of frames and the right `frame_index`, `episode_index` and `index`; every state, action and
environment-state value is within 1e-6 of the source; each timestamp is within one float32 step of the source time; each episode's
sentence, as the loader returns it, equals its `tasks.json` entry; the sidecar's seed, source, task and SHA-256 equal the source manifest, files
and `tasks.json`, and nothing it points to changed since the export; and the stats hold three ways (a numpy recomputation of every key and
quantile, LeRobot's `compute_episode_stats` for min, max, mean, std and count, and LeRobot's `aggregate_stats` against `stats.json`).
A malformed export prints FAIL and exits 1, never a traceback.

**Result.** Each dataset was exported with `env -u PYTHONPATH uv run python -m rll.lerobot_export export DATASET TASKS_JSON`
(each folder's `run.json` holds the command) using the K1 sidecars of the table above, and read back with the check command above:

| dataset | episodes | frames | folder | largest difference (state, action, environment state) | check |
|---|---|---|---|---|---|
| `vendor/teleop-il/datasets/human_demos_100` | 100 | 16075 | `runs/20261123T220035Z-lerobot-export` | 6.0e-08, 6.0e-08, 3.0e-08 | verified (`check_roundtrip.py runs/20261123T220035Z-lerobot-export`, exit 0) |
| `vendor/teleop-il/datasets/transformed_copies_798` | 798 | 116742 | `runs/20261123T220050Z-lerobot-export` | 1.2e-07, 1.2e-07, 3.0e-08 | verified (`check_roundtrip.py runs/20261123T220050Z-lerobot-export`, exit 0) |
| `runs/20261118T175645Z-place-demos/dataset` | 100 | 20671 | `runs/20261123T220107Z-lerobot-export` | 6.0e-08, 6.0e-08, 3.0e-08 | verified (`check_roundtrip.py runs/20261123T220107Z-lerobot-export`, exit 0) |

The frame counts equal the sources' manifest totals. The differences are float32 rounding, the cost of storing float32, and sit
well under the 1e-6 bar. The bar is absolute: a float32 step is 1.9e-6 above about 16, so a dataset with values that large would fail on
rounding alone. The joint values here stay under 2 in the two 100-episode sets and under 2.87 in the 798 copies (`wrist_roll`),
and no cube pose value is above 1 in size: verified (`jq -c '.["observation.state"], .["observation.environment_state"] | .min, .max' runs/20261123T220035Z-lerobot-export/dataset/meta/stats.json runs/20261123T220050Z-lerobot-export/dataset/meta/stats.json runs/20261123T220107Z-lerobot-export/dataset/meta/stats.json`, exit 0).

**Negative cases.** The check fails on a corrupted export, each clause with its own copy, and the exporter refuses a source that
does not hold: verified (`env -u PYTHONPATH uv run pytest tests/test_lerobot_env.py tests/test_lerobot_export.py tests/test_lerobot_export_command.py tests/test_lerobot_roundtrip.py -q`,
exit 0, 66 passed; the 34 round-trip tests are marked slow and start LeRobot each time). They cover a dropped, reordered or truncated
episode, a value changed by 1e-3 and by 2e-6, a changed timestamp, a wrong or edited sentence, a changed seed or hash in the sidecar,
a source file changed after the export, edited stats, and malformed or missing `info.json`, parquet files and sidecar. No scoring path is added and there is no new seed block, so
no do-nothing or random check applies.

What this does not do: it does not train anything on the export (LeRobot's own ACT on this data is N2), it does not upload anything
to the Hub, and it says nothing about whether LeRobot's training code runs on these files, only that its loader reads them back
exactly. A round trip proves the files equal the source; it does not prove that the choice of features suits a policy.

## Policy in the browser (O2)

Level 1 of the browser path: the pinned state policy (`vendor/teleop-il/models/state_policy_v2/copies_seed0`, ONNX contract v2, the input and output format of the earlier project's policy files) runs in
a web page, with MuJoCo compiled to WebAssembly (a way to run compiled code inside the browser; `@mujoco/mujoco` 4.0.1, the same engine version as the Python side) and
onnxruntime-web 1.31.1, and a separate Python program compares what the page returns with Python's own rollout of the same policy.
Code: `web/` (the page, `src/` the simulator, controller, policy and view, `check/` the drivers, `test/`), `src/rll/browser_parity.py`
(fixtures), `src/rll/browser_compare.py` (the check). Setup once: `cd web && npm ci` (Node and a Chrome at `/usr/bin/google-chrome`,
or set `CHROME=` to your browser's path). The slow tests skip with a message without them.

```
env -u PYTHONPATH uv run python -m rll.browser_parity fixtures            # writes runs/<stamp>-browser-fixtures (models, start positions, pinned policy, Python's rollouts)
(cd web && npm test)                                                       # the JavaScript core against the recorded Python data, in Node
(cd web && node check/run_browser.mjs FIXTURES)                            # headless Chrome runs the suite; writes runs/<stamp>-browser-parity/results.json
env -u PYTHONPATH uv run python -m rll.browser_parity compare FIXTURES RESULT   # the check: PASS or FAIL, exit 0 or 1
(cd web && node check/run_view.mjs FIXTURES --seed 20000)                  # the view: one watched episode, its outcome against Python, a non-empty canvas
(cd web && node check/serve.mjs FIXTURES)                                  # serves the page for a person: prints the URL to open in Chrome
```

**What the check compares.** The page does not reproduce numpy's random numbers: Python writes the start position of each episode
(17 significant digits) and the scene as a compiled binary model (an XML export of the model failed the array-by-array comparison in `tests/test_browser_parity.py` on its first run, so the XML route was dropped; a test compares every array with `build_model`'s). Everything else is ported: the six features, the
action-chunk ensemble (20 steps, m 0.01) with its open and close thresholds, the damped-least-squares controller, and the lift-hold
success rule. The bars were fixed before the first run, from the 5 mm height bar of the C++ rollout parity in the I1 section above: the success flag and the step count equal on every
seed, final cube and lift height within 5 mm, ONNX output within 1e-4 of Python's on recorded observations (onnxruntime-web against ONNX Runtime in `web/test/policy.test.mjs`, and ONNX Runtime against the PyTorch checkpoint in `tests/test_browser_parity.py`), the controller within 1e-6
on recorded joint states. `compare` also checks that the page's own echoes (start position, policy file SHA-256, engine version) equal
files the page does not control, that the seed sets match with none missing, extra or duplicated, and the null checks (do-nothing 0 of 100
lifts, random at most 2 of 100; the random actions are a Python-written file, so each seed also compares). A missing, malformed or
`null` result prints FAIL and exits 1, never a traceback.

**Result.** The browser run is verified (`cd web && node check/run_browser.mjs ../runs/20261124T091944Z-browser-fixtures`, exit 0).
The check on it is verified (`env -u PYTHONPATH uv run python -m rll.browser_parity compare runs/20261124T091944Z-browser-fixtures runs/20261124T103106Z-browser-parity`, exit 0),
in headless Chrome 157.0.8103.78 (the version string the driver wrote to `results.json`, claim: puppeteer's `browser.version()`) with engine 4.0.1:

| policy | seeds | success flags equal | step counts equal | largest height gap | lifted in the browser |
|---|---|---|---|---|---|
| state policy v2 | dev 20000-20009 | 10 of 10 | 10 of 10 | 4.41e-07 m | 10 of 10 |
| do-nothing | dev 20000-20099 | 100 of 100 | 100 of 100 | 4.16e-17 m | 0 of 100 |
| random (Python's actions) | dev 20000-20099 | 100 of 100 | 100 of 100 | not gated | 0 of 100 |

Below the gate, in Node: verified (`cd web && npm test`, exit 0, 12 tests). The controller equals Python on 1141 recorded steps (largest gap 2.33e-15
in the joint targets), the features on every step (gap 0), onnxruntime-web equals ONNX Runtime in Python (largest output gap 1.53e-5 against
the 1e-4 bar), and the whole ensemble and controller chain equals Python's when fed Python's network outputs (target gap 1.11e-16, the
open or close flag differs on 0 of 1141 steps).

**Random actions diverge, and that is not a bug.** With the arm thrashing and touching the cube, the WebAssembly and native engines start
2.8e-17 apart at the first control step and are 3.4e-2 apart (cube pose up to 4.2e-3 m) by step 300 on seed 20000 (printed by
`cd web && node --test test/physics.test.mjs`). That is rounding amplified by contact, so for random actions the check gates the success flag and step count but
not the heights; a bar on them would fail on noise. For the policy and the do-nothing policy the heights agree to 4.4e-7 m.

**Negative cases.** Each makes `compare` print FAIL and exit 1: a policy acting on a one-step-old command (the success flag alone does
not catch it; step counts and heights do, which is why `compare` reads them), one success flag flipped, and a network with its largest weight
tensor scaled by 1.5 (the policy SHA-256 differs, and the behaviour clauses fail too). A controller with a wrong weight fails the controller test, and the view check fails
when Python's outcome for the seed differs. verified (`env -u PYTHONPATH uv run pytest tests/test_browser_check.py tests/test_browser_compare.py tests/test_browser_parity.py -q`,
exit 0, 54 passed; the seven in `test_browser_check.py` are marked slow and start Chrome). The malformed-file cases (not JSON, `null`, a list, a null
entry, a missing seed or field, a missing folder) are parametrised in `tests/test_browser_compare.py`.

**Watching it.** `web/page/index.html` has a three.js view (arm as a chain of links between body positions, cube as a box) and a button that
runs one episode of the policy and draws it after every control step. The view only reads simulator state; a test shows an episode gives
the same result with and without it. `check/run_view.mjs` runs it headless and fails unless the outcome equals Python's and the canvas holds
more than a background and a cube (47 colours and 1825 cube-coloured pixels for seed 20000, exit 0). That check is not the gate and says nothing
about how the scene looks. To open the page by hand, run `node check/serve.mjs FIXTURES` and open the URL it prints (local only, read only).

What this does not do. The page is served locally and not hosted; nothing is uploaded. The policy sees the cube position as state, as
B2 does, not through a camera (that is E1's estimator, not run here). Only the pinned state policy runs: no ACT, no place, no reach, which
have no ONNX export. The comparison is one Chrome on one machine, with onnxruntime-web's WebAssembly backend on one thread; it does not
say another browser, a GPU backend or a phone would give the same lifts. The success flag, step count and heights are read from the simulator
state in the page; the page's status line is for people and the check never reads it. The 10 browser seeds are development seeds, no
seed was used to choose a bar, and there is no new seed block.

## Kalman filter and cube tracking (P1)

Part A of the sensor-fusion path, the part that needs no hands: a small linear Kalman filter (it blends a motion model with noisy measurements to track a position, also through a gap with no measurement; `src/rll/kalman.py`, numpy only, meant to be
shared with the second project) and a simulated test of it (`src/rll/cube_tracking.py`). Part B (printing a ChArUco sheet, a checkerboard with marker codes the webcam can find, calibrating the
webcam, recording marker clips and running the filter on them) needs you at the desk and is not done; its software is below (calibration section).

```
env -u PYTHONPATH uv run python -m rll.cube_tracking run                      # writes runs/<stamp>-cube-tracking, prints PASS or FAIL, exit 0 or 1
env -u PYTHONPATH uv run pytest tests/test_kalman.py tests/test_cube_tracking.py -q
```

**The scenario.** A scripted expert lifts the cube on the 100 development seeds. The camera gives the cube's position with 3 mm noise per
axis at 20 Hz, except for a 1 s (20 step) occlusion that starts the moment the cube first rises 2 mm. While the jaws are commanded closed the
filter also gets the arm's own state: the cube hangs about 10 mm below the gripper frame, a second measurement with 5 mm noise. The filter never
reads the true cube pose; the truth only places the occlusion and scores the estimate (a test garbles the truth inside the window and the
estimate does not change). The noise levels, the offset, the process noise and the 10 mm budget were fixed before the first scored run and
not changed after it (claim: each constant appears once in the git history, in the commit that added `rll/cube_tracking.py`). That does not mean no
scored seed informed them: the 10 mm held offset came from a probe on seed 20000, one of the scored seeds, so it is checked against seeds that are not scored.
The probe is verified (`env -u PYTHONPATH uv run python scripts/held_offset_probe.py`, exit 0): a mean of -8.7 mm below the gripper (range -10.9 to -6.7 mm) on training seeds 0 to 9,
and 2.1 mm and 1.3 mm sideways, which the filter treats as noise (its offset noise is 5 mm). The 3 mm camera noise is an assumption, not E1's measured error. Two controls must exceed the budget on more than half of the
seeds (the PASS line prints on how many each does): a camera-only constant-velocity filter and holding the last picture.

**Result.** The run is verified (`env -u PYTHONPATH uv run python -m rll.cube_tracking run`, exit 0), folder `runs/20261124T112251Z-cube-tracking`.
The table is verified (`env -u PYTHONPATH uv run python scripts/cube_tracking_summary.py runs/20261124T112251Z-cube-tracking`, exit 0):

| estimate | median of the worst error in the occlusion | worst of 100 seeds | over the 10 mm budget |
|---|---|---|---|
| fused (camera and gripper) | 4.14 mm | 8.02 mm | 0 of 100 |
| camera only, constant velocity | 157 mm | 326 mm | 100 of 100 |
| hold the last picture | 61.2 mm | 68.5 mm | 100 of 100 |

The fused filter's mean normalised error (NEES, 3 degrees of freedom, ideal about 3) is 2.40 over the 100 seeds (per seed 1.95 to 2.98): slightly
cautious, not overconfident. That number is printed, not gated, because the lift is not exactly the filter's constant-velocity model.

**Consistency tools and their negative control.** verified (`env -u PYTHONPATH uv run pytest tests/test_kalman.py tests/test_cube_tracking.py -q`, exit 0).
On generated linear-Gaussian data a matching filter's mean NEES (one value per run, at its last step, over 200 independent runs) and mean
innovation statistic (NIS: how big the filter's surprise at each measurement is, over time) fall inside their 95 percent chi-square bounds; a filter whose process noise is 100 times too small falls
outside them, so the check can fail. The bounds assume independent values: true for NIS over time and for NEES across runs, not for NEES over the
steps of one run, whose errors carry from step to step (pooling those steps, as this test did before, made the interval too narrow).
A slow test replicates the NEES check with numpy random seeds 1000-1099 (generated data, not simulator seeds) and allows at most 10
misses of 100, which a true 5 percent rate exceeds with probability about 1 percent (binomial); verified (`env -u PYTHONPATH uv run pytest tests/test_kalman.py -q -s -k 5_percent`, exit 0): 6 of 100. A wrong held offset (6 cm instead of 1 cm)
breaks the budget in the tracking test, and `--budget-m 1e-6` makes the command exit 1. The chi-square bounds use the Wilson-Hilferty
approximation (no scipy dependency) and a test compares them with scipy within 0.2 percent.

What this does not do. It says nothing about a real camera: no marker has been seen, no calibration done, and the real measurement noise is
unknown. The scenario has one occlusion shape (the gripper hides the cube during the lift) and one cube. It is not a policy scoring path, so
the do-nothing and random checks do not apply, and no new seed block was used.

### Calibration pipeline (P1, part A2)

`src/rll/calibration.py`: a ChArUco board (7 x 5 squares of 40 mm, markers of 30 mm, `DICT_5X5_100`), a calibration from photographs of it, and a
synthetic test camera. A real calibration has no ground truth, so the pipeline is first run on 16 views rendered from a camera whose matrix is
known (ideal pinhole, no lens distortion, no blur) and the recovered matrix is compared with it.

```
env -u PYTHONPATH uv run python -m rll.calibration board                # writes runs/<stamp>-charuco-board/charuco_board_A4.pdf (print this) and a PNG
env -u PYTHONPATH uv run python -m rll.calibration synthetic            # the pipeline against the known camera
env -u PYTHONPATH uv run python -m rll.calibration images FOLDER        # calibrate from photographs of the printed board (your step)
```

**Result against the known camera.** verified (`env -u PYTHONPATH uv run python -m rll.calibration synthetic`, exit 0), folder
`runs/20261124T113735Z-calibration-synthetic`: 16 views, reprojection error 0.187 px (how far the board's corners, projected back with the fitted camera, land from where they were seen; bar 1 px, the roadmap's). Against the true matrix the
focal lengths are off by 0.011 and 0.004 percent (bar 2 percent) and the principal point (the image point the camera looks straight at) by 2.35 px and 2.73 px (bar 5 px; these four bars were
fixed before the first run). The principal point is the weakly determined part of a planar calibration, and 2.73 px against a 5 px bar is about half the margin.
The fitted distortion terms are not zero (k2 0.243, k3 -0.367) although the synthetic camera has none: the fit is free to use them. The numbers of an earlier
revision of this paragraph (0.171 px, 3.58 px) came from the code before `render_views` was refactored and did not reproduce; the review found it, and these are from a fresh run. The tests also show the pipeline can fail: corners moved by about 3 px break the 1 px bar, fewer than 10 usable views are refused, and the
folder reader prints FAIL and exits 1 for a missing or empty folder, a file that is not an image, pictures without the board, and images of
different sizes, a 16-bit image (refused as not 8-bit) and a four-channel image (used). The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_calibration.py -q`, exit 0, 19 passed).

**What needs you.** Print `charuco_board_A4.pdf` on A4 paper, landscape, with the scale set to Actual size (not Fit to page), and check one black square with a ruler (it should be 40 mm). The PDF carries its own size: a PNG does not, and printing the PNG "at 100 percent" would give squares of 35 or 26 mm depending on the program. A PDF renderer (poppler) measures the board in the file as 280 by 200 mm in a test; what your printer does is the ruler check. Then
`env -u PYTHONPATH uv run python -m rll.webcam photos` opens the webcam with a live window; press SPACE to save a photo (it saves only when the board is seen) and Q to quit.
Take 10 to 20 photographs from different distances and tilts, board fully in view and in focus. The tool saves them at 640x480 in a new folder, and prints the `images` command to run
next. The pass bar is a reprojection error under 1 px; with a real camera there is nothing to compare the matrix with, and
the synthetic views say nothing about lens distortion or blur, so a real webcam may need more views or a steadier board.
The tests of the webcam tool are verified (`env -u PYTHONPATH uv run pytest tests/test_webcam.py -q`, exit 0, 8 passed). They use a fake camera, so the live window and the real webcam are not covered by any test.

### Marker tracking (P1, part A3)

`src/rll/marker_tracking.py`: the board's centre in the camera frame from one image (corners, then `solvePnP`, which finds the board's position from its corners, with the calibration), and the same
`rll.kalman` filter over the positions, with frames that show no board handled as prediction only. The measurement noise is estimated from the first
static frames of a recording; the process noise is fixed at 1.0 m^2/s^3 in advance.

```
env -u PYTHONPATH uv run python -m rll.marker_tracking synthetic                                  # a moving board with a known truth and a 0.5 s dropout
env -u PYTHONPATH uv run python -m rll.marker_tracking clip FOLDER --calibration calibration.json   # your recording (static start, then moving)
```

**Result on synthetic frames: two bars pass, one fails.** The command exits 1 (`env -u PYTHONPATH uv run python -m rll.marker_tracking synthetic`, exit 1),
folder `runs/20261124T112805Z-marker-tracking-synthetic`. The bars were fixed before the first run: a noise-free view's pose within 2 mm and 1 degree,
the filtered error RMS below the raw measurements', the 10-frame (0.5 s) dropout coasted within 10 mm, and the innovation statistic (NIS) not above its 95 percent upper bound.

| clause | result |
|---|---|
| noise-free pose within 2 mm and 1 degree | pass (test) |
| filtered RMS error below raw | pass: 4.56 mm against 4.74 mm |
| dropout coasted within 10 mm | **FAIL: 62.93 mm** |
| NIS not over its upper bound | pass: mean 0.89 (bounds 2.56 to 3.48, ideal 3); the filter is cautious |

The first synthetic run was vacuous: the rendered images alone gave positions good to 0.64 mm and a noise estimate of 0.01 mm (claim: `runs/20261124T112704Z-marker-tracking-synthetic/results.json`, from the code before the position noise was added), so the filter had nothing to improve
and the numbers said nothing. I then added 3 mm of Gaussian position noise per axis (an assumed webcam noise, not a measured one) and that is what the table
shows. The dropout bar fails because a velocity estimated from noisy positions is extrapolated for half a second; without the added noise the same bar passes
(a test checks it) with the images' own noise. The bar stands: it was not loosened after the run, and a smaller process noise, which would give a smoother velocity, was
not tried to rescue it (a process noise 100 times smaller appears only in the negative control below). The dropout clause is recorded as a strict expected failure in `tests/test_marker_tracking.py`, so a fix shows up.
The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_marker_tracking.py tests/test_calibration.py -q`, exit 0, 43 passed, 1 xfailed).

**What the innovation check can and cannot catch.** A filter whose measurement and process noise are both far too small goes over the NIS bound (a test). A measurement
noise 100 times too small on its own does not: with the process noise at 1.0 m^2/s^3 the innovation covariance is dominated by the process noise, and the mean NIS stays under its
bound (a test records this, because the plan expected the opposite). So the real-data check says the filter is not overconfident overall; it does not say the measurement noise is right.

The roadmap's check for real recorded data is the innovation consistency, which needs no ground truth: `clip` reads the frames and a `calibration.json` from the `images` command,
estimates the noise from the first `--static` frames, and prints FAIL (exit 1) when the mean NIS is over its upper bound. It also prints FAIL and exits 1 for a missing or
empty folder, an unreadable image, a missing, malformed or `null` calibration file, a calibration made at another image size than the frames, a camera matrix without positive focal lengths, 16-bit frames, no board in any frame and too few static frames (tests cover each). The
cube tracking above, which does pass its budget (8.02 mm through a 1 s occlusion), is the part of this path that carries gripper state as a second measurement; the marker filter has no such second source.

**What needs you, in order.** Print the board and check one square with a ruler; take 10 to 20 photographs with `rll.webcam photos` and run `images` on them; then run
`env -u PYTHONPATH uv run python -m rll.webcam clip` (3 s countdown, 10 s at 20 frames a second) holding the board still for the first 2 seconds and moving it slowly after, and run
`rll.marker_tracking clip` on the folder it prints, with `--static 40`. Until then nothing here has seen a real camera.

## Progress metrics (A2)

Level 2 of the evaluation path: five numbers about how a policy lifts, read from the recorded states of each episode, so that two policies that both
lift 100 of 100 can still be told apart. Code: `src/rll/progress_metrics.py`, tests: `tests/test_progress_metrics.py`.

```
env -u PYTHONPATH uv run python -m rll.progress_metrics run      # expert, state policy v2, do-nothing, random on the 100 development v2 seeds (about 7 minutes; the last full run took 6 min 42 s)
env -u PYTHONPATH uv run pytest tests/test_progress_metrics.py -q
```

The metrics, with thresholds fixed in the code (claim: the thresholds are in the first commit of the code, `eb9fa69`, and a diff of the threshold lines against the later commit `35436fa` shows no change; the recorded run came after the first commit): **closest approach** (smallest distance from the gripper frame to the cube's grasp point, mm),
**time to lift** (seconds until the cube's lowest point is first above 5 cm), **slips** (times the cube was up at least 20 mm and then fell below 10 mm; only the cube's height is watched, so a cube that is knocked up and back down counts too), **joint-limit hits**
(control steps with any of the five arm joints within 1e-3 rad of its true range) and **smoothness** (root mean square of the second difference of the arm joint
positions, rad per step squared; 0 is a straight line).

**Result.** verified (`env -u PYTHONPATH uv run python -m rll.progress_metrics run`, exit 0), folder `runs/20261124T141901Z-progress-metrics`, development v2 seeds 40000-40099
(each number is a mean over the episodes that have it; the time to lift is over the episodes that lifted):

| policy | lifts | closest approach | time to lift | slips | limit hits | smoothness |
|---|---|---|---|---|---|---|
| expert | 100/100 | 0.1 mm | 5.92 s | 0.00 | 70.4 | 0.0141 |
| state policy v2 | 100/100 | 3.0 mm | 4.90 s | 0.00 | 20.4 | 0.0056 |
| do-nothing | 0/100 | 119.4 mm | none | 0.00 | 0.0 | 0.0000 |
| random | 0/100 | 40.2 mm | none | 0.06 | 0.0 | 0.1030 |

What the numbers say, and do not. The two lifting policies differ where the lift rate cannot show it: the cloned policy lifts about a second sooner and moves more smoothly,
and the expert comes within 0.1 mm of the grasp point while the policy comes within 3 mm. Both policies hold one joint at its limit for much of the episode: the same run prints that it is `wrist_flex` and no other joint. So 70.4 for the
expert is about half of its steps with that one joint pinned at its upper bound, not 70 separate events. The random policy's 0.06 slips are cubes knocked up and back down, not grasps that slipped.
Nothing here says that a limit hit or a slip is bad for a policy by itself, and the smoothness number is not comparable between tasks with different motions.

**What was checked.** The metrics equal hand-worked values on small hand-built traces and an independent recomputation on one recorded expert lift.
The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_progress_metrics.py -q`, exit 0, 21 passed). They include the real limits and real slips on a recorded expert lift, and a missing policy file (FAIL, not a traceback). The command (its `main`, in tests) also fails (exit 1) if any episode that the harness scores as a success has
no lift in the metrics, if a do-nothing episode shows a lift, or if the expert gate or the null checks fail; a test replaces the metrics with one that never sees a lift, one that sees a lift in a do-nothing episode, a weak expert and lifting null policies, and each makes it exit 1. The null checks pass: do-nothing lifts 0 of 100 and random 0 of 100 (at most 2 allowed). There is no new seed block. The command reads only the pinned policy files, and a missing one prints FAIL.

## Sequential comparison (A3)

Level 3 of the evaluation path: score two policies on the same seeds and stop as soon as the evidence says which is better, instead of always scoring 100 seeds. Code:
`src/rll/sequential.py`, tests: `tests/test_sequential.py`.

```
env -u PYTHONPATH uv run python -m rll.sequential check                          # the error rates on 10 000 simulated comparisons per case (about 5 s)
env -u PYTHONPATH uv run python -m rll.sequential compare RUN_FOLDER A B         # two policies of a rll.progress_metrics run (A2)
env -u PYTHONPATH uv run pytest tests/test_sequential.py -q
```

**The test.** A seed where both policies lift or both fail says nothing. A seed where only A lifts counts for A, where only B lifts for B; if the policies are equal each such seed is a coin
flip. The test is a betting e-process: with w seeds for A and l for B, the evidence for "A is better" is the mean over three bets (0.25, 0.5, 0.75) of (1+bet)^w (1-bet)^l, and the same with
w and l swapped for B. "A is better" is declared when the evidence reaches 2/alpha = 40 (alpha 0.05), and likewise for B; each side is then wrong with probability at most 0.025, so a wrong
declaration has probability at most 0.05, however often you look. If the seeds run out first the answer is "undecided". alpha, the bets and the factor 2 are fixed in the code and were not tuned.

**Result.** verified (`env -u PYTHONPATH uv run python -m rll.sequential check`, exit 0), folder `runs/20261124T142513Z-sequential-check`, 10 000 simulated comparisons of up to 100 pairs per case:

| case | measured | bound |
|---|---|---|
| both lift with probability 0.5: a winner declared | 0.0276 | 0.05 |
| both lift with probability 0.9: a winner declared | 0.0138 | 0.05 |
| both lift with probability 0.99: a winner declared (a sanity row that cannot fail, see below) | 0.0000 | 0.05 |
| A at 0.9, B at 0.7: the wrong winner declared | 0.0000 | 0.05 |
| A at 0.95, B at 0.5: the wrong winner declared | 0.0000 | 0.05 |
| A at 0.6, B at 0.5 (near the boundary): the wrong winner declared | 0.0007 | 0.05 |

The 0.99 row cannot fail, so it is not evidence: only about 2 of 100 pairs are discordant there (2 x 0.99 x 0.01), while any decision needs at least
9 one-sided wins (8 give (1.25^8 + 1.5^8 + 1.75^8) / 3 = 39.85, under 40), so it reads about 0 whatever the test does unless the threshold is so low
that a handful of wins decide. The check as a whole can fail: a test shows it exits 1 for a threshold of 1/alpha.

For power, the same run prints that the right winner is declared in 0.818 of comparisons for 0.9 against 0.7 (mean 51.8 pairs when decided) and in 1.000 for 0.95 against 0.5 (mean 21.2 pairs), and in 0.133 for 0.6 against 0.5 (mean 53.2 pairs): a small difference is mostly left undecided in 100 seeds.
Power is printed, not gated. On the recorded A2 results, verified (`env -u PYTHONPATH uv run python -m rll.sequential compare runs/20261124T141901Z-progress-metrics policy_v2 random`, exit 0): policy v2 is
better than random, decided after 9 of 100 pairs. The same command for the expert against policy v2 says undecided after 100 pairs (neither lifted a seed the other missed).

**What was checked.** The loop version (one pair at a time) equals the vectorised formula the check uses; two A wins give an evidence value equal to a hand-worked number; a naive test that
looks after every pair and stops at a 5 percent z-test exceeds the bound (a test shows it does, which is why the sequential test exists); a test that declares far too early makes the command exit 1.
The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_sequential.py -q`, exit 0, 33 passed). `compare` reads a results file and prints FAIL (exit 1) for a missing folder, a file
that is not JSON or is `null`, no policies, an unknown policy name, different seeds, a non-boolean success, an empty list, a non-object entry, a seed listed twice, a policy compared with itself, a file whose own list of seeds differs from its episodes, and a nested file that overflows the parser (tests cover each); `check` refuses a trial count below 1 and a folder it cannot write.

What this does not say. It compares lift or no lift on paired seeds; it does not compare the progress metrics of A2. The error bound needs one thing: when the policies are equal, a seed
where exactly one of them lifts is, given everything before it, equally likely to favour either. Scoring both policies on fresh, unrelated seeds is the usual way to get that. A stopped comparison reports
a winner, not how large the difference is, and "undecided" is not evidence of equality. The simulations draw the two policies independently; the plain argument (the evidence cannot grow on average
under a fair coin flip) does not need that, but only the independent case is measured here.

### The sheets to print once

`env -u PYTHONPATH uv run python -m rll.print_sheets pack` writes a new folder with two A4 landscape PDFs to print at Actual size: `1_charuco_board_A4.pdf` (this section, 40 mm squares) and
`2_ruler_marks_A4.pdf`: an L of two 100 mm lines with crosses at the ends, taped to the desk for the ruler-scale check of the teleop quality section (the last attempt failed partly because the ruler
was held in the hand and moved; the sheet does not move). Both sizes are checked from the numbers in the PDF and from what a PDF renderer draws.
The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_print_sheets.py tests/test_calibration.py -q`, exit 0, 22 passed). What a printer does is the ruler check: a board square 40 mm, each line 100 mm.
These two sheets are the only printed items any step of the roadmap needs, as far as the plans written so far say; the desk scan with a phone needs nothing printed.

## Colab feasibility spike (S1/A1)

Question: on a free Colab T4, with LeRobot 0.7.0 pinned, can ACT, SmolVLA (all weights, and LoRA rank 16) and Diffusion Policy train on the
image export of the 100 lift demos, and what do they cost in memory and time per step. This measures cost, not quality: no policy is evaluated.
Code: `notebooks/s1_a1_colab_spike.ipynb` (run cell by cell on Colab), `tools/colab_spike.py` (one policy per call, writes `<policy>.json`
and the trainer's log), `tools/spike_summary.py` (the check). Free tier only, nothing pushed to the Hugging Face Hub, `lerobot/smolvla_base` is a public download.

**Result**, verified (`env -u PYTHONPATH uv run python tools/spike_summary.py runs/20261209T103852Z-colab-spike`, exit 0), on the folder downloaded from Colab
(archive sha256 `f55e9c734bade3dc0ee711a22d8e148bf57a90f7f55764069c29e95df4ffa249`). Colab: Python 3.13.16, torch 2.14.1+cu130, lerobot 0.7.0, Tesla T4 with 14.56 GB;
the dataset opened with LeRobot's own loader as 100 episodes, 16075 frames, image 3x96x128.

| policy | peak VRAM (GB) | step time (s) | exit |
|---|---|---|---|
| ACT, batch 8, 200 steps | 1.03 | 0.093 | 0 |
| SmolVLA, every weight trained, batch 8, 200 steps | out of memory | none | 1 |
| SmolVLA, LoRA rank 16, batch 8, 200 steps | 3.10 | 3.197 | 0 |
| Diffusion Policy, batch 16, 50 steps (smoke test) | 5.24 | 1.162 | 0 |

- **Full fine-tuning of SmolVLA does not fit** a T4 at batch 8: the trainer ran out of memory with 14.54 GB in use, and the failure text is kept in `smolvla_full.json`.
  The check accepts a failed run only when a reason is recorded; it exits 1 if a field is missing or malformed.
- **LoRA steps cost about 34 times an ACT step** (3.197 against 0.093 s): 200 steps took about 11 minutes. A run of thousands of steps would need several free
  sessions and checkpointing.
- **Diffusion's step time rests on two timing windows** (50 steps, one reading per 20), so it is a rough number.
- **Peak memory** is the trainer's own `mem_gb` field (`torch.cuda.max_memory_allocated`, tensors only, not the CUDA context). The LoRA value is the same 3.10 in every
  logged window of its log. It looks low next to the full run's out-of-memory: dropping gradients and optimiser state for frozen weights should not save that much, and
  the activations still have to be kept. This is not explained yet; it is reported as measured.

The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_spike_summary.py -q`, exit 0, 77 passed).

What this does not say: that any of these policies learns the task (the losses in the logs are not an evaluation), how the policies compare in success on held-out
seeds (that is S1/A2 onward), or anything about a longer run. Place demos had no image export at the time, so only lift was used;
they were rendered later ([S1/A4 data](#place-images-and-held-out-wording-the-act-training-sets-s1a4-data)).

## Policy harness (S1/A2)

One command scores a policy that sees the policy-camera image, the six joint positions and a sentence, in the closed loop, and reads success
from the simulator, never from the policy. A cell is one policy on one task (lift or place), one of the three paraphrases of that task's
sentence and one scene (a stress condition of the stress suite; place has only the standard scene), over the 100 development v2 seeds (40000-40099).
Code: `src/rll/policy_harness.py` (the command), `src/rll/pipe_policy.py` and `src/rll/policy_wire.py` (a policy in another process), and
`tools/lerobot_policy_server.py` (loads a LeRobot checkpoint in `tools/lerobot_check`, because LeRobot needs numpy below 2.3 and this project runs 2.5).

```
env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy expert --task lift --task place --paraphrase all
env -u PYTHONPATH uv run python -m rll.policy_harness score --policy lerobot:<checkpoint folder> --task lift --video <seed>
```

Policies: `do-nothing`, `random`, `expert` (the scripted expert of the task, a reference row), `lerobot:<pretrained_model folder>` and `pipe:<command>` (any server
that speaks the wire format). Every run writes a new folder under `runs/` with `result.json` (per cell: successes, 95% interval, failed seeds, latency of the
policy call at the 50th and 95th percentile), `table.txt` and, for `--video SEED`, one clip per seed (the policy camera view enlarged three times, labelled
from the simulator's success flag at the end of the episode). The null checks run on every task and scene asked for and their counts are printed.

**Correction (found later, fixed in `930a071`):** until that commit `PlaceEnv.render()` drew no target marker, so the place image an image policy saw had nothing to place on. The scripted expert, do-nothing and random read state, not the image, so the numbers below stand; no image policy was scored on place before the fix. Test: `env -u PYTHONPATH uv run pytest tests/test_place_env.py -q`.

**Result**, verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy expert --task lift --task place --paraphrase all`, exit 0, `runs/20261209T120118Z-policy-harness`):
do-nothing 0/100 and random 0/100 in all six cells; the scripted expert 100/100 in all six cells; the printed null lines read `do-nothing 0/100, random 0/100` for lift and for place.
No trained LeRobot policy had been scored when this slice was built; the first scores are in S1/A4 (ACT) and S1/A6 (SmolVLA) below.
Here the harness was run on a LeRobot ACT checkpoint with random weights, which tests the path from a
checkpoint folder to six joint targets and says nothing about a policy.

**Seeding (fixed 2026-12-10 in `2a67239`, F14 in `docs/FIXLOG.md`).** Every LeRobot harness score recorded before that commit,
ACT and SmolVLA, came from a server that never seeded torch. SmolVLA draws new noise for each action chunk, so its scores were
drawn with unseeded noise and a rerun need not repeat them. For ACT, claim (reading of the pinned LeRobot `modeling_act.py`, not
re-scored): outside training it sets its latent to zeros, so it draws no such noise. The harness now sends the episode seed and
the server seeds torch from it before each action.

The tests are verified (`env -u PYTHONPATH uv run pytest tests/test_policy_harness.py tests/test_pipe_policy.py -q`, exit 0, 55 passed) and, for the real adapter,
verified (`env -u PYTHONPATH uv run pytest tests/test_lerobot_policy_server.py -q`, exit 0, 4 passed; they start the second environment each time).
They cover: the score equals the foundation's `evaluate` on the same seeds; place counts placing, not lifting; the policy gets the sentence of the chosen paraphrase;
an image only when it asks; a failing null check (do-nothing, and random alone) exits 1; held-out seeds refused without a named checkpoint; two policies of one kind do not
overwrite each other's videos; a request that cannot be run, a server that dies or sends garbage and a folder that is not a checkpoint each print FAIL and exit 1 with no
traceback and no run folder.

What this does not say, and limits:
- **Seeds.** `--seeds held-out` (held-out v2, 30000-30099) needs `--checkpoint LABEL` and is written into the result; nothing stops a second held-out run, and the null checks also run on those seeds.
  The rule for how many times is in `docs/BARS.md` (S1/A3): once per final configuration, two configurations at most.
- **Scenes.** The `noise` and `delay` scenes corrupt only the cube pose that a state policy reads; for a policy that reads the image and the joints they equal the standard scene
  (tested: `test_the_noise_and_delay_scenes_do_not_change_what_an_image_policy_sees_but_do_change_the_cube_pose`).
- **Rendering is not bit-for-bit repeatable.** On EGL two renders of one state differ by one gray level at a few pixels, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/render_repeatability.py`, exit 0): in two runs, 7 and 9 of 20 renders on one renderer differed from the first, by at most 1 gray level, at most 17 and 28 pixels;
  20 fresh environments did not differ in either run. An image policy's action can therefore differ slightly between runs, and the image tests allow 2 gray levels.
- **Checkpoints.** The server loads a LeRobot folder with a config, weights and the saved processors. A LoRA adapter folder was refused at first and is
  now loaded on its base model (F12 in `docs/FIXLOG.md`); a fully trained SmolVLA checkpoint
  has not been loaded through it. With several image inputs the real one is named with `--camera-key`.
- **Latency** is the round trip of the call, including the pipe, on this machine's CPU, not a deployment figure. A server that hangs hangs the harness (no timeout).
- The harness reads the seed block's flag as `--seeds held-out --checkpoint LABEL`.

## Dataset card (S1/A1c)

`docs/DATASET.md` says what the three demonstration datasets are: 100 human lift demos (with images), 798 transformed lift copies
and 100 scripted-expert place demos, with sizes, features, the 20 steps per second, sentences, seeds, limits and who made each set.
The lift demos were recorded by a human through the webcam with a grasp assist; the place demos were not. They come from
`rll.place_demos`, a scripted expert. `tools/check_dataset_card.py` compares each number in the card with separate files of the export
(`info.json`, the data parquet, the timestamps, the sidecar and the K1 tasks file), so an export that disagrees with itself also fails.

```
env -u PYTHONPATH uv run python tools/check_dataset_card.py docs/DATASET.md runs/20261208T185319Z-lerobot-export runs/20261123T220050Z-lerobot-export runs/20261123T220107Z-lerobot-export runs/20261209T135325Z-lerobot-export runs/20261209T140721Z-lerobot-export
env -u PYTHONPATH uv run pytest tests/test_check_dataset_card.py -q
```

**Result**, verified (`env -u PYTHONPATH uv run python tools/check_dataset_card.py docs/DATASET.md runs/20261208T185319Z-lerobot-export runs/20261123T220050Z-lerobot-export runs/20261123T220107Z-lerobot-export runs/20261209T135325Z-lerobot-export runs/20261209T140721Z-lerobot-export`, exit 0):
`PASS: 50 fields matched in 5 export(s)`. With the 16075 in the card changed to 16076 the same command prints the mismatch and exits 1,
verified (`sed 's/| 16075 |/| 16076 |/' docs/DATASET.md` saved as a copy and checked with the same exports, exit 1).
The tests cover each field hand-edited, a changed sentence list, a row without an export and an export without a row, an export whose
own files disagree, a seed at or above 10000, and a missing or damaged card, `info.json`, parquet, sidecar and K1 file, each ending in
FAIL and exit 1 with no traceback: verified (`env -u PYTHONPATH uv run pytest tests/test_check_dataset_card.py -q`, exit 0, 48 passed; two of them are for sentence lists keyed by export).

**Limits.** The exports live under `runs/`, which is not committed, so the check runs on this machine only; the tests build small exports of
their own. The license line in the card says none is granted and asks for your choice. Images exist for the human lift demos and, rendered later by the
simulator, for the place demos; the 798 copies have none.

## Failure and fix log (S1/A7c)

`docs/FIXLOG.md` lists what broke and what fixed it: symptom, evidence, cause, fix commit and the command that checks it again. It starts
with the seven FIX commits already in the history (S1/A2, A3, A2, P1 twice, O2 twice), then every later fix (F8 on), and gets a row whenever a fix is made.
`tools/check_fixlog.py` reads it against git: the commit must exist (`git cat-file -e`) and be in the history of HEAD, the evidence paths and
the re-check files must exist, and the fix commit must have changed a file the re-check names, so a fix with no test behind it shows up.

```
env -u PYTHONPATH uv run python tools/check_fixlog.py docs/FIXLOG.md
env -u PYTHONPATH uv run pytest tests/test_check_fixlog.py -q
```

**Result**, verified (`env -u PYTHONPATH uv run python tools/check_fixlog.py docs/FIXLOG.md`, exit 0): `PASS: 20 fix(es) checked`. With one hash changed
in a copy (`bf423ac` to `bf423ad`) it prints `no commit bf423ad` and exits 1, verified (`env -u PYTHONPATH uv run python tools/check_fixlog.py` on that copy, exit 1).
The tests cover a missing commit, a tree hash, a commit outside the history, a missing evidence path, a re-check naming a missing file or a file
the fix did not change, an empty cell, a repeated id, a path that climbs out of the repository, and a missing or malformed log, each a FAIL and exit 1
with no traceback: verified (`env -u PYTHONPATH uv run pytest tests/test_check_fixlog.py -q`, exit 0, 22 passed; one of them parses the committed log). The re-check commands of the seven rows were run on the non-slow tests:
verified (`env -u PYTHONPATH uv run pytest tests/test_policy_harness.py tests/test_sequential.py tests/test_progress_metrics.py tests/test_calibration.py tests/test_marker_tracking.py tests/test_browser_check.py tests/test_browser_parity.py tests/test_browser_compare.py -q -m "not slow"`, exit 0, 187 passed, 7 deselected, 1 xfailed).

**Limits.** The check cannot tell whether the cause written in a row is right, only that the commit, the paths and the re-check exist and are tied
together. The run folders under `runs/` are not committed, so the check runs on this machine only.

## Architecture diagram (S1/A3b)

`docs/ARCHITECTURE.md` draws one control step: the sentence, the camera image and the six joint positions go through the pipe to a LeRobot
policy (ACT or SmolVLA), which returns a chunk of actions, one joint-target step at a time; the simulator applies them and the checker reads
success from simulator state into a run folder. A second table names the blocks of ACT and SmolVLA (`ACTEncoder`, `ACTDecoder`, `vlm_with_expert`,
`state_proj`, `action_in_proj`, `action_out_proj`, `chunk_size`) from the pinned LeRobot 0.7.0 source, so the names are the real ones.
`tools/check_diagram.py` fails if a node cites a path that does not exist or a name that is not in its file, if one of nine required parts is
missing (sentence, image, state, policy, action chunk, joint targets, simulator, checker, run folder), or if an edge or node is left dangling.

```
env -u PYTHONPATH uv run python tools/check_diagram.py docs/ARCHITECTURE.md
env -u PYTHONPATH uv run pytest tests/test_check_diagram.py -q
```

**Result**, verified (`env -u PYTHONPATH uv run python tools/check_diagram.py docs/ARCHITECTURE.md`, exit 0): `PASS: 22 citation(s) matched`.
With `PipePolicy` changed to `PipePolicyX` in a copy it prints that the name does not occur in `src/rll/pipe_policy.py`: verified (`env -u PYTHONPATH uv run python tools/check_diagram.py <copy>`, exit 1). The tests cover a missing path, a missing name, a name that is only a prefix of a real one,
each required part removed in turn, an undeclared edge end, a node with no edge, a bad blocks row, a path that climbs out of the repository, and a missing or empty document:
verified (`env -u PYTHONPATH uv run pytest tests/test_check_diagram.py -q`, exit 0, 22 passed).

**Limits.** The block names are checked in `tools/lerobot_check/.venv`, which is not committed, so that table is checked only on a machine that ran `uv sync` there.
The check proves the cited names exist, not that the arrows describe the code correctly, and the Mermaid block was not rendered by a Mermaid tool here (none is installed),
so the drawing is unverified beyond the parse the checker does.

## Bars first (S1/A3)

`docs/BARS.md` says, before any trained policy is scored: the seed blocks (development v2 for every choice, held-out v2 once per final configuration),
the bars (nulls, at least 80 of 100 for a specialist, p95 latency at most 50 ms (95 of 100 calls are faster), a 20-point wording gap (a paraphrase is the same task worded differently) reported as a failure, the sequential test for "matches"),
the data-efficiency points, at most three parameter-study rows, the two held-out paraphrases and the held-out use rule. Several numbers are assumed, not measured, and the file says which.
`tools/check_bars_first.py` fails if a run folder that scored a trained policy is older than the first commit of that file, so the order is in git, not in a promise.

```
env -u PYTHONPATH uv run python tools/check_bars_first.py docs/BARS.md
env -u PYTHONPATH uv run pytest tests/test_check_bars_first.py -q
```

**Result**, verified (`env -u PYTHONPATH uv run python tools/check_bars_first.py docs/BARS.md`, exit 0): `PASS: bars committed 2026-12-09 13:41Z, 12 trained-policy scoring folder(s), none older` when first written on 2026-12-09.
The 2026-12-12 rerun passed with 43 trained-policy scoring folders, verified (`env -u PYTHONPATH uv run python tools/check_bars_first.py docs/BARS.md`, exit 0).
The tests cover a scored folder older than the bars, UTC comparison across time zones, a back-dated later edit, each of the six sections missing or empty, an uncommitted file, and malformed result files:
verified (`env -u PYTHONPATH uv run pytest tests/test_check_bars_first.py -q`, exit 0, 31 passed).

**Limits.** The bars were approved by Khoi's instruction to proceed on the recommended values, not after a line-by-line review. The folder's age is the stamp in its name, which a hand-made folder could fake.

## Place images and held-out wording: the ACT training sets (S1/A4 data)

The foundation's image renderer cannot draw the place target (its scene has no marker), so `rll.place_render` renders the stored place states with `PlaceEnv`
and the marker at each episode's stored target, in the foundation's images format. `rll.task_sentences label --hold-out N` keeps one paraphrase out of the labels.
Both are used for the two training sets named in `docs/BARS.md`.

```
env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.place_render runs/20261118T175645Z-place-demos/dataset
env -u PYTHONPATH uv run python -m rll.task_sentences label vendor/teleop-il/datasets/human_demos_100 --task lift --hold-out 2
env -u PYTHONPATH uv run python -m rll.task_sentences label runs/20261118T175645Z-place-demos/dataset --task place --hold-out 2
env -u PYTHONPATH uv run python -m rll.lerobot_export export <dataset> <tasks.json> --images <images folder>
env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_check/check_roundtrip.py runs/<stamp>-lerobot-export
```

**Result.** Place images: verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.place_render runs/20261118T175645Z-place-demos/dataset`, exit 0): 100 episodes, 20671 frames,
`runs/20261209T140601Z-place-images`, 62 s. The first frame, a middle frame and the last frame of episode 0 show the blue marker and the cube ending on it (looked at, not scored).
Sentences with the third paraphrase held out: verified (`env -u PYTHONPATH uv run python -m rll.task_sentences check runs/20261209T135318Z-task-sentences/tasks.json`, exit 0, lift: 52 and 48 episodes on the two kept sentences, none on the held-out one) and
`runs/20261209T140713Z-task-sentences` (place, exit 0). Exports read back by LeRobot's own loader: verified (`check_roundtrip.py runs/20261209T135325Z-lerobot-export`, exit 0, lift, 100 episodes, 16075 frames, images equal the source pixels) and
verified (`check_roundtrip.py runs/20261209T140721Z-lerobot-export`, exit 0, place, 100 episodes, 20671 frames). Tests: verified (`env -u PYTHONPATH uv run pytest tests/test_place_render.py tests/test_task_sentences_holdout.py -q`, exit 0).

**Limits.** `runs/20261209T135709Z-place-images` is an interrupted first render (9 of 100 episodes, no manifest) from a sandbox that rendered in software; it is unusable and kept, not deleted.
The place images show the marker and the cube, so the place policy can read the target from the picture; whether a trained policy does is what S1/A4 measures.

## ACT training bundle (S1/A4)

`notebooks/s1_a4_colab_act.ipynb` trains one LeRobot ACT model per task on the first n demos of the two exports (lift and place, 100 episodes each, images, one paraphrase held out),
for n = 100 first (the A4 core), then 50, 25 and 10 (the A4b curve of `docs/BARS.md`), 20000 steps at batch 8 each (assumed in the bars). It is resumable from Google Drive, pushes nothing to the Hub and needs no token.
`tools/colab_train.py` runs the trainer, `tools/train_summary.py` is the check on the returned folder. The inputs of the policy are named explicitly: the camera and the six joint positions.

```
env -u PYTHONPATH uv run python tools/train_summary.py runs/<returned folder>          # exit 0 only for 8 complete runs
env -u PYTHONPATH uv run python -m rll.policy_harness score --policy lerobot:runs/<returned folder>/lift_act_100-train/checkpoints/020000/pretrained_model --task lift
env -u PYTHONPATH uv run pytest tests/test_colab_train.py tests/test_train_summary.py -q
```

**What a local smoke run found** (8 training steps, batch 2, on this machine; the checkpoint is trained for far too few steps to do anything):
- Left to the dataset's features, ACT also took `observation.environment_state`, the cube's true pose, as an input, so it would have learned from information a camera policy does not have, and the harness (correctly) does not send it. The runner now names the inputs and `train_summary.py` fails a checkpoint whose inputs are not exactly the camera and the joint state.
- Scoring the first trained checkpoint exposed two faults in the S1/A2 server that the random-weight test checkpoint could not show (F10 in `docs/FIXLOG.md`): a print by LeRobot on the server's stdout broke the framing, and a checkpoint trained on a GPU refused to load on a CPU.

**Result.** Verified (`env -u PYTHONPATH uv run pytest tests/test_colab_train.py tests/test_train_summary.py -q`, exit 0, 69 passed). Verified (`env -u PYTHONPATH uv run python tools/train_summary.py <the 8-step smoke folder> --expect lift:10`, exit 0).
Verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy lerobot:<the 8-step checkpoint> --task lift --paraphrase 0 --scene standard`, exit 0): 0/100 (0.00-0.04), null checks pass (do-nothing 0/100, random 0/100); the policy's p50 latency was 2.5 ms and p95 12.0 ms on this CPU.
The bundle is `runs/20261209T144236Z-colab-act-bundle/a4_bundle.tar.gz` (261 MB, sha256 in its `run.json`). It replaces `runs/20261209T142741Z-colab-act-bundle`, whose runner still let ACT read the cube pose; that folder is kept, not used.

**To run it** (Khoi): upload `a4_bundle.tar.gz` to Google Drive as `MyDrive/s1_a4/a4_bundle.tar.gz`, open the notebook in Colab (free T4), run the cells in order and paste each cell's "PASTE BACK" lines. The core (cell 4) is about one hour at the measured 0.093 s per step; the whole matrix about four hours.

**Limits.** When the bundle was built nothing had trained on a T4; the T4 runs, their step time and memory, and their scores are in the sections below. The smaller-demo runs read the dataset's statistics (mean and standard deviation for normalisation) from all 100 demos, not from their own n demos, which gives them a small advantage the curve does not remove.
ACT does not read the sentence, so the held-out paraphrase only matters for SmolVLA (S1/A6). The local 8-step run says nothing about quality. The checkpoint's CPU latency is not the T4's.

### S1/A4 core: the first two ACT runs trained on a T4

Khoi ran cell 4 of the notebook on free Colab (a Tesla T4, 15360 MiB): ACT on the lift task and on the place task, 100 demos each, 20000 steps, batch 8, seed 0. The returned folders are merged in `runs/20261209T161110Z-colab-act-core` (from the two Drive zips, sha256 in the folder's `run.json`).

- Verified (`env -u PYTHONPATH uv run python tools/train_summary.py runs/20261209T161110Z-colab-act-core --expect lift:100,place:100`, exit 0): both runs completed 20000 steps; step time 0.101 s (lift) and 0.102 s (place), peak GPU memory 0.95 GB, final training loss 0.2310 (lift) and 0.1290 (place), each checkpoint holds only the camera and the joint state as inputs. Each run took about 34 minutes of training, about 1 hour for the cell.
- The T4 step time (0.10 s) matches the spike's 0.093 s at batch 8, so the whole eight-run matrix is about 4.5 hours, more than one free session.
- A training loss says nothing about whether the policy lifts or places the cube. That is scored in the next section, through the harness on development v2 seeds 40000-40099.

**What broke.** The result files said `steps_done` 800 and a loss of 2.381 and 2.246 for runs whose logs end at 20000/20000. LeRobot prints plain step numbers below 1000 and `step:19K`, `step:20K` above, and the parser only read plain digits (F11 in `docs/FIXLOG.md`, fix commit `ce8e132`). The 8-step local run never reached 1000. `train_summary.py` now takes steps and final loss from the trainer's own log and notes when the JSON disagrees; the notebook's live step lines never printed for the same reason. Verified (`env -u PYTHONPATH uv run pytest tests/test_colab_train.py tests/test_train_summary.py -q`, exit 0, 79 passed); putting the old pattern back makes two of the new tests fail.

**Limits.** The Colab bundle still holds the old runner and checker, so later runs from it have the same wrong JSON fields (the logs are right, and the local checker reads the logs); its cell 6 would reject them. The training loss is on the training demos only. Peak GPU memory is the number the trainer printed, not an independent measurement.

### S1/A4 core: how the two ACT policies score in the closed loop

Both checkpoints from the section above were scored on development v2 (seeds 40000-40099, 100 episodes, standard scene, paraphrase 0; ACT does not read the sentence), each with the do-nothing and random policies in the same run. Held-out v2 was not touched.

| Task | Policy | Success | 95% interval | Latency p50 / p95 (CPU) |
|---|---|---|---|---|
| lift | do-nothing | 0/100 | 0.00-0.04 | 0.00 / 0.00 ms |
| lift | random | 0/100 | 0.00-0.04 | 0.03 / 0.06 ms |
| lift | ACT, 100 demos, 20000 steps | 58/100 | 0.48-0.67 | 2.98 / 17.82 ms |
| place | do-nothing | 0/100 | 0.00-0.04 | 0.00 / 0.00 ms |
| place | random | 0/100 | 0.00-0.04 | 0.02 / 0.05 ms |
| place | ACT, 100 demos, 20000 steps | 52/100 | 0.42-0.62 | 2.45 / 15.39 ms |

Verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy lerobot:<run>/lift_act_100-train/checkpoints/020000/pretrained_model --task lift --paraphrase 0 --scene standard --seeds dev`, exit 0): folder `runs/20261209T162046Z-policy-harness`, null checks pass. The same command with `place` (exit 0): `runs/20261209T162151Z-policy-harness`, null checks pass.

**Against the bars** (`docs/BARS.md`, written before any trained score): the specialist bar is at least 80/100 (an assumed value); neither policy reaches it (58 and 52). The latency bar (p95 at most 50 ms) is met on this CPU; the policy's latency on the T4 or a robot computer is not measured. These are the starting points of the demo-count curve; they are one training seed each, so a 6-point gap between lift and place is inside the intervals.

**Limits.** Why the policies fail is not examined yet (no video or failed-seed analysis). One training seed per point. Place demos come from the scripted expert, lift demos from human webcam teleop with grasp assist, so the two tasks' scores do not measure the same kind of demonstrator.

### S1/A4c: executing 50 actions per prediction instead of 100

The checkpoints normally execute all 100 predicted actions before looking again. On tuning seeds 9300-9399, 50 did best of the
candidates declared in `docs/BARS.md`, which commits to scoring it once on development v2 and reporting it whatever the result.

| actions executed per prediction | lift success (95% interval) | place success (95% interval) |
|---|---|---|
| 100 (the checkpoint's own) | 58/100 (0.48-0.67) | 52/100 (0.42-0.62) |
| 50 | 62/100 (0.52-0.71) | 46/100 (0.37-0.56) |

Lift is up and place is down, and both pairs of intervals overlap: no clear gain. Neither reaches 80. Null checks pass,
verified (`cat runs/20261211T101411Z-policy-harness/table.txt runs/20261211T102344Z-policy-harness/table.txt`, exit 0).

### S1/A4b: ACT success against the number of demos (development v2)

Same scoring as above (development v2, seeds 40000-40099, standard scene, paraphrase 0), 20000 training steps each, one training seed. The lift 50, lift 25 and place 50 checkpoints come from `runs/20261209T180707Z-colab-act-small`, place 25 from `runs/20261210T123417Z-colab-act-place25`, and lift 10 and place 10 from a Kaggle run, `runs/20261210T185257Z-s1-a4-act-10`; `tools/train_summary.py` passes them (exit 0).

| Demos | lift success (95% interval) | place success (95% interval) |
|---|---|---|
| 100 | 58/100 (0.48-0.67) | 52/100 (0.42-0.62) |
| 50 | 39/100 (0.30-0.49) | 17/100 (0.11-0.26) |
| 25 | 36/100 (0.27-0.46) | 12/100 (0.07-0.20) |
| 10 | 15/100 (0.09-0.23) | 1/100 (0.00-0.05) |

Verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy lerobot:<checkpoint> --task <lift|place> --paraphrase 0 --scene standard --seeds dev`, exit 0, one run per row): `runs/20261209T183302Z-policy-harness` (lift 50), `runs/20261209T183415Z-policy-harness` (place 50), `runs/20261209T183340Z-policy-harness` (lift 25), `runs/20261210T124316Z-policy-harness` (place 25), `runs/20261210T212512Z-policy-harness` (lift 10), `runs/20261210T220541Z-policy-harness` (place 10); the null checks pass in each (do-nothing 0/100, random 0/100).

The eight trained points, with success recomputed from each run's failed seeds: verified (`env -u PYTHONPATH uv run python -m rll.demo_curve table runs/20261209T162046Z-policy-harness runs/20261209T162151Z-policy-harness runs/20261209T183302Z-policy-harness runs/20261209T183415Z-policy-harness runs/20261209T183340Z-policy-harness runs/20261210T124316Z-policy-harness runs/20261210T212512Z-policy-harness runs/20261210T220541Z-policy-harness`, exit 0).

- Success rises with demos on both tasks. Lift 50 and lift 25 overlap (39 against 36); place falls from 52 to 17 between 100 and 50 demos, a drop the intervals do not cover. Place 50 and place 25 overlap (17 against 12). From 25 to 10 demos both fall to intervals that do not overlap the 25-demo ones (lift 36 to 15, place 12 to 1). With one training seed per point the curve's shape between the points is not established.
- The latency columns of these three runs (p95 about 59 ms) were measured with five scoring runs sharing the 12 CPU cores (load average above 50), so they are not comparable with the 17.8 and 15.4 ms of the 100-demo runs above. As measured they are above the 50 ms bar (bar 4 of `docs/BARS.md`); a time taken under that load does not show what the policy needs on an idle machine. The lift 10 run also had other jobs on the machine (its load was not recorded) and has a p95 of 55.58 ms.

**What the failures look like** (a first look at four failed seeds per task from the 100-demo policies, clips in `runs/20261209T181419Z-policy-harness/videos` for lift seeds 40001-40004 and `runs/20261209T181927Z-policy-harness/videos` for place seeds 40000, 40001, 40004, 40006; the label of each clip is the simulator's flag, all four are failures at the 300-step limit in each task):
- Lift: the arm reaches the cube and hovers over it or nudges it, and does not close on it and lift it.
- Place: in three of the four clips the policy grasps the cube and carries it to the marker's edge or onto it and the episode still ends as a failure; in one it never grasps the cube. Why the carried cube does not count (position, tilt, or not set down) is not measured; the simulator's rule decides it.
- Four clips per task say what some failures look like, not how often each kind happens.

### S1/A6 prep: SmolVLA data, runner, server and the Kaggle bundle

Everything needed to fine-tune SmolVLA on both tasks, except the training itself, which Khoi runs on a free Kaggle GPU (at the time of writing nothing had trained; the first result is in the next section).

- **One dataset for both tasks.** Verified (`env -u PYTHONPATH uv run --project tools/lerobot_check python tools/merge_exports.py check runs/20261209T191224Z-lerobot-merge`, exit 0): 200 episodes and 36746 frames, lift first (0-99) and place (100-199), each episode keeping its sentence, each task's held-out paraphrase unused; it compares with the two source exports, and a swapped sentence makes a test fail (`tests/test_merge_exports.py`, 28 passed).
- **Runner and checker.** `tools/kaggle_smolvla.py` runs four named configurations (`lora_100`, `lora_25`, `frozen_100`, `full_100` at batch 2) and `tools/smolvla_summary.py` checks the result: steps from the log, no cube pose among the inputs, the camera renamed policy to camera1, adapter or weights present. Verified (`env -u PYTHONPATH uv run pytest tests/test_kaggle_smolvla.py tests/test_smolvla_summary.py -q`, exit 0, 113 passed). A real 100-step run on this machine's GPU through both (`kaggle_smolvla.py run --name lora_25 --steps 100 --batch-size 2`, exit 0; `smolvla_summary.py`, exit 0): 742,656 of 450,788,832 parameters learnable with LoRA rank 16, 1.44 GB, 1.8 s per step at batch 2 on the GTX 1650. The T4 numbers for batch 8 are still the spike's (3.197 s, 3.10 GB).
- **The server loads what training saves** (F12 in `docs/FIXLOG.md`, fix commit `00ca46f`): the LoRA adapter on its base model (unmerged), the camera found through the saved rename map, and `--device cpu|cuda` with cpu as the default, so `lerobot:DIR` keeps meaning CPU and `lerobot-cuda:DIR` runs on the GPU. Verified (`env -u PYTHONPATH uv run pytest tests/test_policy_server_hygiene.py tests/test_policy_harness.py tests/test_pipe_policy.py -q`, exit 0, 84 passed; the slow file `tests/test_lerobot_policy_server.py` with `RLL_SMOLVLA_ADAPTER` set to a real adapter, exit 0, 9 passed in 899 s). SmolVLA draws fresh random noise for every 50-action chunk, so two calls on the same input differ unless torch is seeded before each; with the seed set the two calls were identical (max difference 0.0), and merging the adapter changed actions of size 1.6 by 0.001.
- **Scoring SmolVLA needs the GPU.** One 50-action chunk took 23.5 s on this CPU (a 100-episode cell would take about 4 hours). Verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy lerobot-cuda:<adapter> --task lift --paraphrase 0 --scene standard --seeds dev`, exit 0): one full 100-episode cell on the GTX 1650 took 1837 s (31 minutes; the CPU was shared with the slow tests), the null checks pass (0/100 and 0/100) and the 2-step adapter scores 0/100, which says nothing about SmolVLA's quality, only that the path works end to end. Latency p50 12.4 ms, p95 52.7 ms (300 calls per episode, one in 50 runs the model, so the percentiles do not show the 50-action chunk time).
- **The upload bundle** is `runs/20261209T202130Z-kaggle-smolvla-bundle/s1_a6_bundle.zip` (270 MB, sha256 in its `run.json`): the merged dataset, `merge.json` and the three tools. Verified (`diff -r` of the unzipped dataset against `runs/20261209T191224Z-lerobot-merge/dataset`, exit 0; the five files the notebook looks for are present; the bundled `kaggle_smolvla.py plan` runs). The notebook is `notebooks/s1_a6_kaggle_smolvla.ipynb`: one named run per Kaggle version.

**Limits** (at the time of writing, before any training run; see the next section for the first result). No SmolVLA run had trained on the data and the Kaggle notebook had not run. The server change got no independent review (the second reviewer was not available); the checks above and a deliberate break of the code (7 tests failed) are the evidence. The two slow adapter tests need a real adapter checkpoint, supplied through `RLL_SMOLVLA_ADAPTER`; the repo does not hold one.

### S1/A6 first result: SmolVLA with LoRA scores near zero

The first of the four planned configurations to train was `lora_100` (LoRA rank 16, 100 demos per task, both tasks in one model, 2000 steps at batch 8 on a free Kaggle T4). Verified (`env -u PYTHONPATH uv run python tools/smolvla_summary.py runs/20261209T211717Z-s1-a6-lora_100 --expect lora_100`, exit 0): 2000 steps, 3.25 s per step, 3.10 GB, final loss 0.347.

| Policy (same demos: 100 per task) | lift success (95% interval) | place success (95% interval) |
|---|---|---|
| ACT, one model per task | 58/100 (0.48-0.67) | 52/100 (0.42-0.62) |
| SmolVLA `lora_100` | 1/100 (0.00-0.05) | 0/100 (0.00-0.04) |

Verified (`env -u PYTHONPATH uv run python -m rll.policy_harness score --policy do-nothing --policy random --policy lerobot-cuda:<adapter> --seeds dev`, exit 0): folder `runs/20261209T235625Z-policy-harness`, standard scene, paraphrase 0; the null checks pass on both tasks.

**This is not a verdict on SmolVLA.** It has not learned its demonstrations. The check below was run before any more training.
This score was recorded before `2a67239`, so SmolVLA's noise was unseeded (see [Policy harness](#policy-harness-s1a2)).

**Training-frame check.** 50 frames per task from the training data, the model loaded as for scoring, each predicted chunk (up to 50 actions) compared with the recorded actions. Mean absolute error over the six joints; "hold" is predicting that the arm stays where it is.

| Model (on its own task) | error | hold | error with another episode's picture |
|---|---|---|---|
| SmolVLA `lora_100`, lift | 0.186 | 0.192 | 0.196 |
| SmolVLA `lora_100`, place | 0.201 | 0.223 | 0.208 |
| ACT lift 100 | 0.065 | 0.192 | 0.236 |
| ACT place 100 | 0.030 | 0.223 | 0.114 |

Verified (`env -u PYTHONPATH uv run --project tools/lerobot_check python tools/frame_check.py --dataset <merged dataset> --checkpoint smolvla=<adapter> --checkpoint act-lift=<ACT lift 100> --checkpoint act-place=<ACT place 100> --device cuda`, exit 0): folder `runs/20261210T134131Z-frame-check`. SmolVLA is barely better than holding still and barely changes when the picture is wrong; giving it the other task's sentence changes little too.
As a share of holding still, its error is 0.97 (lift) and 0.90 (place), against 0.34 and 0.13 for the ACT models on their own tasks: verified (`cat runs/20261210T134131Z-frame-check/table.txt`, exit 0).

**Added 2026-12-10** (claim (`docs/BARS.md`)): before a new SmolVLA checkpoint is scored as final, that ratio must be below 0.5 on both lift and place, and the project is capped at 20 free GPU hours (free Colab and Kaggle, no paid compute).

**The checkpoint loads correctly.** Verified (`env -u PYTHONPATH uv run --project tools/lerobot_check python scripts/smolvla_loss_check.py <merged dataset> <adapter>`, exit 0): on 160 training frames the training loss is 0.321 with the adapter and 1.051 with it switched off; the training log ends at 0.347. So the simulator and the loading are not the cause.

**Leading explanation, not proven: far too little training.** 2000 steps at batch 8 is 16,000 samples, under half of one pass, and the learning rate had decayed to its floor by the end (the schedule was scaled to 2000 steps), so the flat loss does not mean learning had finished. LeRobot's [SmolVLA guide](https://huggingface.co/docs/lerobot/smolvla) fine-tunes for 20,000 steps at batch 64. A second candidate is that this LoRA setting changes only the action expert and the state and action projections, not the part that reads the picture. The other three configurations were on hold at that point.

**Added 2026-12-11:** a second configuration, `frozen_100`, has finished training. On the training-frame check its error is 0.62
(lift) and 0.28 (place) of holding still, so the below-0.5 bar is missed on lift:
verified (`cat runs/20261211T091345Z-frame-check/table.txt`, exit 0). A simulator score on the development seeds, not a final one because lift misses
the bar: lift 28/100, place 4/100, null checks pass, verified (`cat runs/20261211T100756Z-policy-harness/table.txt`, exit 0).

## Policy comparison table (S1/A7)

Every ACT and SmolVLA policy scored on the lift and place tasks (the sorting scores are in the section after the policy videos), with the do-nothing and random policies of the same run, one row per harness cell:
development v2 seeds 40000-40099, standard scene, one sentence per task, one training seed per checkpoint. Held-out seeds are not
in it. `tools/compare_table.py` builds the block from each run's `result.json`, recomputes success from the failed seeds, and fails
if the block below differs.

<!-- compare-table -->
| Policy | Task | Sentence | Success | p50 ms | p95 ms | Harness run |
|---|---|---|---:|---:|---:|---|
| do-nothing | lift | Pick up the green cube and lift it. | 0/100 | 0.00 | 0.00 | 20261209T162046Z-policy-harness |
| random | lift | Pick up the green cube and lift it. | 0/100 | 0.03 | 0.06 | 20261209T162046Z-policy-harness |
| lerobot:runs/20261209T161110Z-colab-act-core/lift_act_100-train/checkpoints/020000/pretrained_model | lift | Pick up the green cube and lift it. | 58/100 | 2.98 | 17.82 | 20261209T162046Z-policy-harness |
| do-nothing | place | Put the green cube on the blue marker. | 0/100 | 0.00 | 0.00 | 20261209T162151Z-policy-harness |
| random | place | Put the green cube on the blue marker. | 0/100 | 0.02 | 0.05 | 20261209T162151Z-policy-harness |
| lerobot:runs/20261209T161110Z-colab-act-core/place_act_100-train/checkpoints/020000/pretrained_model | place | Put the green cube on the blue marker. | 52/100 | 2.45 | 15.39 | 20261209T162151Z-policy-harness |
| do-nothing | lift | Pick up the green cube and lift it. | 0/100 | 0.00 | 0.00 | 20261209T183302Z-policy-harness |
| random | lift | Pick up the green cube and lift it. | 0/100 | 0.05 | 0.09 | 20261209T183302Z-policy-harness |
| lerobot:runs/20261209T180707Z-colab-act-small/lift_act_50-train/checkpoints/020000/pretrained_model | lift | Pick up the green cube and lift it. | 39/100 | 26.34 | 59.99 | 20261209T183302Z-policy-harness |
| do-nothing | place | Put the green cube on the blue marker. | 0/100 | 0.00 | 0.00 | 20261209T183415Z-policy-harness |
| random | place | Put the green cube on the blue marker. | 0/100 | 0.05 | 0.09 | 20261209T183415Z-policy-harness |
| lerobot:runs/20261209T180707Z-colab-act-small/place_act_50-train/checkpoints/020000/pretrained_model | place | Put the green cube on the blue marker. | 17/100 | 24.29 | 58.49 | 20261209T183415Z-policy-harness |
| do-nothing | lift | Pick up the green cube and lift it. | 0/100 | 0.00 | 0.00 | 20261209T183340Z-policy-harness |
| random | lift | Pick up the green cube and lift it. | 0/100 | 0.05 | 0.09 | 20261209T183340Z-policy-harness |
| lerobot:runs/20261209T180707Z-colab-act-small/lift_act_25-train/checkpoints/020000/pretrained_model | lift | Pick up the green cube and lift it. | 36/100 | 25.86 | 59.99 | 20261209T183340Z-policy-harness |
| do-nothing | place | Put the green cube on the blue marker. | 0/100 | 0.00 | 0.00 | 20261210T124316Z-policy-harness |
| random | place | Put the green cube on the blue marker. | 0/100 | 0.02 | 0.03 | 20261210T124316Z-policy-harness |
| lerobot:runs/20261210T123417Z-colab-act-place25/place_act_25-train/checkpoints/020000/pretrained_model | place | Put the green cube on the blue marker. | 12/100 | 1.88 | 3.14 | 20261210T124316Z-policy-harness |
| do-nothing | lift | Pick up the green cube and lift it. | 0/100 | 0.00 | 0.00 | 20261210T212512Z-policy-harness |
| random | lift | Pick up the green cube and lift it. | 0/100 | 0.04 | 0.10 | 20261210T212512Z-policy-harness |
| lerobot:runs/20261210T185257Z-s1-a4-act-10/lift_act_10-train/checkpoints/020000/pretrained_model | lift | Pick up the green cube and lift it. | 15/100 | 14.72 | 55.58 | 20261210T212512Z-policy-harness |
| do-nothing | place | Put the green cube on the blue marker. | 0/100 | 0.00 | 0.00 | 20261210T220541Z-policy-harness |
| random | place | Put the green cube on the blue marker. | 0/100 | 0.04 | 0.09 | 20261210T220541Z-policy-harness |
| lerobot:runs/20261210T185257Z-s1-a4-act-10/place_act_10-train/checkpoints/020000/pretrained_model | place | Put the green cube on the blue marker. | 1/100 | 4.19 | 15.20 | 20261210T220541Z-policy-harness |
| do-nothing | lift | Pick up the green cube and lift it. | 0/100 | 0.00 | 0.00 | 20261209T235625Z-policy-harness |
| do-nothing | place | Put the green cube on the blue marker. | 0/100 | 0.00 | 0.00 | 20261209T235625Z-policy-harness |
| random | lift | Pick up the green cube and lift it. | 0/100 | 0.02 | 0.02 | 20261209T235625Z-policy-harness |
| random | place | Put the green cube on the blue marker. | 0/100 | 0.02 | 0.02 | 20261209T235625Z-policy-harness |
| lerobot-cuda:runs/20261209T211717Z-s1-a6-lora_100/lora_100-train/checkpoints/002000/pretrained_model | lift | Pick up the green cube and lift it. | 1/100 | 5.74 | 9.08 | 20261209T235625Z-policy-harness |
| lerobot-cuda:runs/20261209T211717Z-s1-a6-lora_100/lora_100-train/checkpoints/002000/pretrained_model | place | Put the green cube on the blue marker. | 0/100 | 6.80 | 9.67 | 20261209T235625Z-policy-harness |
<!-- /compare-table -->

Verified (`env -u PYTHONPATH uv run python tools/compare_table.py --diff README.md runs/20261209T162046Z-policy-harness runs/20261209T162151Z-policy-harness runs/20261209T183302Z-policy-harness runs/20261209T183415Z-policy-harness runs/20261209T183340Z-policy-harness runs/20261210T124316Z-policy-harness runs/20261210T212512Z-policy-harness runs/20261210T220541Z-policy-harness runs/20261209T235625Z-policy-harness`, exit 0).

**Read the latency columns with care.** They time one call to the policy per control step, and the model itself runs once per chunk
(every 100th call for these ACT checkpoints, every 50th for SmolVLA), so the percentiles do not show the time of the model's own pass.
The `lerobot:` rows ran on the CPU and the `lerobot-cuda:` rows on the GTX 1650, so those two are different hardware. The
lift 50, lift 25, place 50 and lift 10 runs shared the CPU with other jobs (see [Demo curve](#s1a4b-act-success-against-the-number-of-demos-development-v2)),
so their times do not compare with the other rows. As measured, those four rows have a p95 above 50 ms and are therefore above bar 4
of `docs/BARS.md`. The SmolVLA run was scored before its noise was seeded. The run folders and checkpoints
are under `runs/`, which is not committed, so the command works only on the machine that made them.

## Policy videos (S1/A7b)

Four clips of the ACT policies trained on 100 demos, one success and one failure per task. The label of each clip is the success flag
that the harness read from simulator state for that policy, task and development v2 seed. They are rendered from a viewing camera,
not from the 96 by 128 image the policy sees. Four chosen clips show what a success and a failure look like, not how often each happens.

| Task | Seed | Result | Clip |
|---|---|---|---|
| lift | 40000 | success | [lift_seed40000_success.mp4](docs/media/lift_seed40000_success.mp4) |
| lift | 40001 | failure | [lift_seed40001_failure.mp4](docs/media/lift_seed40001_failure.mp4) |
| place | 40002 | success | [place_seed40002_success.mp4](docs/media/place_seed40002_success.mp4) |
| place | 40000 | failure | [place_seed40000_failure.mp4](docs/media/place_seed40000_failure.mp4) |

Verified (`env -u PYTHONPATH uv run python tools/check_videos.py docs/media/manifest-lift.json`, exit 0) and
verified (`env -u PYTHONPATH uv run python tools/check_videos.py docs/media/manifest-place.json`, exit 0). The clips are copies from
`runs/20261210T145844Z-policy-video`, and so are the manifests except that their paths are rewritten relative to this repository.
**The check needs the run folders:** each manifest names its harness run under `runs/`, which is not committed, so without that folder
it prints FAIL and exits 1.

## Sorting scene (S1)

A second workcell for a task that needs the sentence: **"Put the green cube in the left / middle / right tray."** The green cube
starts in a source tray with four other objects (red cube, yellow cylinder, orange cup, blue block) that are there to be ignored.
**The first trained policy on this scene, ACT on the left tray, missed the go-on mark; a later ACT run on the right tray, with a mix of scripted and human demonstrations, scored 42 of 100 on the development seeds, above the go-on mark and below the working mark** (both below). The rest is the scene, the scripted expert and the demos.

- **Cameras:** a front and a wrist camera, 240 by 320 each ([sort_scene.py](src/rll/sort_scene.py)).
- **Success**, from simulator state: the cube inside the named tray, at rest and not touching the robot, for 1 s; 400 steps
  (20 s) at most.
- **Variation:** object positions change with the seed. The green cube always starts at the same angle; the other objects turn.
- **Pass marks** for policies were written in [docs/BARS.md](docs/BARS.md) before any policy was trained on this scene.

| Development seeds 60000-60099, per tray | left | middle | right |
|---|---:|---:|---:|
| Scripted expert (reads the cube's true pose) | 92/100 | 92/100 | 92/100 |

verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_expert check --seeds dev --min 90`, exit 0). On the tuning
seeds 9900-9999 the expert gets 96/100 on each tray,
verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_expert check --seeds tune --min 90`, exit 0). Do-nothing and
random policies get 0/100 and 0/100 on the development seeds, each with the tray the seed picks,
verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_null_checks.py`, exit 0).

**Demos:** 300 successful expert episodes, 100 per tray, 86659 frames in the LeRobot export,
verified (`env -u PYTHONPATH uv run python -m rll.task_sentences check runs/20261211T134605Z-sort-demos/tasks.json`, exit 0) and
verified (`cat runs/20261211T134612Z-lerobot-export/dataset/meta/info.json`, exit 0). Only successful episodes are kept, and
`runs/` is not committed.

**First trained policy: ACT on the left tray only (a pipeline check, no language claim).** Trained on the 100 left-tray demos, 20000 steps,
batch 8, on the laptop GTX 1650 in 2.5 h, claim (`runs/20261211T160047Z-sort-act-left/sort-left_act_100.json`, exit 0). Offline it passes the
learning mark: error over the hold-still baseline is 0.082 on the left tray (limit 0.5),
verified (`env -u PYTHONPATH -u VIRTUAL_ENV uv run --offline --project tools/lerobot_check python tools/frame_check.py --dataset runs/20261211T134612Z-lerobot-export/dataset --checkpoint act=runs/20261211T160047Z-sort-act-left/sort-left_act_100-train/checkpoints/020000/pretrained_model --device cuda --trays left`, exit 0).
In closed loop on development seeds 60000-60099 it **sorts 13/100 (95% interval 0.08-0.21), below the go-on mark of 30/100**; the cube ended in
no tray in 87 episodes, and do-nothing and random get 0/100 and 0/100 on the same seeds,
verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run --offline python -m rll.sort_harness score --policy lerobot-cuda:runs/20261211T160047Z-sort-act-left/sort-left_act_100-train/checkpoints/020000/pretrained_model --tray left --seeds dev --video 60000,60001`, exit 0; folder `runs/20261211T184226Z-sort-harness`).
In the recorded video of seed 60000 the arm reaches the cube, then returns upright and the cube stays on the table, claim (source: `runs/20261211T184226Z-sort-harness/videos/left_seed60000.mp4`). None of the tested alternatives matched the as-trained score in these trials
on tuning seeds 9900-9919 (left tray, trials that cannot pass): 4/20 as trained (100 actions), 1/20 with 20, 0/20 with 5,
and 1/20 with temporal ensembling, claim (source: `result.json` in `runs/20261211T184733Z-sort-harness`, `runs/20261211T184937Z-sort-harness`, `runs/20261211T185207Z-sort-harness` and `runs/20261211T185742Z-sort-harness`).
The cause is not yet known.

**SmolVLA memorize test.** Both runs missed the closed-loop bar on six training demonstrations (two per tray), claim (source: the closed-loop results in the table and `docs/BARS.md`).
The selected episodes were 0, 1, 100, 101, 200 and 201, claim (source: `runs/20261211T202505Z-frame-check/result.json` and `runs/20261212T012523Z-frame-check/result.json`).
The bar requires a final loss below 20% of the loss at step 100, a frame check below 0.2 on each tray, and 5 of the 6 starts sorted in closed loop, claim (source: `docs/BARS.md`). Both training runs used batch 8, logged a peak of 2.9 GB and exited 0, claim (source: `sort_memorize_2.json` in both training folders below). The laptop GPU was a GTX 1650 with 4 GB, claim (source: `docs/research/DECISIONS-from-teleop-il.md`).

| run | steps, learning rate | loss at step 100 to last | frame check left / middle / right (limit 0.2) | closed loop on the 6 starts | Sources |
|---|---|---|---|---|---|
| `runs/20261211T190500Z-sort-memorize-train` | 1000, decaying | 0.427 to 0.064 | 0.168 / 0.180 / 0.174 | 0/6 | claim (source: `sort_memorize_2.log` in the training folder, `runs/20261211T202505Z-frame-check/table.txt`, `runs/20261211T202820Z-sort-harness/result.json`, `runs/20261211T202907Z-sort-harness/result.json`, `runs/20261211T202957Z-sort-harness/result.json`) |
| `runs/20261211T203332Z-sort-memorize-train-3000-constlr` | 3000, constant 1e-4 | 0.450 to 0.070 | 0.144 / 0.133 / 0.136 | 0/6 | claim (source: `sort_memorize_2.log` in the training folder, `runs/20261212T012523Z-frame-check/table.txt`, `runs/20261212T012739Z-sort-harness/result.json`, `runs/20261212T012818Z-sort-harness/result.json`, `runs/20261212T012857Z-sort-harness/result.json`) |

Both runs met the loss and frame-check bars and missed the closed-loop bar, claim (source: `docs/BARS.md` and the table sources). The handoff records that full SmolVLA training was held back after the memorize test missed the bar, claim (source: `docs/research/handoff-20261212.md`).
The first run's training summary was checked, verified (`env -u PYTHONPATH -u VIRTUAL_ENV uv run --offline --project tools/lerobot_check python tools/smolvla_summary.py runs/20261211T190500Z-sort-memorize-train --expect sort_memorize_2 --data runs/20261211T134612Z-lerobot-export/dataset`, exit 0). The second run's recipe and losses come from its trainer log in the table.
Each frame-check result records its exact command, claim (source: `runs/20261211T202505Z-frame-check/result.json` and `runs/20261212T012523Z-frame-check/result.json`).
The closed-loop diagnoses used demonstration seeds 9400 and 9401 (left), 9507 and 9508 (middle), and 9611 and 9612 (right). Every episode ended in no tray and the null checks passed, claim (source: the harness `result.json` files in the table, which also record the exact commands).

Checks on the input and the rollout:
- **The feed.** For seed 9400 only, the harness's render of the first frame has the same sentence and joints as the stored frame, its pixels differ by at most 1 of 255, and the first 20 actions predicted from that frame differ by 0.0008 between the two, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/feed_render_first.py --seed 9400 --tray left --out runs/20261211T204500Z-feed-check/first9400.npz`, exit 0, then `env -u PYTHONPATH -u VIRTUAL_ENV uv run --offline --project tools/lerobot_check python scripts/feed_compare.py --checkpoint runs/20261211T203332Z-sort-memorize-train-3000-constlr/sort_memorize_2-train/checkpoints/003000/pretrained_model --dataset runs/20261211T134612Z-lerobot-export/dataset --episode 0 --rendered runs/20261211T204500Z-feed-check/first9400.npz`, exit 0).
- **The stored actions.** Replayed in the simulator, the stored actions of episodes 0, 100 and 200 sort the cube, as float64 and as float32, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/replay_stored_actions.py --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200`, exit 0).
- **Precision of a single chunk.** Started from the stored demonstration state at step 100, the policy's own 50 actions lift the cube in all three episodes: cube height at the end of the block 0.097, 0.085 and 0.117 m against 0.112, 0.107 and 0.109 m in the demonstrations, with a mean action error of 0.04 to 0.05 rad, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/chunk_from_demo_state.py --checkpoint runs/20261211T203332Z-sort-memorize-train-3000-constlr/sort_memorize_2-train/checkpoints/003000/pretrained_model --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200 --block 50`, exit 0; output in `runs/20261212T013500Z-chunk-from-demo-state/output.txt`).
- **Other starts from a stored state.** Starting at step 50, the joints end up to 0.51 rad from the demonstration (0.12, 0.51 and 0.08 rad in the three episodes), and the cube heights are 0.027, 0.027 and 0.033 m against 0.023 m, claim (source: `runs/20261212T013500Z-chunk-from-demo-state/output.txt`). The left-tray episode also shows a later gap, claim (source: `runs/20261212T013500Z-chunk-from-demo-state/output.txt`). This check covers three episodes and one checkpoint, with a fresh reset to the stored state for each block, claim (source: `runs/20261212T013500Z-chunk-from-demo-state/output.txt` and `scripts/chunk_from_demo_state.py`).
- **Pauses in the stored demonstrations.** The working idea was that a fixed-step descent might make the phase hard to tell from images, claim (source: `docs/research/handoff-20261212.md`). The longest stretches of joint movement below the threshold last 33, 31 and 33 steps (steps 12 to 44, 14 to 44, and 12 to 44), and the command change used as a descent proxy is at step 45 in all three, verified (`env -u PYTHONPATH uv run python scripts/early_trace.py --part a --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200 --steps 100`, exit 0). The earlier check counted only the overlap of low joint movement and a command change, a run of one step, claim (source: `scripts/early_trace.py` and the README changes in `3489073` and `2415b02`, recorded in `docs/research/review-night-20261212.md`). From reset, the 3000-step checkpoint first exceeded a 0.1 rad joint gap at steps 8, 1 and 2 for seeds 9400, 9507 and 9611, and the gaps at step 44 were 0.169, 0.171 and 0.024 rad, claim (source: `runs/20261212T095155Z-early-trace/output.txt`). The hand first went below 0.10 m at steps 44, 17 and 51 for the policy and at 54, 9 and 54 for the stored expert, claim (source: `runs/20261212T095155Z-early-trace/output.txt`, `scripts/early_trace_expert_z.py` and `runs/20261211T134605Z-sort-demos`). At step 99 the policy commands were 1.287, 0.641 and 1.276, short of the expert's closed command of -0.175, and its hand heights were 0.065, 0.053 and 0.087 m (the expert's grasp target is 0.025 m), claim (source: `runs/20261212T095155Z-early-trace/trace.csv`, the stored demonstrations and `src/rll/sort_expert.py`). The policy trace used three training episodes and one checkpoint, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/early_trace.py --part b --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200 --steps 100 --checkpoint runs/20261211T203332Z-sort-memorize-train-3000-constlr/sort_memorize_2-train/checkpoints/003000/pretrained_model`, exit 0). What the camera shows during the pause and what causes the joint drift remain open. The decaying-rate run ended at 0.064 and the longer constant-rate run at 0.070, claim (source: `sort_memorize_2.log` in `runs/20261211T190500Z-sort-memorize-train` and `runs/20261211T203332Z-sort-memorize-train-3000-constlr`).
- **A reactive scripted expert, and webcam demonstrations by hand.** In the old demonstrations, 300 of 300 episodes have a run of more than 5 steps where the joints move less than 0.002 rad in the first 100 steps, verified (`env -u PYTHONPATH uv run python scripts/early_trace.py --part a --demos runs/20261211T134605Z-sort-demos --episodes all --steps 100`, exit 0). The reactive expert moves toward the hover point in bounded steps and uses measurements or fallback step limits to change phases, claim (source: `src/rll/sort_expert.py`). On 80 tuning seeds separate from those used to tune it, it sorted 79, with do-nothing and random both at 0 and a median of 161 steps, claim (source: `runs/20261212T111707Z-sort-expert-reactive-check/result.json`). One episode ran the full 400 steps without sorting, and two had a 19-step still stretch, verified (`memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_expert_reactive_check.py`, exit 1, folder `runs/20261212T111707Z-sort-expert-reactive-check`). The still-stretch rule caused the exit 1, claim (source: that result and `scripts/sort_expert_reactive_check.py`). The old demonstration manifest has a median of 288 stored steps, claim (source: `runs/20261211T134605Z-sort-demos/dataset/manifest.json`). The trials on the seeds used for tuning scored 16 and then 20 of 20, claim (source: `runs/20261212T111004Z-sort-expert-reactive/run.json` and `runs/20261212T111319Z-sort-expert-reactive/run.json`). Re-recorded as 300 demonstrations, verified (`memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_demos --per-tray 100 --reactive`, exit 0; folder `runs/20261212T112334Z-sort-demos`); four of the 300 still break the still-stretch rule, verified (`env -u PYTHONPATH uv run python scripts/early_trace.py --part a --demos runs/20261212T112334Z-sort-demos --episodes all --steps 100`, exit 0). The right-tray ACT run excluded the two right-tray violations, claim (source: `runs/20261212T130452Z-sort-act-right/started.txt` and `runs/20261212T112832Z-lerobot-export/dataset/meta/rll_episodes.json`).
- **Human demonstrations with the webcam.** The recorder (`python -m rll.sort_teleop record`) tracks the hand with the webcam, drives the arm with it, and keeps an attempt only if the cube ends inside the tray, at rest and free of the robot (read from the simulator), claim (source: `src/rll/sort_teleop.py`). The left-tray practice attempts kept none, claim (source: the owner's account in the README change `7abe59ec`, also noted in `docs/research/review-night-20261212.md`). With the right tray, a 1280x960 picture, a hand-movement gain of 1.5 and 40 seconds per attempt, 9 of 19 attempts were kept (`env -u PYTHONPATH uv run python -m rll.sort_teleop record --attempt-secs 40 --tray right --camera-size 1280x960 --gain-scale 1.5 --episodes 22`, printed `kept 9 of 19`), claim (source: the owner's terminal record in the README change `7abe59ec` and `runs/20261212T110247Z-sort-teleop/dataset/manifest.json`). All 9 replay in the simulator and end in the tray, verified (`memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_replay_check runs/20261212T110247Z-sort-teleop/dataset`, exit 0, `replayed 9 of 9`, folder `runs/20261212T111324Z-sort-replay-check`). The flagged episode contains a loss-of-tracking record, claim (source: `runs/20261212T110247Z-sort-teleop/dataset/manifest.json` and the flagged episode archive). The assist closes the gripper inside the grasp zone after a close request, and the recorder stores whether it fired, claim (source: `src/rll/sort_teleop.py`).
- **Memorize test on the reactive demonstrations.** The third test used six reactive demonstrations (two per tray, seeds 9400-9405), with the same recipe (1000 steps, batch 8, seed 0), claim (source: `runs/20261212T112022Z-sort-demos/tasks.json` and `runs/20261212T113513Z-sort-memorize-reactive-train/console.log`). The six had no long still stretch, claim (source: the saved-demo check recorded in `docs/research/review-night-20261212.md` and the arrays in `runs/20261212T112022Z-sort-demos`). Training loss went from 0.512 at step 100 to 0.060 at step 1000, a ratio of 0.117 (bar: below 0.20), claim (source: `runs/20261212T113513Z-sort-memorize-reactive-train/console.log` and `docs/BARS.md`). In the closed-loop diagnosis on the demonstration seeds, the new checkpoint scored 0 of 6 both with the whole 50-action chunk and with 10 actions per prediction, with every episode ending in no tray and all null checks passing, claim (source: `runs/20261212T125819Z-sort-harness/result.json`, `runs/20261212T125908Z-sort-harness/result.json`, `runs/20261212T125952Z-sort-harness/result.json`, `runs/20261212T130131Z-sort-harness/result.json`, `runs/20261212T130311Z-sort-harness/result.json`, `runs/20261212T130451Z-sort-harness/result.json`). The checkpoint missed the closed-loop bar at both chunk lengths, claim (source: those results and `docs/BARS.md`). The frame check for this checkpoint has not been run.
- **Where the reactive checkpoint is least accurate.** Started from the demonstration state every 10 steps up to step 90 (left-tray demo seed 9400 and right-tray demo seed 9404), the policy's own chunk differs from the stored actions by a mean 0.078 to 0.100 rad for blocks starting at step 0 and 10 (joints 0.156 to 0.368 rad off after 10 steps), by 0.025 to 0.057 rad for most blocks starting at steps 20 to 90, with larger values at left step 90 (0.074), right step 50 (0.077) and right step 60 (0.281 rad, joints 1.374 rad off), and the policy and demonstration both show sustained lift across the blocks from step 30 (left) and step 80 (right), with a height gap of at most 0.015 m (left: policy 0.080 m against 0.095 m at the block from step 80), verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/chunk_from_demo_state.py --checkpoint runs/20261212T113513Z-sort-memorize-reactive-train/sort_memorize_reactive-train/checkpoints/last/pretrained_model --demos runs/20261212T112022Z-sort-demos --episodes 0,4 --block 10 --max-start 100 --device cpu`, exit 0; output in `runs/20261212T144243Z-chunk-from-demo-state/output.txt`). Each block resets to the stored demonstration state and measures errors for a single chunk, claim (source: `scripts/chunk_from_demo_state.py`). The check covers two episodes and one checkpoint, claim (source: `runs/20261212T144243Z-chunk-from-demo-state/command.txt`).
- **Closed-loop restarts with the reactive checkpoint.** The policy started from stored states from one demonstration per tray and ran closed loop with its own 50-action chunks for up to 300 steps, with the final tray read from the simulator, claim (source: `runs/20261212T161307Z-closed-loop-from-state/result.json` and `scripts/closed_loop_from_state.py`). The left-tray demo (seed 9400) and middle-tray demo (seed 9402) sorted from every start at step 40 or later (40, 60, 80, 100), while the right-tray demo (seed 9404) sorted from steps 80 and 100 only, claim (source: `runs/20261212T161307Z-closed-loop-from-state/result.json`). None of the three sorted from reset (step 0) or step 20, and the right tray also failed from steps 40 and 60, claim (source: `runs/20261212T161307Z-closed-loop-from-state/result.json`). The null checks were do-nothing 0 of 18 and random 0 of 18, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/closed_loop_from_state.py --checkpoint runs/20261212T113513Z-sort-memorize-reactive-train/sort_memorize_reactive-train/checkpoints/last/pretrained_model --demos runs/20261212T112022Z-sort-demos --episodes 0,2,4 --starts 0,20,40,60,80,100 --device cpu`, exit 1 by design). At the successful left and middle start states the stored cube is above its reset height and the close command is active, claim (source: `runs/20261212T112022Z-sort-demos/dataset`, left and middle episode archives). Jaw contact at the start remains unknown from this restart check, claim (source: `runs/20261212T161307Z-closed-loop-from-state/result.json`).
- **Closer restart points with the reactive checkpoint.** The same kind of restart, from demonstration steps 0, 10, 20, 30 and 40 of the left (seed 9400), middle (9402) and right (9404) demonstrations, 300 steps, 50-action chunks, on the CPU: the left demonstration first sorted from step 30, the middle one from step 40, and the right one from none of these starts; do-nothing 0 of 15 and random 0 of 15. It is a diagnosis, not a score, and the command exits 1 by design. Verified (`env -u PYTHONPATH MUJOCO_GL=egl memgate run 4000 -- uv run python scripts/closed_loop_from_state.py --checkpoint runs/20261212T113513Z-sort-memorize-reactive-train/sort_memorize_reactive-train/checkpoints/last/pretrained_model --demos runs/20261212T112022Z-sort-demos --episodes 0,2,4 --starts 0,10,20,30,40 --device cpu`, exit 1; folder `runs/20261213T010733Z-closed-loop-from-state`).
- **Noisy reactive demonstrations, recorded and replayed.** 300 demonstrations (100 per tray) with 5 mm Gaussian noise on the expert's hand target, the clean action stored as the training label and the executed (noisy) controls stored for replay, from the noisy seed block and its spare block (seeds 5103 to 5478), verified (`memgate run 2500 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_demos --per-tray 100 --reactive --noise-mm 5 --seeds noisy`, exit 0; folder `runs/20261212T163458Z-sort-demos`). All 300 replay from their executed controls and end sorted, verified (`memgate run 2500 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_replay_check runs/20261212T163458Z-sort-demos/dataset`, exit 0, `replayed 300 of 300`). None has a still run over 5 steps in the first 100, verified (`env -u PYTHONPATH uv run python scripts/early_trace.py --part a --demos runs/20261212T163458Z-sort-demos --episodes all --steps 100`, exit 0, `0 of 300`). Training started for the second right-tray ACT run (run B) using the noisy export, claim (source: `runs/20261212T185842Z-sort-act-right-noisy/started.txt`, its `console.log` and `runs/20261212T182123Z-lerobot-export`).
- **The memorize demonstrations start from one arm state and part within ten steps.** In the six reactive memorize demonstrations (episodes 0-5) the first arm states differ by 0.00 rad at most; the spread of their stored joint targets, as a standard deviation across the six episodes of the joint with the largest one, is 0.029 rad at step 0, 0.270 at step 10, 0.648 at step 20, 0.584 at step 30 and 0.491 at step 39 (a standard deviation, not a range). Verified (`env -u PYTHONPATH uv run python scripts/demo_openings.py --demos runs/20261212T112022Z-sort-demos --episodes 0,1,2,3,4,5`, exit 0; folder `runs/20261213T210621Z-demo-openings`). So at the reset the picture and the sentence are all that tells the policy which demonstration it is in.
**Key to the run names below.** Run A: right tray, 98 scripted and 9 human demonstrations, 42 of 100. Run B: right tray, noisy scripted and human, 61. Run C: right tray, noisy scripted only, 55. Run D: left tray, noisy scripted, 36. Run E: middle tray, noisy scripted, 49. Run F: one model for all three trays, 63, 72 and 66. Run G: run F's recipe on the first-try demonstrations only (52.5 of 300 on the tune seeds, not better than F). Run H: VQ-BeT (a different policy, front camera only) on run F's data (168.5 of 300 on the tune seeds, reaches the go-on bar but is not better than F). **Tune seeds** 9900-9999 are used to choose a checkpoint; **development seeds** 60000-60099 only score it. A **memorize test** replays training demonstrations to see if a policy can at least repeat them; **phase traces** record how far each episode got (reached, grasped, lifted, in the tray); the **winner's curse** is that the best of several noisy scores is too high on average.

- **Right-tray ACT with scripted and human demonstrations (run A).** Training used 98 reactive scripted right-tray demonstrations and the 9 webcam demonstrations repeated 3 times, for 125 episodes from `runs/20261212T112832Z-lerobot-export`, claim (source: `runs/20261212T130452Z-sort-act-right/started.txt` and the export's `dataset/meta/rll_episodes.json`). ACT trained for 40000 steps with batch 8, seed 0 and a checkpoint every 10000 steps, then exited 0, claim (source: `runs/20261212T130452Z-sort-act-right/console.log`). Seeds 9653 and 9668 were left out after the still-stretch check found runs over 5 steps, claim (source: the early-trace check in `docs/research/review-night-20261212.md` and the saved ACT selection). On the tune seeds, the scores were 34, 35, 31 and 40 of 100 at steps 10000, 20000, 30000 and 40000, with both null checks at 0 for each score, claim (source: `runs/20261212T175348Z-sort-harness/result.json`, `runs/20261212T180003Z-sort-harness/result.json`, `runs/20261212T180618Z-sort-harness/result.json`, `runs/20261212T181215Z-sort-harness/result.json`). The picker chose step 40000, claim (source: `runs/20261212T181430Z-pick-checkpoint/result.json`, which lists the inputs). Scored once on the development seeds: 42 of 100 (95% interval 0.33 to 0.52), do-nothing 0 of 100, random 0 of 100, and no tray in the other 58 episodes, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot-cuda:runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --tray right --seeds dev`, exit 0; folder `runs/20261212T182029Z-sort-harness`). This right-tray score met the go-on bar of 30 of 100 and missed the working bar of 80 of 100, claim (source: `docs/BARS.md` and `runs/20261212T182029Z-sort-harness/result.json`). The experiment record lists no scripted-only right-tray comparison for judging the effect of the human demonstrations, claim (source: `docs/BARS.md`).
- **Right-tray ACT restarts and a clip of a failure.** From stored states in five right-tray demonstrations (indices 200, 210, 220, 230, 240 of the 300 reactive demonstrations), the checkpoint sorted the cube in all 5 at each start from step 40 on (40, 60, 80, 100), and sorted 2 of 5 both from step 20 and from reset (episodes 210 and 220), claim (source: `runs/20261212T182307Z-closed-loop-from-state/result.json` and `runs/20261212T112334Z-sort-demos/tasks.json`). The earlier 3 of 5 was a reporting error, claim (source: the README correction in `0a7a084` and the saved result). Do-nothing was 0 of 30 and random was 0 of 30 through the same path, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/closed_loop_from_state.py --checkpoint runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --demos runs/20261212T112334Z-sort-demos --episodes 200,210,220,230,240 --starts 0,20,40,60,80,100 --device cpu`, exit 1 by design; folder `runs/20261212T182307Z-closed-loop-from-state`). Step 40 is the first tested start at which all five succeeded, claim (source: `runs/20261212T182307Z-closed-loop-from-state/result.json`). The two episodes that sorted from step 20 had an open measured gripper position at that step, claim (source: the stored episode arrays in `runs/20261212T112334Z-sort-demos/dataset`). Clips were recorded, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot-cuda:runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --tray right --seeds list:9605,9636 --video 9605,9636`, exit 1 by design; folder `runs/20261212T182343Z-sort-harness`). In the seed 9605 clip the gripper is beside the cube by step 20, the wrist view shows the cube close at steps 20, 40 and 60, the arm has moved away by step 100, and the cube is still in the source tray at step 200, claim (source: `runs/20261212T182343Z-sort-harness/videos/right_seed9605.mp4`). The frames leave jaw contact unclear, claim (source: the same clip). These observations cover one episode of one checkpoint, and the original account says the seed 9636 clip was unwatched, claim (source: `runs/20261212T182343Z-sort-harness/videos.json` and the README account reviewed in `docs/research/review-night-20261212.md`).
- **ACT failure phases and variation across scoring runs.** The same checkpoint (step 40000) scored on the 100 tune seeds, right tray, with phase traces: 47 of 100; of the 53 failures, 2 never came within 3 cm of the cube, 7 reached it and never grasped (no simultaneous jaw contact), 34 had simultaneous jaw contacts and no lift by the tally's threshold, 10 lifted and never came over the tray, 0 came over the tray without sorting, verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot-cuda:runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --tray right --seeds tune --trace-out trace.json`, exit 0, folder `runs/20261212T183148Z-sort-harness`; then `env -u PYTHONPATH uv run python scripts/sort_failure_phase.py tally runs/20261212T183148Z-sort-harness/result.json --traces runs/20261212T183148Z-sort-harness/trace.json`, exit 0, folder `runs/20261212T183149Z-sort-failure-phase`). On the same checkpoint and 100 tune seeds, the two runs without tracing gave 40 and 38 of 100, and the run with `--trace-out` gave 47 of 100, claim (source: `runs/20261212T181215Z-sort-harness/result.json`, `runs/20261212T183953Z-sort-harness/result.json`, `runs/20261212T183148Z-sort-harness/result.json`). Outcomes changed for 15 seeds between the runs scoring 40 and 47, for 16 between the untraced runs, and for 21 between the runs scoring 47 and 38, claim (source: the episode outcomes in those three result files). The scores span 9 points (38 to 47) across these runs, claim (source: the same result files). The 42 of 100 development result comes from a single run, claim (source: `runs/20261212T182029Z-sort-harness/result.json`). The comparison rule treats differences under 15 points as inconclusive, claim (source: `docs/BARS.md`).
- **ACT on the right tray with noisy scripted demonstrations (run B): 61 of 100 on the development seeds, against 42 for run A.** Training data: 100 right-tray demonstrations from the noisy reactive recording (5 mm noise on the expert's hand target, clean actions as labels, `runs/20261212T163458Z-sort-demos`) and the same 9 webcam demonstrations repeated 3 times, 127 episodes (export `runs/20261212T182123Z-lerobot-export`, mix `runs/20261212T182109Z-sort-combined`), 40000 steps, batch 8, seed 0, a checkpoint every 10000, claim (source: `runs/20261212T185842Z-sort-act-right-noisy/started.txt` and its `console.log`, which ends "End of training"). Scores on the 100 tune seeds at steps 10000, 20000, 30000 and 40000: 38, 55, 38 and 70 of 100, null checks 0 and 0 each time; step 40000 was chosen by `scripts/pick_checkpoint.py`, verified (`bash scripts/score_act_run.sh runs/20261212T185842Z-sort-act-right-noisy`, exit 0; folders `runs/20261212T234927Z-sort-harness`, `runs/20261212T235611Z-sort-harness`, `runs/20261213T000319Z-sort-harness`, `runs/20261213T000929Z-sort-harness`, `runs/20261213T000930Z-pick-checkpoint`). One saved score on the development seeds 60000-60099: 61 of 100 (95% interval 0.51 to 0.70), do-nothing 0 and random 0, verified (same command, exit 0; folder `runs/20261213T001546Z-sort-harness`). No held-out score of this policy exists (the run folders contain none). Against the bars in `docs/BARS.md`: the go-on mark (30) is met, the working mark (80) is not met. Against run A (42 of 100), the gap is 19 points, over the 15 points set in advance for calling two runs different; the four checkpoints of the run scored 38 to 70 on the same tune seeds (one score per step, so the step effect cannot be told from scoring noise). Run B changes more than the noise: the scripted demonstrations come from different seeds and are recorded with closed-loop IK, and it has 127 episodes against 125, so the data cannot say which change helped, claim (source: `docs/BARS.md`). One run per recipe: no spread across training seeds is known.
- **ACT on the right tray without human demonstrations (run C): 55 of 100 on the development seeds, against 61 for run B, so the human demonstrations are not shown to help.** Training data: the same 100 noisy scripted right-tray episodes as run B and nothing else (100 episodes against 127), same export, recipe and seed, 40000 steps, claim (source: `runs/20261213T001704Z-sort-act-right/started.txt` and its `console.log`). Scores on the 100 tune seeds at steps 10000, 20000, 30000 and 40000: 49, 49, 50 and 59 of 100, null checks 0 and 0 each time; step 40000 was chosen by `scripts/pick_checkpoint.py`, verified (`bash scripts/score_act_run.sh runs/20261213T001704Z-sort-act-right`, exit 0; folders `runs/20261213T050638Z-sort-harness`, `runs/20261213T051311Z-sort-harness`, `runs/20261213T051934Z-sort-harness`, `runs/20261213T052542Z-sort-harness`, `runs/20261213T052543Z-pick-checkpoint`). One saved score on the development seeds 60000-60099: 55 of 100 (95% interval 0.45 to 0.64), do-nothing 0 and random 0, verified (same command, exit 0; folder `runs/20261213T053154Z-sort-harness`). The gap to run B is 6 points, under the 15 points set in advance (`docs/BARS.md`), so the data cannot say whether the 9 webcam demonstrations helped; the two recipes also differ in episode count, claim (source: `docs/BARS.md`). One run per recipe; no held-out score exists.
- **ACT on the left tray with noisy scripted demonstrations (run D): 36 of 100 on the development seeds, against 13 for the earlier left-tray run.** Training data: the 100 left-tray episodes of the noisy reactive recording (`runs/20261212T163458Z-sort-demos`), exported with the other trays in one step (`runs/20261213T054549Z-lerobot-export`), the recipe of run C otherwise (40000 steps, batch 8, seed 0, a checkpoint every 10000), claim (source: `runs/20261213T073219Z-sort-act-left/started.txt` and its `console.log`). Scores on the 100 tune seeds at steps 10000, 20000, 30000 and 40000: 35, 24, 29 and 20 of 100, null checks 0 and 0 each time; the picker chose step 10000, which is the highest, so the later checkpoints scored lower, and one score per step cannot tell a step effect from scoring noise, verified (`TRAY=left bash scripts/score_act_run.sh runs/20261213T073219Z-sort-act-left`, exit 0; folders `runs/20261213T123252Z-sort-harness`, `runs/20261213T123946Z-sort-harness`, `runs/20261213T124623Z-sort-harness`, `runs/20261213T125305Z-sort-harness`, `runs/20261213T125306Z-pick-checkpoint`). One saved score on the development seeds 60000-60099: 36 of 100 (95% interval 0.27 to 0.46), do-nothing 0 and random 0, verified (same command, exit 0; folder `runs/20261213T125928Z-sort-harness`). Against the bars in `docs/BARS.md`: the go-on mark (30) is met, the working mark (80) is not. Against the earlier left-tray run (13 of 100) the gap is 23 points, over the 15-point rule, so it is called a difference, but that run differs in noise, IK mode and seeds together, so no single cause is named, claim (source: `docs/BARS.md`). One run per recipe; no held-out score exists.
- **ACT on the middle tray with noisy scripted demonstrations (run E): 49 of 100 on the development seeds.** Training data: the 100 middle-tray episodes of the same noisy recording and export as run D, same recipe (40000 steps, batch 8, seed 0, a checkpoint every 10000), claim (source: `runs/20261213T130023Z-sort-act-middle/started.txt` and its `console.log`). Scores on the 100 tune seeds at steps 10000, 20000, 30000 and 40000: 43, 40, 37 and 49 of 100, null checks 0 and 0 each time; the picker chose step 40000, verified (`TRAY=middle bash scripts/score_act_run.sh runs/20261213T130023Z-sort-act-middle`, exit 0; folders `runs/20261213T174523Z-sort-harness`, `runs/20261213T175146Z-sort-harness`, `runs/20261213T175815Z-sort-harness`, `runs/20261213T180431Z-sort-harness`, `runs/20261213T180431Z-pick-checkpoint`). One saved score on the development seeds 60000-60099: 49 of 100 (95% interval 0.39 to 0.59), do-nothing 0 and random 0, verified (same command, exit 0; folder `runs/20261213T181049Z-sort-harness`). Go-on (30) is met, working (80) is not. The three trays now read 55 to 61 (right, runs B and C), 36 (left) and 49 (middle), one run each: a spread under 15 points is not called a tray effect, and the left-to-right gap is over it, claim (source: `docs/BARS.md`). No held-out score exists.
- **Does the SmolVLA memorize checkpoint look at the cube at the start? Yes, in 2 of 3 pairs.** Command `scripts/opening_chunks.py` on the reactive memorize checkpoint, run on CPU, verified (command in `runs/20261214T033716Z-opening-chunks/command.txt`, exit 0). At action 10, the largest joint difference between two episodes of the same tray, policy against demonstrations (rad): left 0.235 against 0.395, middle 0.332 against 0.707, right 0.381 against 0.193. The rule written before the run (ratio at least 0.5 in 2 of 3 pairs, `docs/BARS.md`) is met (0.59, 0.47, 1.97 gives 2 of 3), so the opening is not ignoring the cube position; the memorize failure is then a fit or compounding problem. Three pairs, one checkpoint, one action index: this does not pass or fail SmolVLA.
- **The opening also moves the demonstrations' way (second check).** Same checkpoint and demonstrations, the command now also prints the cosine of the policy's and the demonstrations' difference vectors at action 10, verified (command in `runs/20261214T034054Z-opening-chunks/command.txt`, exit 0): left 0.77, middle 0.84, right 0.80. All three are at least 0.7, so by the rule in `docs/BARS.md` the first chunk goes the demonstrations' way and the memorize fault comes later in the rollout. The gaps differ from the first check by up to 0.002 rad (CPU noise). Three pairs of one checkpoint; right's demonstration gap is small (0.193 rad); this does not explain the closed-loop failure and is not a SmolVLA pass or fail.
- **Check 2 again, three episodes (left 9400, middle 9402, right 9404).** Started from the stored demonstration state at steps 0, 10, 20 and 30, the memorize checkpoint's own chunk differs from the stored actions by a mean 0.041 to 0.108 rad per block of 10 actions at starts 0 to 20 (7 of 9 blocks above 0.05, one above 0.1) and 0.030 to 0.051 rad at start 30, verified (command in `runs/20261214T090358Z-chunk-from-demo-state/command.txt`, exit 0). Three episodes, one checkpoint; a diagnosis, not a pass or fail.
- **A third of the noisy demonstrations contain a failed grasp and a retry.** In the 300 noisy episodes of `runs/20261212T163458Z-sort-demos`, 106 close the gripper at least twice (35.3%), verified (`env -u PYTHONPATH uv run python scripts/demo_retries.py runs/20261212T163458Z-sort-demos`, exit 0); in the 300 clean demonstrations of the first sorting set the count is 0 (0.0%), verified (`env -u PYTHONPATH uv run python scripts/demo_retries.py runs/20261211T134605Z-sort-demos`, exit 0). The rule in `docs/BARS.md` (15% or more) makes "the demonstrations teach failed grasps" a live cause of the lost grips; this is a count of the stored demonstrations, it does not show that the policy copies the retries.
- **One ACT for all three trays (run F): 63, 72 and 66 of 100 on the development seeds (left, middle, right).** Training data: all 300 noisy scripted episodes of the three trays, with the tray as three extra values in the state, 40000 steps, batch 8, seed 0, claim (source: `runs/20261213T213102Z-sort-act-all`). Scores on the 100 tune seeds per tray, added over the three trays, at steps 10000, 20000, 30000 and 40000: 49, 213, 119 and 127 of 300; the picker chose step 20000, verified (`TRAY=all bash scripts/score_act_run.sh runs/20261213T213102Z-sort-act-all`, exit 0; folders `runs/20261214T031909Z-pick-checkpoint`, `runs/20261214T033550Z-sort-harness`). One saved score on the development seeds 60000-60099: left 63, middle 72, right 66 of 100, do-nothing 0 and random 0 on each, verified (same command, exit 0; `runs/20261214T033550Z-sort-harness/result.json`). Against the one-tray runs (right 55, left 36, middle 49) every tray is higher, left by 27 and middle by 23 (over the 15-point rule), right by 11 (not called a difference), so by the rule in `docs/BARS.md` one model for all trays is kept. Go-on (30) is met on all three trays, working (80) on none. One run; the tune scores swing between checkpoints; the gain may come from 300 episodes instead of 100. The one-tray runs were not retrained with this recipe. On the middle tray 74 cubes ended in the middle tray but 72 count as success (seeds 60021 and 60079 ended there without success), verified (`python3` read of `runs/20261214T033550Z-sort-harness/result.json`, exit 0). No held-out score exists.
- **Where the failed episodes stop (right, left and middle ACT, one new traced scoring each).** Reading rule written before any trace was read: `docs/BARS.md`. Scorings of the chosen checkpoints on the development seeds with the step traces saved, verified (right: `memgate run 4000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot-cuda:runs/20261212T185842Z-sort-act-right-noisy/sort-right_act-train/checkpoints/040000/pretrained_model --tray right --seeds dev --trace-out trace.json`, exit 0, folder `runs/20261213T202509Z-sort-harness`; left: the same with `runs/20261213T073219Z-sort-act-left/sort-left_act-train/checkpoints/010000` and `--tray left`, exit 0, folder `runs/20261213T203252Z-sort-harness`; middle: `runs/20261213T130023Z-sort-act-middle/sort-middle_act-train/checkpoints/040000` and `--tray middle`, exit 0, folder `runs/20261213T204018Z-sort-harness`). These new scorings gave 65, 31 and 48 of 100 (the saved scores were 61, 36 and 49: scoring noise), nulls 0 and 0. Failed episodes by the furthest phase they reached, verified (`env -u PYTHONPATH uv run python scripts/failure_phases.py runs/<folder>/trace.json`, exit 0 for each): right 35 failed: never reached 0, reached without a grasp 2, grasped but not lifted 20, lifted but not in the tray 12, in the tray then left 1; left 69 failed: 0, 21, 37, 11, 0; middle 52 failed: 0, 5, 23, 21, 3. By the rule fixed in advance (a phase holding at least half of a tray's failures and at least 15 episodes), grasped-but-not-lifted is the main stop for right (20 of 35) and left (37 of 69); middle has none (23 of 52 in that phase, 21 in the next), so the same main stop is not found on all three trays. The hand reached the cube in every failure but 0 on all three trays, so the approach is not where this recipe fails, claim (source: the three tables above and `docs/BARS.md`). The phases are defined by thresholds chosen in advance (`scripts/failure_phases.py`); what makes a grasp not lift (slip, close timing, the jaws' hold) is not told by this check. The rescorings use the same development seeds (60000-60099) and the same checkpoints as the saved scores (read from each folder's `result.json`: `seed_block` dev, seeds 60000 to 60099, policy path), so the differences of +4, -5 and -1 points are run-to-run scoring variation of the same checkpoint (earlier three scorings of one checkpoint spanned 9 points), which is under the 15-point rule; the saved scores stay the recorded ones, claim (source: the six `result.json` files `runs/20261213T001546Z`, `T125928Z`, `T181049Z` and `T202509Z`, `T203252Z`, `T204018Z` `-sort-harness`).
- **How the jaws held the cube: the failures grasp on time and then let go.** From the three traces above (the same traced scorings), medians per group, verified (`env -u PYTHONPATH uv run python scripts/grasp_hold.py runs/20261213T202509Z-sort-harness/trace.json`, and the same for `runs/20261213T203252Z-sort-harness/trace.json` and `runs/20261213T204018Z-sort-harness/trace.json`, exit 0 each; output `runs/20261213T214552Z-grasp-hold/output.txt`). Right tray: the 65 successes first grip the cube at step 45, hold it in one run of 114 steps and raise it 8.7 cm; the 20 grasped-but-not-lifted failures first grip it at step 43 (the same time), but their longest hold is 19 steps, in 3 separate runs, and the cube rises 0.8 cm. Left tray (31 successes, 37 such failures): first grip at step 39 and 40, longest hold 123 against 12, runs 1 against 5, rise 9.7 cm against 0.5 cm. Middle tray (48 and 23): first grip at step 41 and 42, longest hold 120 against 16, runs 2 against 4, rise 8.5 cm against 0.3 cm. So the failures reach the cube and grip it as early as the successes do, then lose the grip within about 12 to 19 steps and re-grip, instead of holding it for about 120 steps. The trace does not record the gripper command, so it does not tell whether the policy opens the gripper or the cube slips out, claim (source: `runs/20261213T214552Z-grasp-hold/output.txt`).
- **Why the same score moves: a difference of about 2e-7 m after the first step.** Four checks on the 30 right-tray demonstration seeds 9605-9634 (ACT step 40000, `--seeds list:9605,...,9634`): GPU policy twice, 13 and 13 successes with 2 seeds flipping; CPU policy twice, 12 and 12 with 4 flipping; CPU policy with software rendering (`LIBGL_ALWAYS_SOFTWARE=1`), 14 and 12; CPU policy, software rendering and one thread (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`), 14 and 13 with seed 9605 the only flip (folders in that order: `runs/20261212T185841Z-sort-harness`, `runs/20261212T190205Z-sort-harness`, `runs/20261212T190553Z-sort-harness`, `runs/20261212T190943Z-sort-harness`, `runs/20261212T192536Z-sort-harness`, `runs/20261212T192931Z-sort-harness`, `runs/20261212T195344Z-sort-harness`, `runs/20261212T195758Z-sort-harness`; all exit 1 by design, null checks 0 and 0). So neither the GPU, nor hardware rendering, nor thread count is the sole source. Seed 9605 alone, three times in the one-thread software-render setting with phase traces (`env -u PYTHONPATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot:<checkpoint> --tray right --seeds list:9605 --trace-out trace.json`, exit 1 by design; folders `runs/20261212T201506Z-sort-harness`, `runs/20261212T201533Z-sort-harness`, `runs/20261212T201604Z-sort-harness`): the traces are identical at step 0 and already differ at step 1, where the gripper-to-cube distance is 0.19077807, 0.19077792 and 0.19077826 m (a difference of about 2e-7 m), read from the three `trace.json` files. A difference that small after the first action (the traces store the gripper-to-cube distance after the action, not the action itself), amplified over the following steps, is enough to change the outcome of seeds that are close calls. Where it comes from is not found, and the one test run so far points away from the model's arithmetic: three fresh processes, one thread, the same fixed random input, gave byte-identical 100-step action chunks from the ACT checkpoint, and three repeats inside each process were identical too, claim (source: the terminal output of the commands below; the saved arrays were scratch files with no copy stored, so rerun the commands to check; `env -u PYTHONPATH -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= uv run --offline --project tools/lerobot_check python scripts/act_determinism_probe.py --checkpoint runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --repeats 3 --out PROBE.npy`, three times, exit 0 each, then `python scripts/act_determinism_probe.py --compare A.npy B.npy` for two pairs, exit 0, largest difference 0.000e+00; the input was random numbers, not a rendered frame, and the probe calls the chunk predictor directly, not the harness's action path). So the difference may enter between the simulator and the action, and the repository's own render check points at the renderer: drawing the same state again with the same renderer gives a different image in 6 of 20 renders with hardware EGL (at most 25 pixels, 1 gray level), 5 of 20 with software EGL (9 pixels) and 9 of 20 with single-threaded software rendering (17 pixels); a first run of the same three commands gave 3, 8 and 5 of 20, claim (source: the commit message of `c3ad0aa`; its output was not saved), so the count itself varies; while the first render in a fresh environment never differs (0 of 20), verified (`env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/render_repeatability.py --repeats 20`, and the same with `LIBGL_ALWAYS_SOFTWARE=1`, and with `LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=0`, exit 0 each; output in `runs/20261212T212403Z-render-repeatability/output.txt`). That script renders the foundation's single camera, not the sorting scene's front and wrist cameras, and its counts are changed colour values, so the pixel counts are upper bounds. A gray-level difference in a camera picture is one possible source of the 2e-7 m difference; that chain (pixel noise, then a different first action, then a different outcome) is not shown end to end. Not found does not mean harmless: scores of this policy on any seed block should be read with the noise stated above.
- **Shorter execution horizons do not help run F (execution-horizon batch).** Run F step 20000 scored on the tune seeds six times, verified (`env -u PYTHONPATH uv run python scripts/horizon_verdict.py a=runs/20261214T102707Z-sort-harness b50=runs/20261214T104524Z-sort-harness c20=runs/20261214T110607Z-sort-harness d10=runs/20261214T113015Z-sort-harness e=runs/20261214T122848Z-sort-harness f=runs/20261214T133004Z-sort-harness --baselines a,f`, exit 0): totals of 300 are 197 and 205 for the default 100 blind actions (two scorings of the same checkpoint), 162 for 50, 115 for 20, 73 for 10 and 78 for temporal ensembling; nulls 0 and 0. By the rule written before the runs (`docs/BARS.md`), no candidate counts as better, so no effect is claimed; the numbers go down with each shorter setting, which is the opposite of the "grip lost during the blind actions" guess, but the rule does not allow a stronger sentence. The same checkpoint scored 213, 197 and 205 on the same seeds, so a single scoring moves by about 16, and the shorter settings are lower by more than that spread (not a finding about slip). The command of each of the six scorings is in its folder's `result.json`.
- **ACT on the first-try demonstrations only (run G): not better than run F.** Run G is run F's recipe trained on the 194 episodes that needed no retry (`runs/20261214T133015Z-sort-act-all`). Tune seeds, four checkpoints, verified (`cat runs/20261214T183628Z-sort-harness/table.txt runs/20261214T185543Z-sort-harness/table.txt runs/20261214T191409Z-sort-harness/table.txt runs/20261214T193420Z-sort-harness/table.txt`, exit 0): 31, 2, 55 and 2 of 300 for steps 10000, 20000, 30000 and 40000, nulls 0 and 0. The picker chose step 30000, verified (`grep -o '"chosen_step": [0-9]*' runs/20261214T193421Z-pick-checkpoint/result.json`, exit 0). Two fresh tune scorings of step 30000, verified (`cat runs/20261214T195417Z-sort-harness/table.txt runs/20261214T201356Z-sort-harness/table.txt`, exit 0): 51 and 54 of 300, mean 52.5, against run F's 201 and the 226 the rule (`docs/BARS.md`) needed. So the retries do not explain the gap in this bundle; the cause is not separated (fewer episodes, more passes over them) and no cause is claimed. No development or held-out seed was read for run G.

- **VQ-BeT on run F's data, front camera only (run H): reaches go-on, not better than run F.** Training `runs/20261214T202314Z-sort-vqbet-all` (60000 steps; it was stopped once at the night stop and resumed from the step 20000 checkpoint, which is stated with every number). Tune seeds, four checkpoints, verified (`cat runs/20261215T140955Z-sort-harness/table.txt runs/20261215T143616Z-sort-harness/table.txt runs/20261215T150241Z-sort-harness/table.txt runs/20261215T152332Z-sort-harness/table.txt`, exit 0): 5, 9, 39 and 159 of 300 for steps 30000, 40000, 50000 and 60000, nulls 0 and 0. The picker chose step 60000, verified (`grep -o '"chosen_step": [0-9]*' runs/20261215T152425Z-pick-checkpoint/result.json`, exit 0). Two fresh tune scorings of step 60000, verified (`cat runs/20261215T154507Z-sort-harness/table.txt runs/20261215T160526Z-sort-harness/table.txt`, exit 0): 163 and 174 of 300, mean 168.5, against run F's 201 and the 226 the rule (`docs/BARS.md`) needed; tray means 51.5, 53 and 64 against F's 62, 73.5 and 65.5. Every tray is above the go-on bar of 30, but the result is not better than run F. No cause is claimed: policy, one camera, crop, batch size and steps all differ from run F. The score was still rising at the last checkpoint. No development or held-out seed was read. The scoring harness first refused this checkpoint because it takes one camera; it now has a `--one-camera front` option, added before any score.

**Where things stand (2026-12-15).** Best ACT result: one model for all three trays, 63, 72 and 66 of 100 on the development seeds (run F); the working bar of 80 is not met. SmolVLA fails the memorize test (0 of 6). Shorter execution horizons did not help. Run G (first-try demonstrations only) scored 52.5 of 300 on the tune seeds against run F's 201, so it is not better. Run H (VQ-BeT, front camera only) scored 168.5 of 300 on the tune seeds against run F's 201: it reaches the go-on bar but is not better. Run I (ACT, 2 mm noise, first-try demonstrations only) scored 86 of 300 on the tune seeds, below the go-on bar of 90 (see its entry above).

- **ACT with 2 mm noise and first-try demonstrations only (run I): below go-on.** Recording kept 300 of 327 tried seeds (4 failed, 23 retried), 100 per tray, verified (`grep -E '"kept"|"tried"|"dropped_' runs/20261215T161233Z-sort-demos/run.json`, exit 0). Training `runs/20261215T173449Z-sort-act-all` (40000 steps). Tune seeds, four checkpoints, verified (`cat runs/20261215T223358Z-sort-harness/table.txt runs/20261215T225558Z-sort-harness/table.txt runs/20261215T231627Z-sort-harness/table.txt runs/20261215T233528Z-sort-harness/table.txt`, exit 0): 9, 43, 83 and 58 of 300 for steps 10000 to 40000; picker chose step 30000 (`runs/20261215T233528Z-pick-checkpoint/result.json`). Two fresh tune scorings of step 30000, verified (`cat runs/20261215T235411Z-sort-harness/table.txt runs/20261216T001311Z-sort-harness/table.txt`, exit 0): 29, 32, 25 and 28, 33, 25 of 100 (86 and 86 of 300), nulls 0 and passing. Run F's tune reference is 201 of 300, so run I is not better and is below the go-on bar of 90, so by `docs/BARS.md` no further demonstration change is tried on ACT and run F stays the sorting demonstration. No cause is claimed: run I changed the noise, the episode count and the retry filter together. Dev and held-out seeds were not read.

- **SmolVLA with an fp32 action expert (R0): still 0 of 6 on the memorize test, and the weights did move.** The test: train on the six demonstrations of the earlier memorize run and replay their start seeds. The earlier control (bf16 expert, batch 8, 1000 steps, `runs/20261211T190500Z-sort-memorize-train`) sorted 0 of 6. R0 changes the expert to fp32, as arXiv 2610.31859 suggests (LeRobot trains it in bf16 and AdamW can round small updates away). It could not be run at batch 8: the 200-step timing run died at its first step with CUDA out of memory (3.46 of 3.63 GiB allocated), so R0 uses batch 6 with 1334 steps (8,004 samples against 8,000), chosen by memory alone; this is a different batch from the control and the result says so. Serving also needs the fp32 expert (`LEROBOT_FP32_EXPERT=1`, otherwise it is rounded at load). Scoring the old control with the fp32 expert served, verified (`cat runs/20261216T080418Z-sort-harness/table.txt runs/20261216T080457Z-sort-harness/table.txt runs/20261216T080538Z-sort-harness/table.txt`, exit 0): 0 of 6, so rounding at serving was not the cause. R0 itself, verified (`bash scripts/r0.sh config r0-fp32-b6 6 1334`, exit 0): batch 6, 1334 steps, the control's data and episodes 0, 1, 100, 101, 200, 201; verified (`memgate run 3000 -- bash scripts/r0.sh mechanism r0-fp32-b6`, exit 0): 0.00% of the expert's weights unchanged from the base against 44.29% for the control; verified (`bash scripts/r0.sh limits runs/r0-fp32-b6-logs/smi.log runs/r0-fp32-b6-logs/train.log`, exit 0): peak 3686 MiB, 3.18 s per step. Scored on the six start seeds, K = 50, fp32 served, verified (`cat runs/20261216T130135Z-sort-harness/table.txt runs/20261216T130243Z-sort-harness/table.txt runs/20261216T130324Z-sort-harness/table.txt`, exit 0): left 0 of 2, middle 0 of 2, right 0 of 2, nulls pass. So an fp32 expert at batch 6 does not pass the test, which lowers bf16 rounding as the cause at this batch; it does not show it absent at batch 8. No cause is claimed. Next: a shorter execution horizon on the same checkpoints (rule in `docs/BARS.md`).

- **Shorter execution horizons on the memorize checkpoints: nothing at K = 50, 25, 10 or 5.** The old control and R0 (fp32 expert), six start seeds each, fp32 served, `n_action_steps` K recorded in each result: 0 of 6 at every K for both. Control, verified (`cat runs/20261216T130429Z-sort-harness/table.txt runs/20261216T130509Z-sort-harness/table.txt runs/20261216T130550Z-sort-harness/table.txt runs/20261216T130640Z-sort-harness/table.txt runs/20261216T130732Z-sort-harness/table.txt runs/20261216T130824Z-sort-harness/table.txt runs/20261216T130951Z-sort-harness/table.txt runs/20261216T131122Z-sort-harness/table.txt runs/20261216T131251Z-sort-harness/table.txt runs/20261216T131522Z-sort-harness/table.txt runs/20261216T131752Z-sort-harness/table.txt runs/20261216T132021Z-sort-harness/table.txt`, exit 0); R0, verified (`cat runs/20261216T132107Z-sort-harness/table.txt runs/20261216T132151Z-sort-harness/table.txt runs/20261216T132235Z-sort-harness/table.txt runs/20261216T132330Z-sort-harness/table.txt runs/20261216T132424Z-sort-harness/table.txt runs/20261216T132517Z-sort-harness/table.txt runs/20261216T132645Z-sort-harness/table.txt runs/20261216T132814Z-sort-harness/table.txt runs/20261216T132939Z-sort-harness/table.txt runs/20261216T133205Z-sort-harness/table.txt runs/20261216T133430Z-sort-harness/table.txt runs/20261216T133652Z-sort-harness/table.txt`, exit 0). Commands are in `scripts/r0_ksweep.sh`. A K = 5 scoring takes about 3.6 times a K = 50 scoring (7:30 against 2:04 for three trays). So drift between predictions at these horizons does not explain the 0 of 6; no cause is claimed, and the server's K is read from code, not measured.

- **R0's chunk is as accurate as the control's on its training frames.** Frame check on `runs/r0-fp32-b6` step 1334 with the fp32 expert loaded, the control's recipe, verified (`cat runs/20261216T180334Z-frame-check/table.txt`, exit 0; produced by `LEROBOT_FP32_EXPERT=1 memgate run 3000 -- env -u PYTHONPATH uv run --project tools/lerobot_check python tools/frame_check.py --dataset runs/20261211T134612Z-lerobot-export/dataset --device cuda --checkpoint r0=runs/r0-fp32-b6/sort_memorize_2-train/checkpoints/001334/pretrained_model --episodes 0,1,100,101,200,201 --bar 0.2`, exit 0): policy error over hold-still error 0.140, 0.160 and 0.153 for left, middle and right (control 0.168, 0.180, 0.174; bar 0.2, met), mean absolute error 0.058, 0.061 and 0.054 rad (below the 0.1 rad that the memorize note calls cube-sized). So the 0 of 6 is not an open-loop accuracy problem of this checkpoint either; ten frames per tray, one checkpoint, no closed-loop claim, no cause claimed.

**Tools for run I (ACT, 2 mm noise, first-try demonstrations only; not run yet).** The rule is in `docs/BARS.md` (2026-12-14 night, with the 2026-12-15 amendment). Three things were built and tested before any recording:
- The recorder `rll.sort_demos` takes `--seeds lownoise` (block 5600-5999) and `--first-try`, which drops an episode whose gripper closes twice or more. It writes the tried, kept and dropped counts and the kept count per tray to `run.json`. If the seeds run out first, the recording is still written when at least 240 episodes are kept and every tray has at least 80; below that it fails and writes only the counts. So run I's trays may differ in size: the tray filled last can end below 100. This is not a claim about how many will be kept.
- `scripts/score_act_run.sh` with `FINISH=tune2` ends with two fresh tune scorings of the picked step instead of the dev scoring, and `scripts/chain_act_run.sh` trains and then scores that way. They replace scratch scripts that were lost, rebuilt from the procedure in `docs/BARS.md`, not copied.
- Tests: verified (`env -u PYTHONPATH uv run python -m pytest tests/test_sort_demos.py tests/test_seed_blocks.py tests/test_score_act_run_script.py tests/test_chain_act_run_script.py -q`, exit 0): 55 passed. The scripts' tests use stubs; they show the command order and the stop rules, not a real scoring.
- Dry run on 3 episodes (left, middle, right, one each), kept out of run I: verified (`env -u PYTHONPATH MUJOCO_GL=egl memgate run 2000 -- uv run python -m rll.sort_demos --per-tray 1 --seeds lownoise --first-try --noise-mm 2 --runs-dir runs/dryrun-run-i`, exit 0): 3 demonstrations, about 1.8 s each. verified (`env -u PYTHONPATH memgate run 2000 -- uv run python -m rll.lerobot_export export runs/dryrun-run-i/20261215T134812Z-sort-demos/dataset runs/dryrun-run-i/20261215T134812Z-sort-demos/tasks.json --runs-dir runs/dryrun-run-i`, exit 0): 70 s for the 3 episodes, so about 1.9 hours for 300 (the same rate as run F's export). verified (`env -u PYTHONPATH uv run python scripts/add_tray_state.py runs/dryrun-run-i/20261215T134817Z-lerobot-export/dataset runs/dryrun-run-i/tray-state2/dataset`, exit 0).
- Not run yet: the recording of run I, its training (about 4.7 hours) and its scoring. claim (not run yet).

### Building the scripted sorting expert

**What went wrong on the way:**
- The first expert scored 96, 94 and 89 on the tuning seeds (left, middle, right): a straight carry ran at the edge of the arm's
  reach and the cube slipped out. Curving the carry towards the base fixed it, claim (commit message of `4bedb96`).
- Review then found that objects started partly inside the source tray walls and were pushed out after reset
  (commit `4ae783a`). Every layout changed, and the scores above were measured after that fix.

A picture of the scene: `env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_scene_preview.py` writes it under `runs/`.

## License

The code in this repository is licensed under the Apache License 2.0 (`LICENSE`). That covers the code only.

- **The demonstration data is not licensed:** no license is granted for it, as the license section of `docs/DATASET.md` also says.
- **`vendor/teleop-il`** (the submodule) carries no license file of its own, so `LICENSE` here says nothing about it.
  `ros2/rll_ros2/include/rll_ros2/policy_core.hpp` is a generated copy of part of its C++ rollout, as the file's header says.
- **`ros2/rll_description/urdf/so101.urdf`** is generated from the SO-101 model of MuJoCo Menagerie, which is Apache-2.0; see the
  `NOTICE` beside it.
- **Third-party assets** are otherwise not in this repository; `vendor/teleop-il/scripts/fetch_assets.sh` downloads them. The SO-101 model from
  `mujoco_menagerie` ships an Apache 2.0 `LICENSE` in its folder, and the ONNX Runtime 1.32.0 release ships an MIT `LICENSE`. The
  MediaPipe hand model is a single file with no license file beside it; the script's comment calls it Apache-2.0, which was not
  checked further.
