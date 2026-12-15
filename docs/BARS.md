# Bars, declared before any trained policy is scored (S1/A3)

Approved by Khoi on 2026-12-09 ("just proceed", on the values recommended in the draft). This file is committed before any trained policy is scored;
`tools/check_bars_first.py docs/BARS.md` fails if a trained-policy score folder is older than the commit that first added it.
The numbers marked (measured) come from a command in the README; the ones marked (assumed) are choices made here, not measurements.
Changing a bar after a score exists is a new, written-down event and the README must say so.

## Seeds
- Development v2 `40000-40099`: the data-efficiency curve, the parameter study, every comparison, every choice of settings.
- Held-out v2 `30000-30099`: scored once per final configuration, two configurations at most, named by checkpoint label
  (`--seeds held-out --checkpoint LABEL`). Never used to choose anything.
- Training demos: seeds below 10000 (the 100 human lift demos 600-723, the 100 scripted place demos 5000-5099).
- Not touched: held-out v1 `10000-10099`, development v1 `20000-20099`.

## Bars
Each is a statement made before the run; "met" is read from the harness's simulator-state score, never from a log.
1. Null checks (lab contract, measured at `runs/20261209T120118Z-policy-harness`): do-nothing 0/100, random at most 2/100, on every task the run scores.
2. A specialist policy counts as working for a task if it places or lifts at least 80 of 100 on development v2, standard scene (assumed).
   For scale: the old image policy lifted 96, 90 and 84 of 100 trained on the human demos alone, and the place MLP placed 96 of 100 (both measured, README).
3. "One language-conditioned model matches two specialists" is claimed only if the sequential test (`python -m rll.sequential compare`) does not
   find the specialists better on paired development seeds. If it says "undecided", the README says undecided; no claim either way.
4. Real-time bar: policy p95 call latency at most 50 ms (one 20 fps control step), reported per policy; a policy above it is reported as above it (assumed).
5. A held-out-paraphrase score that is more than 20 points below the same policy's seen-paraphrase score is reported as a failure to generalise wording (assumed).

## Data-efficiency points
- ACT, one model per task: 10, 25, 50 and 100 demos.
- SmolVLA (one model, both tasks): 25 and 100 demos per task.
- Subsets are nested and chosen by a fixed rule: the first n episodes in seed order. Each point is scored on development v2 with its run folder named.
- A point whose run folder is missing is not drawn (`rll.demo_curve table`, not written yet, will exit 1 for this).

## Parameter-study rows
At most three, same columns (success, trainable parameters, peak VRAM, step time):
1. SmolVLA with the VLM frozen (action expert only).
2. SmolVLA with LoRA rank 16 (measured on a T4: 3.10 GB, 3.197 s per step at batch 8, `runs/20261209T103852Z-colab-spike`).
3. SmolVLA with every weight trained: measured out of memory at batch 8 on a T4. The row stays and says so; it is retried only at a smaller batch,
   once, and either result is reported.
Trainable parameters are counted from the checkpoint, not typed.

## Held-out paraphrase
- lift: "Grasp the green cube and hold it up." is held out of training.
- place: "Pick up the green cube and set it down on the blue marker." is held out of training.
The export currently gives each episode one of the three sentences at random. Training on the other two sentences means re-exporting the episodes
with only those two (all 100 demos kept), not dropping the third of the episodes that carry the held-out sentence. That re-export is part of S1/A4.

## Held-out use rule
Held-out v2 is scored once for each of the two final configurations (the best ACT per task, and the SmolVLA model), after the choice is made on development v2.
A second score of the same configuration on held-out v2 is a new, named, written-down event, not a rerun. (The harness can score held-out twice; it does not stop you,
so this rule does.)

## Compute cap (decision, not a bar)
Free Colab only. Arithmetic from the measured step times (assumed step counts): ACT 0.093 s per step, 20000 steps is about 0.5 h, eight ACT runs (4 points, 2 tasks) about 4 h;
SmolVLA LoRA 3.197 s per step, 2000 steps is about 1.8 h, three SmolVLA runs about 5.3 h. Total about 9.4 GPU hours. Proposed cap: 12 GPU hours for the project.
If it runs out, the plan's drop order applies: the SmolVLA data-efficiency points first, then the third parameter-study row.

## Added 2026-12-10, after the first SmolVLA score and before any further SmolVLA training (approved by Khoi)
`lora_100` scored lift 1/100, place 0/100 and its error on its own training frames was 0.97 (lift) and 0.90 (place) of holding still
(`runs/20261210T134131Z-frame-check`; ACT on the same frames: 0.34 and 0.13). The bars above are unchanged. Two additions:

6. Learning bar for a new SmolVLA checkpoint (assumed value): in `tools/frame_check.py` with its default sampling (10 episodes per task,
   5 frames each, 50 actions), the `real` error divided by the `hold` error is below 0.5 on both lift and place. It says the model copies
   its demonstrations, not that it works; "works" is still bar 2, read from the simulator. A checkpoint above 0.5 is not scored as final.

Compute cap, replacing the 12 hours above: 20 free GPU hours for the project, on free Colab and free Kaggle. No paid compute.

## P5 real-time execution, added 2026-12-10 before any P5 score (approved by Khoi)
All values are assumed unless marked. Scores use development v2 `40000-40099` except where said. The delay is injected as whole 50 ms control steps.

- P5-a (flow policy): the design gate of C1 unchanged (`rll.design_gate`: at least 90/100 on development v1 `20000-20099`, 80 demos, null checks,
  ONNX within 1e-4), for training seeds 0, 1 and 2. A seed that fails is reported; at most 3 gate cycles before stopping to ask.
- Precondition for real-time chunking: on the `push` scene, naive asynchronous execution at 200 ms loses at least 10 lifts of 100 against its own
  0 ms row. If it loses fewer, the P5-c result is reported as "not discriminating", never as passed.
- P5-b (asynchronous executor): at 0 ms, naive asynchronous execution gives the same joint command at every step as synchronous execution with
  the same horizon, exact equality, on 100 seeds.
- P5-c (real-time chunking): per flow seed, lifts on `push` at 200 ms are at least 0.9 times the synchronous lifts on `push` at 0 ms, and lifts on
  `standard` at 200 ms are at most 2 below synchronous on `standard` at 0 ms. A sequential comparison with naive asynchronous is reported, not barred.
- P5-d (C++ latency): full loop p99 at most 50 ms, one intra-op thread, 10000 calls after 100 warm-up calls. A row above it is reported as above it.
- P5-e (INT8): the same outcome as FP32 on 100/100 `standard` seeds, or the differing seeds are listed and INT8 is not used.
- Null checks on every scene and seed block scored.
- Tuning of execution settings: `8000-8099` only. Held-out v3 `50000-50099`: scored once, for one configuration, after the choice.

## Added 2026-12-10, before any execution-horizon score: choosing how many actions ACT executes per prediction
The ACT checkpoints execute their whole predicted chunk (100 actions) before looking again. The harness can override that without
retraining (`--n-action-steps`, `--temporal-ensemble`). The bars above are unchanged, and so are the scores already reported.
- Candidates, fixed here: the checkpoint's own 100; `--n-action-steps` 50, 20 and 10; `--temporal-ensemble` 0.01.
- Chosen per task on seeds `9300-9399` (`--seeds horizon-tune`), a block that reports nothing else: the most successes of 100;
  on a tie, the candidate that executes more actions per prediction (cheapest to run).
- The chosen option is then scored once on development v2 and reported beside the 100-action score, whatever the result.
- Only the 100-demo checkpoints. The demo-count curve keeps the checkpoint's own execution.

## Correction, added 2026-12-11: which old policy the "for scale" numbers under bar 2 belong to
Bar 2 says "the old image policy lifted 96, 90 and 84 of 100 trained on the human demos alone". That is wrong. 96, 90 and 84 are the old
**state** policy (it is given the cube pose), three training seeds, 100 human demos. The old **image** policy lifted 97/100 on held-out
positions, one training seed, trained on the demos plus transformed copies (`vendor/teleop-il/README.md`, "State policy" and "Image policy").
The line is left as written; the bar itself (80 of 100) and every score are unchanged.

## Added 2026-12-11, before any policy is trained on the sorting scene: SmolVLA bars for sorting

Task: "Put the green cube in the left / middle / right tray." (`src/rll/sort_scene.py`, front and wrist cameras, 400 steps).
Seeds: demos 9400-9899, tuning 9900-9999, development 60000-60099, held-out 70000-70099. All values below are chosen
values, not measured ones. "Per tray" means each tray is forced in turn on the same seeds (300 episodes in all), and a
3 x 3 table (tray asked for, tray the cube ended in) is reported with every score. Do-nothing must score 0 and random at
most 2 of 100 for each tray.

- **M, memorize (6 demos, 2 per tray; diagnosis only, never a reported score).** Loss at the last step below 20% of the
  loss at step 100; frame-check real/hold below 0.2 for each tray; at least 5 of the 6 demo starts succeed in closed loop.
- **S, learning.** Frame-check real/hold below 0.5 for each tray before a checkpoint is scored.
- **S, proceed.** At least 30 of 100 on each tray on development. This is a go-on mark, not a claim of success and not
  evidence of language use: a policy that moves cubes perfectly but ignores the sentence scores about 1/3 per tray if it
  picks trays at random.
- **L, uses the sentence.** At least 50 of 100 on every one of the three trays. A policy that ignores the sentence
  cannot do this except by luck. Below it, the report says "language use not shown".
- **Working.** At least 80 of 100 on every tray.
- **ACT first, one tray (a pipeline check, no language claim).** ACT trained on one tray's demos is scored on that tray only:
  30 of 100 to go on, 80 to call it working.
- **Held-out.** Scored once, per tray, for the final configuration only.
- A missed bar is reported as missed, with the stage where it stopped. The GPU-hour cap above still applies.

## Added 2026-12-12, before the first counted human pilot: webcam recording of left-tray demonstrations

Recorder: `python -m rll.sort_teleop record` (`src/rll/sort_teleop.py`), human seeds 4100-4199, left tray. Success is the sorting
rule of `SortEnv` (cube inside the tray walls, at rest, not touching the robot, held), read from the simulator.
The first practice sessions on 2026-12-12 with a 20 s limit kept 0 of 20 attempts; the owner reported that cubes far from
the arm cannot be brought to the tray in 20 s by hand. These values are chosen, not measured.

- **Pilot (5 attempts, counted).** Limit 40 s per attempt (800 steps). At least 3 of 5 kept, and the median of the kept episodes
  at most 600 steps. Practice attempts are not counted and are not reported as the pilot.
- **Then** 15 more kept episodes with the same limit; the pilot's kept episodes stay in the set.
- **Known risk, stated before the run:** the scoring cap is 400 steps, and the scripted demos take 286-306. A policy trained on
  slower human demos may finish too slowly for the cap. Idle time is trimmed or the demos are sped up before training, and
  the scored policy is judged only by the unchanged bars above.
- Every kept episode must replay (`python -m rll.sort_replay_check`, at least 95 percent), or the set is rejected.

## Changed 2026-12-12, after the practice sessions: human demonstrations are for a showcase, not for training

The two human-pilot bars above (the 20 s one in the plan and the 40 s one added earlier today) are **withdrawn, not met and not
failed**: no counted pilot was run. Reason, from the owner: the webcam sees only part of the hand's travel, so the arm cannot be
steered to the trays by hand in a reasonable time. The practice sessions kept 0 of 20 or more attempts; none of them counts.
- The training data stays the 300 scripted demonstrations. The comparison "scripted only against scripted plus human" is **not
  run**, so the repo makes no claim that human demonstrations improve a policy.
- A few successful human attempts, if the owner gets them, are kept only as short demonstration videos of webcam teleoperation in the
  sorting scene (`python -m rll.sort_teleop record`; replay and rendering from the stored episodes). Each shown episode must pass
  `python -m rll.sort_replay_check`.
- The recorder, its replay check and the labeller stay in the repo as built and tested tools.

## Added 2026-12-12 (later), before any training on human demonstrations: one ACT run on the right tray with scripted and human demos

The owner can steer the arm to the right tray (the top one in the top view, tray centre x 0.29, y 0.18) more easily than to the
left one, so the human demonstrations are recorded for the **right** tray. This replaces the left-tray choice above. Values are chosen, not measured.
- **Human demos.** `python -m rll.sort_teleop record --tray right`, human seeds 4100-4199, 40 s per attempt, webcam at the widest size found by
  `scripts/webcam_fov_probe.py`. Target: at least 5 kept; whatever is kept is used, and the README states the true number M. Episodes where the
  hand was lost are kept and counted separately (`flagged`). Every episode used must replay in the simulator (`python -m rll.sort_replay_check`).
- **Training mix.** The 100 scripted right-tray demonstrations plus the M human ones, merged with `scripts/sort_human_labels.py merge`. Idle time
  and the slower pace of the human demos are handled by a rule written down before the run; the run's config says which rule was used.
- **Scored** on the right tray, development seeds, with the unchanged one-tray ACT bars (30 of 100 to go on, 80 to call it working), with the
  null checks. The README says "N scripted and M human demonstrations". There is **no** scripted-only run on the right tray, so the repo makes **no
  claim** that the human demonstrations helped or did not help.
- The scripted demos may be re-recorded first if the still-phase fix of the scripted expert is approved; the run then says which set it used.
- The two human-pilot bars above stay withdrawn.

## Added 2026-12-12 (afternoon), before the reactive-demo runs: what is judged and how

Values are chosen, not measured. The reactive scripted expert (no long still phase) was checked on 80 tune seeds it was not tuned on:
79 of 80 sorted, 2 episodes kept a 19-step still stretch (`runs/20261212T111707Z-sort-expert-reactive-check`). It re-recorded the demos:
`runs/20261212T112334Z-sort-demos` (300, 100 per tray) and `runs/20261212T112022Z-sort-demos` (6, 2 per tray).
- **Still-stretch rule for every demo source:** no episode with a run of more than 5 steps where the joints move less than 0.002 rad in the
  first 100 steps (`scripts/early_trace.py --part a`). In the 300 reactive demos four episodes break it (seeds 9408, 9573, 9653, 9668);
  they are left out of training by the episode list. The human demos are not trimmed.
- **M, memorize, again (6 reactive demos, SmolVLA, 1000 steps, batch 8, the first run's recipe).** Bar M above is unchanged and is judged as run
  by default (the whole 50-action chunk is executed). The same checkpoint is also scored with `--n-action-steps 10` as a **diagnosis, not a pass**.
- **ACT, right tray, one run:** the reactive right-tray demos (minus the episodes above) plus the 9 human demos repeated 3 times, 40000 steps,
  batch 8, a checkpoint every 10000 steps. The checkpoint is chosen on tune seeds 9900-9999 by the score of the closed loop on the
  right tray (never on development seeds), then scored once on development seeds with the one-tray ACT bars above (30 to go on, 80 working)
  and the null checks. No scripted-only right-tray run exists, so no claim is made about the effect of the human demos.
- Held-out seeds are not used.

## Correction 2026-12-12 (afternoon): the still-stretch rule covers scripted demos only
The text above said the rule holds "for every demo source" and also that the human demos are not trimmed. Both cannot be true: all 9 kept
human demos have a still run of 9 to 26 steps in the first 100 (`env -u PYTHONPATH uv run python scripts/early_trace.py --part a --demos runs/20261212T112720Z-sort-combined --episodes 100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126 --steps 100`, exit 0; the 27 rows are the 9 human demos three times). Fixed now:
- The rule (no run over 5 steps) applies to the **scripted** demos only. The human demos are used as recorded, repeated 3 times, with their natural pauses.
- So the ACT right-tray run has human pauses in its data by design. If it stalls, the stall is not blamed on the scripted demos alone, and the result says so.
- A run on scripted-only demos (no human episodes) is the only run that can test the still-stretch idea cleanly; none is planned for the right tray yet.

## Result 2026-12-12 (afternoon): memorize on reactive demos, bar M not met
Loss ratio 0.117 (met). Closed loop on the 6 demonstration seeds: 0 of 6 at 50 actions per prediction and 0 of 6 at 10 (bar: 5 of 6, not met). No Kaggle full SmolVLA run is justified by bar M. Recorded numbers and commands are in the README memorize bullet.

## Result 2026-12-12 (evening): ACT right tray, reactive scripted + 9 human demos x3
Chosen on tune seeds by `scripts/pick_checkpoint.py` (34, 35, 31, 40 of 100 at 10k to 40k steps; step 40000). Development seeds, scored once: 42 of 100, nulls 0 and 0.
Bars as written: 30 to go on (met), 80 to call it working (not met). No scripted-only run exists: no claim about the human demonstrations. Commands and folders: README.

## Added 2026-12-12 (evening), before the next ACT run: noisy demonstrations
Values are chosen, not measured. Run B: the same recipe as the run above (ACT, right tray, 40000 steps, batch 8, seed 0, a checkpoint every 10000) with the 100 right-tray
scripted demonstrations replaced by the right-tray ones of the noisy reactive recording (5 mm noise on the expert's hand target, clean actions as labels;
`runs/20261212T163458Z-sort-demos`) and the same 9 human demonstrations repeated 3 times. Nothing else is meant to change (the corrections below list what did change).
- Checkpoint chosen on the tune seeds by `scripts/pick_checkpoint.py`; scored once on the development seeds, right tray, with the null checks.
- The only comparison is with the 42 of 100 of the run above. One score of 100 episodes has a 95% interval about 0.2 wide; the spread of the difference between two runs on the same scenes is not measured, so 15 points is a fixed decision rule chosen in advance, not an estimate: a difference
  under 15 points is not called better or worse. One seed per run: no claim about run-to-run spread.
- Still-stretch rule: the noisy scripted demos have none over 5 steps (0 of 300); the human demos are used as recorded.
- Held-out seeds are not used.

## Result 2026-12-13 (night): run B, noisy scripted demonstrations
Chosen on tune seeds by `scripts/pick_checkpoint.py` (38, 55, 38, 70 of 100 at 10k to 40k steps; step 40000). Development seeds, scored once: 61 of 100, nulls 0 and 0, held-out untouched.
Bars: 30 to go on (met), 80 to call it working (not met). Against run A (42 of 100) the gap is 19 points, over the 15-point rule written before run B, so it is called a difference; the noise, IK and episode-count changes are bundled, so no claim about which one did it.

## Added 2026-12-13 (night), before the next ACT run: run C, no human demonstrations
Values are chosen, not measured. Run C: the same export, recipe and seed as run B (ACT, right tray, 40000 steps, batch 8, seed 0, a checkpoint every 10000), trained on its 100 noisy scripted episodes only, with the 27 human entries (9 webcam demonstrations x 3) left out by skipping their seeds (`scripts/train_act_right.sh <run B export> <run B mix> 4137,4140,4141,4148,4151,4162,4165,4181,4185`).
- Checkpoint chosen on the tune seeds by `scripts/pick_checkpoint.py`; scored once on the development seeds, right tray, with the null checks (`scripts/score_act_run.sh`).
- The comparison is with run B (61 of 100 on the same development seeds). A gap under 15 points: the human demonstrations are not shown to help, the README says so. Run C 15 or more points below run B: the human demonstrations helped in this recipe, with the caveat that run C has 100 episodes against 127. Whichever way it goes, the comparison is between two recipes that differ in the data source and the data size together. Run C 15 or more points above run B: the human demonstrations hurt, again with the caveat that the two runs differ in episode count (100 against 127) as well as in data source.
- One run per recipe: no spread across training seeds is known. Held-out seeds are not used.

## Result 2026-12-13 (morning): run C, no human demonstrations
Chosen on tune seeds by `scripts/pick_checkpoint.py` (49, 49, 50, 59 of 100 at 10k to 40k steps; step 40000). Development seeds, scored once: 55 of 100, nulls 0 and 0, held-out untouched. Against run B (61) the gap is 6 points, under the 15-point rule written before the run: the human demonstrations are not shown to help in this recipe (100 against 127 episodes, one run each).

## Added 2026-12-13 (morning), before the left and middle ACT runs
Values are chosen, not measured. Runs D (left tray) and E (middle tray): the recipe of run C (ACT, 100 noisy scripted episodes of that tray from `runs/20261212T163458Z-sort-demos`, no human demonstrations, 40000 steps, batch 8, seed 0, a checkpoint every 10000), exported in one step with the other trays and selected by tray sentence (`TRAY=left bash scripts/train_act_right.sh <export> runs/20261212T163458Z-sort-demos`). Scored like run C with `TRAY=left bash scripts/score_act_run.sh <run folder>`: four tune scores, checkpoint chosen by `scripts/pick_checkpoint.py`, one dev score, null checks. Run D first, then run E, one GPU job at a time.
- Bars as before: 30 of 100 to go on, 80 to call it working. Against the earlier left-tray ACT run (13 of 100, reactive scripted, no noise) a gap of 15 or more points is called a difference; the two recipes differ in noise, IK mode and seeds together, so no single cause is named.
- The three trays are compared by their dev scores only as a description (right 55 to 61, one run each); a spread across trays under 15 points is not called a tray effect.
- A tray scoring under 30 is the end of this recipe for that tray; the next step is then the tray-input test (one policy for all trays), not more steps. Held-out seeds are not used.

## Result 2026-12-13 (midday): run D, left tray
Chosen on tune seeds by `scripts/pick_checkpoint.py` (35, 24, 29, 20 of 100 at 10k to 40k steps; step 10000). Development seeds, scored once: 36 of 100, nulls 0 and 0, held-out untouched. Go-on 30 met, working 80 not met. Against the earlier left run (13 of 100) the gap is 23 points, called a difference by the 15-point rule, with the confounds named above. Every later step scored lower on tune than step 10000 (35, then 24, 29, 20; not a steady fall); one score per step cannot separate a step effect from scoring noise.

## Result 2026-12-13 (evening): run E, middle tray
Chosen on tune seeds by `scripts/pick_checkpoint.py` (43, 40, 37, 49 of 100; step 40000). Development seeds, scored once: 49 of 100, nulls 0 and 0, held-out untouched. Go-on 30 met, working 80 not met. Trays by dev score, one run each: right 55 to 61, middle 49, left 36; the left-to-right gap is over the 15-point rule, the others are not called differences.

## Added 2026-12-13 (evening), before any trace is read: where the failed episodes stop
Values are chosen, not measured. A diagnosis, not a score: `scripts/failure_phases.py` sorts every failed episode of a traced scoring into the furthest phase it reached (thresholds in its docstring: hand within 0.04 m of the cube, both jaws on it for 3 steps in a row, cube bottom 0.03 m above its first height, cube inside the asked tray at some step). The traces come from new scorings with `--trace-out trace.json` of the chosen checkpoints on the development seeds, one per tray: right run B step 40000, left run D step 10000, middle run E step 40000 (a new scoring can differ from the saved one by the scoring noise noted above; the new success count is printed beside the phases and does not replace the saved score).
- A phase is "the main stop" for a tray when it holds at least half of that tray's failures and at least 15 episodes. What each would change: never_reached, the approach (first 60 steps; the SmolVLA finding) is the next thing to look at; reached_no_grasp, the grasp (alignment, wrist view), not the tray; grasped_not_lifted, close and lift timing or slip; lifted_not_in_tray, carrying and placing (tray geometry); in_tray_then_left, release and settling.
- No main stop: the failures are spread, no single fix is named, and the all-tray run goes ahead as planned. The same main stop on all three trays is a finding about the recipe, not about a tray.
- Dev seeds are for diagnosis only; any change made from this is tuned on the tune seeds and scored on dev as before. Held-out seeds are not used.

## Added 2026-12-13 (evening), before the all-tray run: run F, one ACT for the three trays
Values are chosen, not measured. Run F: ACT on all 300 noisy scripted episodes of the three trays together (`runs/20261213T054549Z-lerobot-export`, converted by `scripts/add_tray_state.py`), with the tray as three extra values in `observation.state` (6 to 9 values, one-hot in the order left, middle, right; at scoring the tray comes from the sentence). The same as runs C, D and E: ACT, both cameras, 40000 steps, batch 8, seed 0, a checkpoint every 10000, no human demonstrations, the same noisy recording, `scripts/train_act_right.sh` and `scripts/score_act_run.sh` with `TRAY=all`. Different: the 9-value state, three trays in one model, and 300 episodes against 100 (with the same 40000 steps, each episode is seen about a third as often). Nothing else changes; if anything else must change before the run, it is written here first.
- Scoring: the three trays on each tune checkpoint (`--seeds tune`, no `--tray`), the checkpoint with the most successes added over the three trays (`scripts/pick_checkpoint.py --tray all`), then one scoring of the development seeds, the three trays, null checks per tray.
- Reading, per tray against its one-tray run on the same development seeds (right 55, run C, the run without human demonstrations; left 36, run D; middle 49, run E): a tray 15 or more points below its one-tray run is called worse, 15 or more above is called better, anything else is not called a difference. The switch to one model for all trays is made only if every tray is at least 30 of 100 and no tray is 15 or more below its one-tray run. If one tray is under 30, one model per tray stays. The comparison is between recipes that differ in more than one thing (state, data size, number of trays), so a worse result does not say which of them hurt, and the README says so.
- Bars as before: 30 to go on, 80 to call it working, per tray. One run per recipe: no spread across training seeds. Held-out seeds are not used.

## Note 2026-12-13 (evening): checkpoints removed from runs/
At Khoi's request the intermediate checkpoints of runs A, B, C, D and E were deleted to free disk (steps 10000 to 30000 for A, B, C, E; steps 20000 and 30000 for D). Kept: the final step 40000 of every run and step 10000 of run D (the one the picker chose). Every result.json, table and console.log is kept, so the scores stand; a deleted step cannot be scored again. Also deleted: eight folders no README, BARS, script, source or test names (an old frozen-policy training, a ros2 parity copy, two browser fixtures, a Colab spike bundle, three early exports).

## Result 2026-12-13 (night): where the failed episodes stop
Traced dev scorings (65, 31, 48 of 100, nulls 0 and 0) and `scripts/failure_phases.py`: right 35 failed, of which 20 grasped but not lifted; left 69 failed, 37 grasped but not lifted; middle 52 failed, 23 grasped but not lifted and 21 lifted but not in the tray. By the rule above, grasped-but-not-lifted is the main stop for right and left; middle has no main stop (44%, under half), so the same main stop is not found on all three trays. Never reached: 0 on all three, so the approach is not the failure of this recipe. What it changes: the next look is the grasp-and-lift (close timing, slip), not the approach; the all-tray run F goes ahead as planned. The traced rescorings used the same dev seeds (60000-60099) and checkpoints as the saved scores (65 against 61, 31 against 36, 48 against 49), so the differences are scoring variation of up to 5 points, still under the 15-point rule that run F uses.

## Note 2026-12-12 (evening): scoring is not reproducible run to run
The same ACT checkpoint on the same 100 tune seeds scored 40, 47 and 38 of 100 in three identical scoring commands (README); the cause is not yet known (analysis lane running). Until it is
found, a single score is read with about 5 points of extra noise: a difference under 15 points between two policies is not called a difference, the rule fixed for run B stands. This does not
change any bar already written; it makes a score near a bar (30, 80) uncertain by that much.

## Corrections 2026-12-12 (night), from an independent review of the ACT run
- The section "Added 2026-12-12 (afternoon), before the reactive-demo runs" was written after the reactive expert check and both reactive recordings existed, and after the first reactive memorize training had started (it was restarted at 12:35 CET after a memory-gate block). What it fixed before any run it judges: the still-stretch limit for scripted demos (applied after seeing four violations in the recording), the ACT right-tray recipe and the rule for choosing a checkpoint, all before the ACT run started (14:04 CET). The tie-break of `scripts/pick_checkpoint.py` (earlier step wins) was committed after the tune scores were in; the maximum was unique, so it did not decide anything.
- Run B ("Nothing else changes") is not a pure noise test: run A trained on 98 scripted + 27 human entries = 125 episodes, run B on 100 + 27 = 127, and the scripted episodes are different seeds (reactive 9605-9705 minus two, against noisy 5363-5478 right-tray ones). A difference between the two runs mixes noise with a slightly different number of scripted episodes and different scenes; the under-15-point rule is unchanged.
- ACT run A's still-run exclusions were by seed (9653, 9668) against the original merge; re-running `scripts/train_act_right.sh` today would pick a different export (a fix is in progress).
- Run B also changes how the scripted demos are made, not only the noise: the noisy recording uses the closed-loop IK setting (resets to the observed joints, 12 iterations) because `--noise-mm` turns it on, the ordinary reactive recording does not (`src/rll/sort_demos.py:115-119`, `src/rll/sort_expert.py:245-260`; `closed_loop` false in the ordinary run.json, true in the noisy one). So a difference between A and B can come from noise, from IK, from 98 against 100 scripted episodes or from different scenes.
- The launcher `scripts/train_act_right.sh` now requires explicit export and merge arguments (commit 7d80961), so the sentence above that a fix is in progress is done.
- "Three identical scoring commands" above should read: two untraced commands (40, 38) and one with `--trace-out` (47); the flips are 15, 16 and 21 between the pairs. The 5-point figure is not an estimate the evidence supports; the three scores span 9 points.

## Added 2026-12-13 (night), before the first model run of `scripts/opening_chunks.py` (run c, SmolVLA memorize checkpoint)
Values are chosen, not measured. Run c: `env -u PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=4 memgate run 4000 -- uv run python scripts/opening_chunks.py --checkpoint runs/20261212T113513Z-sort-memorize-reactive-train/sort_memorize_reactive-train/checkpoints/last/pretrained_model --demos runs/20261212T112022Z-sort-demos --episodes 0,1,2,3,4,5 --action 10 --device cpu`, on CPU, output in a new folder `runs/<stamp>-opening-chunks/` (`command.txt`, `output.txt`). It is a diagnosis and cannot pass. It asks the policy for its first chunk on each demonstration's reset observation, executes nothing, and prints for each pair of episodes with the same tray (left 0,1; middle 2,3; right 4,5) the largest joint difference at action 10 for the policy beside the same difference in the stored demonstrations.
- Ratio policy gap / demonstration gap at least 0.5 in at least 2 of the 3 pairs: the first chunk follows the cube position (the images are used); the opening fault is then a fit or compounding problem.
- Ratio below 0.2 in at least 2 of the 3 pairs: the opening ignores the cube position; this is a reason to ask Khoi for one new memorize run with a change to the image path (an ask, not an action).
- Any other outcome: no claim.
- Three pairs, one checkpoint, one run, one action index: nothing here passes or fails SmolVLA. The thresholds are fixed now and are not changed after the numbers are seen. Runs of this command that stop before a model loads (an import error, a `memgate` refusal) are not results; their folders stay.

## Note 2026-12-13 (night): how the picker adds the three trays
For run F (`--tray all`) a checkpoint's total is the successes of the left, middle and right rows added together; each row must hold exactly the 100 tune seeds in order (the picker refuses anything else), so every total is out of 300. The checkpoint with the largest total is chosen; a tie goes to the earlier step, as for one tray. The interval printed for the total is the Wilson interval of that total out of 300. This wording was added after the run started and changes no rule.


## Result 2026-12-14 (night): run F, one ACT for the three trays
Tune scores of the all-tray model at steps 10000, 20000, 30000, 40000: 49, 213, 119 and 127 of 300; the picker chose step 20000 (`runs/20261214T031909Z-pick-checkpoint`). One saved score on the development seeds 60000-60099 at step 20000: left 63, middle 72, right 66 of 100, do-nothing 0 and random 0 on every tray, `null_problems` empty (`runs/20261214T033550Z-sort-harness/result.json`). Applying the rule written before the run, literally: every tray is at least 30 of 100 (yes), and no tray is 15 or more below its one-tray run (right 66 against 55, +11; left 63 against 36, +27; middle 72 against 49, +23), so the switch to one model for all trays is made. By the 15-point rule left and middle are called better; right is not called a difference. Bars: go-on (30) is met on all three trays; working (80) is not met on any. Caveats: one run, one training seed; the tune score moved from 49 to 213 to 119 to 127 between checkpoints, so the chosen step is one of several swings and a nearby step could differ a lot; the all-tray run has 300 episodes against 100, so the gain may come from more data and not from sharing one model; held-out seeds not used.

## Result 2026-12-14: run c (opening_chunks on the reactive memorize checkpoint)
Command as written above, run 2026-12-14 03:37 UTC on CPU, exit 0, output in `runs/20261214T033716Z-opening-chunks/` (`command.txt`, `output.txt`; the runs folder is not tracked). Printed at action 10, largest joint difference between the two episodes of a tray, policy against demonstrations (rad): left 0.235 against 0.395 (ratio 0.59), middle 0.332 against 0.707 (ratio 0.47), right 0.381 against 0.193 (ratio 1.97). Two of the three ratios are at least 0.5, so by the rule above the first chunk follows the cube position (the images are used), and the opening fault is a fit or compounding problem, not a policy that ignores the cube. The middle pair is just under 0.5 and the policy gap is below the demonstration gap in two pairs, so this says "uses the cube", not "fits it well". One run, one checkpoint, six episodes, no repeat; it does not say why the closed loop fails from step 0 (check 1: right tray never sorts up to start 40).

## Run c2 (written before the run, 2026-12-14): direction of the opening
Values are chosen, not measured. Run c measured only the size of the gap. Run c2 adds the direction: `scripts/opening_chunks.py` gets one more column, the cosine between the policy's difference vector (episode A minus episode B, the 6 joints at action 10) and the demonstrations' difference vector for the same pair. The command is the run c command with the same checkpoint, demos, episodes and action, CPU, memgate 4000, 4 threads; output in a new `runs/<stamp>-opening-chunks/` folder. It is a diagnosis and cannot pass; it is not a SmolVLA pass or fail. The cosine is printed for each pair next to the lengths; the pairs are not averaged.
- Cosine at least 0.7 in at least 2 of the 3 pairs: the first chunk moves toward the same side as the demonstrations, so run c stands and the fault comes later in the rollout.
- Cosine below 0.3 in at least 2 of the 3 pairs: the direction is not the demonstrations', and run c is weakened to "the opening depends on the picture, but not in the right way".
- Anything else: no claim.
- The right pair's demonstration gap is only 0.193 rad, so its direction is the least reliable. A result that rests on two pairs including right is weaker than one resting on left and middle, and is reported that way.
- A pair where either difference vector has length zero has no cosine. The table shows `undefined` for it, one FAIL line follows the table and the exit code is 1 (never a NaN); that pair counts as no claim, never as a pass.
- Three pairs of one checkpoint can never settle why the closed loop fails from step 0. A result only narrows where to look next.

## Result 2026-12-14: run c2 (direction of the opening)
Command as in the run c2 rule above, exit 0, output in `runs/20261214T034054Z-opening-chunks/` (`command.txt`, `output.txt`; the runs folder is not tracked). At action 10, policy gap / demonstration gap (rad) and cosine of the two difference vectors: left 0.237 / 0.395, cosine 0.77; middle 0.332 / 0.707, cosine 0.84; right 0.383 / 0.193, cosine 0.80. All three pairs are at least 0.7, including left and middle, so by the rule the first chunk moves toward the same side as the demonstrations and run c stands: the opening follows the cube and the fault comes later in the rollout. The gaps differ from run c by up to 0.002 rad (0.235, 0.332, 0.381 there), the size of the sampling noise of one CPU run; the ratios stay on the same side of 0.5. Limits as written in the rule: three pairs of one checkpoint, one run; the right pair's demonstration gap is small (0.193); this narrows where to look (later in the rollout, see check 1 and check 2) and does not say why the closed loop fails.

## Note 2026-12-14: optimizer states removed from runs/
At Khoi's yes, the `training_state/` folders (optimizer state, needed only to resume training) were deleted from the final checkpoints of runs A, B, C, D (steps 40000 and 10000), E, the old left run, the memorize-train and memorize-3000-constlr runs, and the whole act-all-dryrun folder (about 4.6 GB). Every `pretrained_model/`, result and table is kept, so scores and scoring stand; those runs cannot be resumed. Run F's own checkpoints and the reactive memorize run were not touched.

## Added 2026-12-14 (morning), before the gripper-trace rescoring: slip or opening?
Values are chosen, not measured. One traced scoring of run F's chosen checkpoint (`runs/20261213T213102Z-sort-act-all/sort-all_act-train/checkpoints/020000/pretrained_model`), `--seeds dev`, all three trays, with `--trace-out` (the trace now has `gripper_cmd`, the policy's last action value, and `gripper_pos`, the measured gripper joint, commit 07ab2db). Nothing else changes: same checkpoint, same dev seeds. Nulls must still be 0 and 0 and the score must be within 5 points per tray of the saved run (63, 72, 66), or the rescoring is not used.
Reading, per failed episode that `scripts/failure_phases.py` puts in `grasped_not_lifted`: take the first step after the first grasp where `grasp` turns false and the 5 steps before it; `gripper_cmd` mean over those 5 steps is C. Take the same quantity for every SUCCESS (the 5 steps before the grasp ends in the success at its last grasp step) and let M be the median of those and S their standard deviation. An episode is "the policy opened" if C is more than M + 3 S above (the command moved toward open); "slip" if C is within M plus or minus 3 S while `grasp` ended; the rest "no claim". The direction of open is read from the data: the command value at step 0 (jaws open at the start) is the open side. Main finding only if at least half and at least 15 of the failed episodes in this phase fall in one class; otherwise "mixed, no main cause". This explains what the policy does at release; it cannot pass or fail the working bar. One checkpoint, one run, 100 dev seeds per tray.

## Result 2026-12-14 (morning): gripper-trace rescoring of run F, the guard failed, so no finding
Command as in the rule above, exit 0, `runs/20261214T100207Z-sort-harness/` (result.json, table.txt, trace.json). Dev seeds, nulls 0 and 0: left 70, middle 77, right 66 of 100, against the saved run 63, 72, 66. The rule said the rescoring is used only if every tray is within 5 points of the saved run; left is 7 above, so the guard FAILS and, applying the rule literally, no finding is drawn from this trace. For the record only, what the two scripts print on it: `scripts/failure_phases.py` 87 failed: never reached 0, reached but no grasp 7, grasped not lifted 41, lifted not in tray 37, in tray then left 2; `scripts/grip_release.py`: 213 successes with a grasp, command before the grasp ends median -0.066 and spread 0.070; of 41 grasped-not-lifted failures, opened 10, slip 31, no claim 0 (31 of 41 is at least half and at least 15, which would read as "slip"). Not a result: the guard failed, the 5-point guard was set from three earlier rescorings (differences 4, 5, 1) and the scoring noise seen before is up to about 9 points, so the guard may simply have been too tight; changing it now, after seeing the numbers, is not allowed. A claim needs a second rescoring with a new rule written first (guard and window chosen before it runs). Separately noted: with run F the second big stop is "lifted but not in the tray" (37 of 87), so the main stop of the one-tray recipes (grasped but not lifted) is not the only one here.

## Added 2026-12-14 (midday), before the execution-horizon runs: run F step 20000, no training
Values are chosen, not measured. Cause being tested: the policy runs 100 actions (5 s) of each chunk without looking again (`n_action_steps` 100 in the checkpoint's config.json), so it cannot re-grip after a slip. One change per run, the same checkpoint (`runs/20261213T213102Z-sort-act-all/sort-all_act-train/checkpoints/020000/pretrained_model`), the tune seeds 9900-9999, the three trays in one run (`rll.sort_harness score --seeds tune`), cuda: (a) baseline, no flag, n_action_steps 100, scored again in this batch; (b) `--n-action-steps 50`; (c) 20; (d) 10; (e) `--temporal-ensemble 0.01`. Five new run folders, nulls 0 and 0 each.
Reading: a candidate counts as better only if its tune total over the three trays is at least 25 of 300 above the baseline of this batch AND no tray is more than 10 of 100 below that baseline's tray. The 25 is chosen from the known spread of the same checkpoint between scorings (the 213 of 300 checkpoint was scored once; the dev rescoring moved 7 points on one tray). If several qualify, the highest total wins; a tie goes to the larger n_action_steps. If none qualifies: "no effect of the execution horizon", and nothing is claimed about slip. If one qualifies it is scored once on the dev seeds (60000-60099, three trays, nulls) and compared per tray with both saved dev scores of this checkpoint (63/72/66 and 70/77/66): a tray is called better only if it is 15 or more points above the higher of the two. Held-out seeds are not used. Prior evidence leans weakly against a gain (README, 13/100 policy; lift/place 50 against 100). One checkpoint, tune and dev only, no claim about training.

## Amendment 2026-12-14 (midday), before any horizon run was read: the baseline is scored twice
From a peer review: five candidates against one baseline give five chances to clear 25 by luck, and the baseline of a batch is biased upward because tune already picked step 20000. Change, made before run (a) finished and before any horizon result was read: a sixth run (f) is added after (e): the baseline again, no flag (n_action_steps 100). A candidate is better only if its tune total is at least 25 of 300 above the BETTER of the two baselines (a) and (f), and no tray is more than 10 of 100 below that better baseline's tray. Everything else in the rule above stands (winner, tie, one dev scoring, 15-point reading against both saved dev scores). The temporal ensemble (e) queries the policy at every step (`temporal_ensemble_coeff` with n_action_steps 1, `tools/lerobot_policy_server.py` execution_overrides), so it is slower per episode; the result.json folder records the flag in its `command`. The CPU diagnostics (hand-to-cube offset, retry count of the demos) are done on tune seeds or on the demos, not on dev.

## Added 2026-12-14 (midday): the finish line for the ACT backup policy
Values are chosen, not measured; written now so it cannot move later. Done = one ACT configuration (one checkpoint, one serving setting, fixed before the last scoring) with a dev score of at least 80 of 100 on each of the three trays (left, middle, right), do-nothing 0/100 and random at most 2/100 on each, and then the held-out seeds 70000-70099 scored once for that configuration (three trays, same nulls), the result reported whichever way it falls. The held-out score is not used to choose anything. Short of this, the state is "go-on met (30), working not met (80)" and the search continues with one change per run and a BARS rule before each run. If a number shows 80 cannot be reached (for example the clean expert's own dev score), it goes to Khoi, it is not decided by the sessions. Fable is used only to find a solution when a step is stuck (same step fails or gives no signal twice); once found, the normal orchestration resumes.

## Added 2026-12-14 (midday), before the demo retry count and the second dev scoring
Values are chosen, not measured. (1) Second dev scoring: the final configuration is scored on dev twice (the second a fresh scoring command); it counts as passing only if BOTH scorings are at least 80 of 100 on EVERY tray, nulls 0/0 each time. Not the mean, not the better one. Only then is the held-out block scored once. (2) Retry count in the demonstrations (`scripts/demo_retries.py`, CPU, no seeds used for any score): in each of the 300 noisy episodes of `runs/20261212T163458Z-sort-demos` the stored gripper target (joint_targets column 5) is two-valued (open 1.2, closed -0.175 in the first episode; the script refuses an episode with any other value), and a close event is a step where it goes from open to closed. A retry demonstration has at least 2 close events. If the retry share is 15% or more of the 300, "the demonstrations teach failed grasps" is a live cause and run G (first-try demonstrations only, with the episode count kept by using spare noisy seeds 5400-5599) is considered; below 15% it is not. Descriptive count of the stored demonstrations, not a score.

## Result 2026-12-14 (midday): retries in the demonstrations
`env -u PYTHONPATH uv run python scripts/demo_retries.py runs/20261212T163458Z-sort-demos`, exit 0: 300 episodes (the noisy recording run F trained on), 106 with at least 2 close events (35.3%). The same count on the 300 clean scripted demonstrations of the first sorting set (`runs/20261211T134605Z-sort-demos`): 0 of 300 (0.0%), and on the 6 reactive demonstrations (`runs/20261212T112022Z-sort-demos`): 1 of 6. By the rule above (15% or more) "the demonstrations teach failed grasps" is a live cause, and run G (first-try demonstrations only) is considered. What this does not show: that the policy copies the retries, or that they cause the lost grips. It shows that the noise makes the expert fail a grasp and retry in about a third of the stored demonstrations, while the stored labels are the clean action. One recording, descriptive.

## Added 2026-12-14 (midday), before run G: ACT on the first-try demonstrations only
Values are chosen, not measured. Run G = run F's recipe with one change: the 106 demonstrations that close the gripper at least twice (list: `env -u PYTHONPATH uv run python scripts/demo_retries.py --seeds runs/20261212T163458Z-sort-demos`) are skipped through the third argument of `scripts/train_act_right.sh` (`TRAY=all`, the same tray-state export, 40000 steps, batch 8, seed 0, a checkpoint every 10000). Left 68, middle 56, right 70 = 194 episodes remain, against 300. This is bundled: fewer episodes (so about 7.4 passes over each episode at 40000 steps, against 4.8) and no retries; a change in score cannot be assigned to the retries alone, and the bundling is stated with the result. Scoring: as run F (`TRAY=all bash scripts/score_act_run.sh`, tune 4 checkpoints, the picker, one dev scoring), serving at the setting the horizon batch shows to be best (or the default 100 if none qualifies).
Reading: G is called better than F only if its chosen-step tune total is at least 25 of 300 above F's chosen-step tune total at the same serving setting (F: 213 of 300 at step 20000 with the default; the horizon batch scores it two more times at the default), and no tray is more than 10 of 100 below F's tray. Both pick the best of four checkpoints, so the winner's curse is the same on both sides. If G is not better: "the retries do not explain the gap in this bundle", no more. If G is better it goes to the two dev scorings of the finish line. Not started before the horizon runs end (one GPU job at a time).

## Amendment 2026-12-14 (midday), before run G started: how run G is compared (peer review)
(1) The plan changed from "keep 300 episodes with spare noisy seeds" to "train on the 194 first-try episodes, no new recording", to avoid a new seed block and a recording step; fewer episodes and no retries therefore cannot be separated. (2) Three things change at once: 194 against 300 episodes, about 7.4 against 4.8 passes per episode at 40000 steps, and no retries. An effect could come from the pass count alone; there is no free control, because checkpoints exist only at 10000-step intervals (no step near 26000). (3) Reference numbers: F's reference is the MEAN of its three tune scorings of step 20000 at the same serving setting (the original 213 of 300 and the two baseline runs (a) and (f) of the horizon batch); G's number is the mean of two tune scorings of G's picked checkpoint (the picker's scoring and one more, same command), so G's pick is not credited with its own luck. G is called better only if its mean is at least 25 of 300 above F's mean and no tray (also as means) is more than 10 of 100 below F's tray. (4) G is scored at ONE serving setting, fixed before any G score is read: the horizon winner if one qualifies by the rule above, else the default 100. (5) Tune decides between F and G; dev is not used to choose, only to test the winner, with the two dev scorings of the finish line.

## Result 2026-12-14 (afternoon): execution horizon, no effect claimed
Six tune scorings of run F step 20000 (`runs/20261213T213102Z-sort-act-all/.../checkpoints/020000`), 3 trays x 100 tune seeds, nulls 0 and 0 each. Command `env -u PYTHONPATH uv run python scripts/horizon_verdict.py a=runs/20261214T102707Z-sort-harness b50=runs/20261214T104524Z-sort-harness c20=runs/20261214T110607Z-sort-harness d10=runs/20261214T113015Z-sort-harness e=runs/20261214T122848Z-sort-harness f=runs/20261214T133004Z-sort-harness --baselines a,f`, exit 0. Totals of 300: baseline a 197, baseline f 205 (differ by 8, no noise warning), n_action_steps 50: 162, 20: 115, 10: 73, temporal ensemble 0.01: 78. No candidate is better by the rule; the sentence the rule allows: no effect of the execution horizon is claimed. For the record only, not a finding: every shorter setting scored below the baselines, by 43 to 132 of 300. Serving for run G stays at the default 100. F's reference for run G is the mean of its three tune scorings of step 20000: (213 + 197 + 205) / 3 = 205 of 300.

## Added 2026-12-14 (afternoon), before any run G score exists: how run G is scored and what each outcome means
Values are chosen, not measured. (1) Scoring by hand, not with the dev scoring at the end of `scripts/score_act_run.sh`, so that dev stays unread until the tune comparison is done: the script's own commands, in order: tune seeds on each of G's four checkpoints (`TRAY=all`, `--seeds tune`, default serving, memgate 4000), `scripts/pick_checkpoint.py` on the four results, then one more tune scoring of the picked checkpoint (same command). About 17 minutes per scoring, so about 85 minutes in all (an earlier note of "about 40 minutes" counted too little). (2) Comparison exactly as in the amendment before run G: G's number is the mean of the two tune scorings of its picked checkpoint, F's reference is 205 of 300 (mean of 213, 197, 205); G is better only if its mean is at least 25 above 205 (that is, at least 230 of 300) and no tray mean is more than 10 below F's tray means. Nulls (do-nothing 0, random at most 2 per tray) must pass in every scoring, or the scoring does not count. (3) Outcomes. Better: two dev scorings of G's picked checkpoint (the finish line); the first dev scoring is read per tray against F's dev scores 63/72/66 and 70/77/66 (a tray counts better only if 15 above the higher). Not better: the sentence "the retries do not explain the gap in this bundle", no dev scoring of G, and the next candidate is the lower-noise first-try demonstrations (needs a new seed block and its own rule first). Either way no claim about why. (4) What this means for a video of the ACT sorting: the clip uses the best configuration by this rule, run F step 20000 if G is not better; it shows episodes from a seed list written before rendering, successes and failures both, and whether an ACT clip fits the plan for a single VLA video is Khoi's decision, not made here.

## Amendment 2026-12-14 (afternoon), before any run G score exists: fresh scorings on both sides (peer review); this replaces the numbers in the two earlier run G comparison texts
(a) The picker's scoring is the best of four checkpoints and carries luck, so it is left out of both numbers. G's number = the mean of two FRESH tune scorings of G's picked checkpoint (the picker's scoring is read only to choose the step, so the scoring count is four for picking, then two fresh, about 100 minutes in all). F's reference = the mean of its two fresh baseline scorings of step 20000, 197 and 205, so 201 of 300 (its 213 was the scoring that chose the step and is left out). G is better on tune only if its mean is at least 25 above 201 (at least 226 of 300) and no tray mean is more than 10 below F's tray mean (F tray means: left 62, middle 73.5, right 65.5). (b) "G better than F" is claimed only if, in addition, the first dev scoring of G's picked checkpoint is, per tray, at least 15 above the higher of F's dev scores (70/77/66 higher per tray); if dev does not confirm, the sentence is "better on tune only, not confirmed on dev". (c) G has 68, 56, 70 episodes per tray against about 100 each for F; a change on one tray cannot be told apart from its episode count, and this is said in the result next to the bundle sentence. (d) The picker is the same script (`scripts/pick_checkpoint.py`), and the chosen step is written down before the two fresh scorings are read. (e) Reading of the horizon result, one clause added: shorter settings scored lower by more than the 16-point spread of the same checkpoint's scorings (213, 197, 205); that is not a finding about slip.

## Amendment 2026-12-14 (afternoon), before any run G score exists: what is superseded and how a mixed result is worded (peer review)
(1) SUPERSEDED by the amendment "fresh scorings on both sides": in "how run G is scored and what each outcome means", the reference 205, the threshold 230 of 300 and "one more tune scoring of the picked checkpoint" (the picker's scoring in the mean). The valid numbers are: F reference 201 (two fresh baselines), G needs a mean of two fresh scorings of at least 226 of 300, picker's scoring not in the mean. (2) "G better than F" is claimed only if ALL THREE trays of the first dev scoring are at least 15 above the higher of F's dev scores, that is at least 85, 92 and 81 of 100 (left, middle, right). If only some trays confirm, the sentence is "mixed: tray(s) X confirmed, Y not; no claim of better"; if none confirm, "better on tune only, not confirmed on dev". (3) A tray whose tune mean is lower than F's tray mean by any amount is named next to the tune result, and the tune result is then worded "better on tune, with tray X lower", not "better". (4) A scoring whose null checks fail is rerun once; both are reported; no scoring is dropped without being reported. (5) Said so it is not read away: the picked checkpoint was chosen on the same tune seeds as the fresh scorings, a selection bias of the same kind as on F's side (197 and 205 were scored on the seeds that chose step 20000).

## Result 2026-12-14 (evening): run G (first-try demonstrations only), not better by the rule
Training: `runs/20261214T133015Z-sort-act-all` (194 first-try episodes, 40000 steps; the console.log ends with "End of training"). Four tune scorings (3 trays x 100 tune seeds 9900-9999, nulls 0/100 and 0/100 in every one), read with `cat runs/<folder>/table.txt` (exit 0 each): step 10000 `runs/20261214T183628Z-sort-harness` 11/10/10 = 31 of 300; step 20000 `runs/20261214T185543Z-sort-harness` 1/1/0 = 2; step 30000 `runs/20261214T191409Z-sort-harness` 16/20/19 = 55; step 40000 `runs/20261214T193420Z-sort-harness` 1/1/0 = 2. Picker (`env -u PYTHONPATH uv run python scripts/pick_checkpoint.py --results <the four folders in step order> --tray all`, exit 0, folder `runs/20261214T193421Z-pick-checkpoint`): chosen step 30000, written down before the fresh scorings were read. Two fresh tune scorings of step 30000: `runs/20261214T195417Z-sort-harness` 18/16/17 = 51 and `runs/20261214T201356Z-sort-harness` 18/19/17 = 54, nulls 0 and 0 in both. Mean 52.5 of 300; tray means 18/17.5/17. The rule needed a mean of at least 226 and no tray mean more than 10 below F's 62/73.5/65.5 (F reference 201). Result: not better, by a wide margin (all three trays are 44 or more below F's tray means). No dev scoring of G is made and no held-out seed was read. Stated as the rule says: in this bundle (194 episodes instead of 300, no retries, about 8 passes over the data instead of 4.4) the retries do not explain the gap; the cause is not separated and no cause is claimed. Steps 20000 and 40000 each scored 2 of 300 (1/1/0); that pattern is not explained either. The scoring sequence ran from a scratch script that only chains the commands listed in the amendment "how run G is scored"; the numbers above come from the result folders, not from the script.

## Added 2026-12-14 (evening), before the VQ-BeT probe: speed and memory, nothing scored
Values are chosen, not measured. Probe = 200 training steps of `docs/research/train_vqbet_draft.sh`-style command (TRAY=all, tray-state export `runs/20261213T204702Z-tray-state`,
all 300 episodes, started.txt `episodes` must hold exactly 300 indexes), crop 216x288, batch 8, seed 0, GPU free, memgate 4000, with `--policy.n_vqvae_training_steps=100` (a probe-only change, stated) so that 100 steps run in the VQ-VAE phase and 100 in the transformer phase; the readings cover both phases. Reading: it passes if it ends exit 0, loss is finite, no out-of-memory, and the GPU total `memory.used` of nvidia-smi (sampled every second during the probe; the desktop holds about 661 MiB with no job) stays at most 3891 MiB (3.8 GB of the 4096 MiB card). If it is above or the trainer runs out of memory, ONE retry at batch 4 (stated as a change); above again: VQ-BeT is "does not fit the local GPU", nothing else is claimed and Diffusion/Kaggle is the

## Amendment 2026-12-14 (evening), after the first probe attempt exited 1: VQ-BeT takes one camera
`runs/20261214T201905Z-sort-vqbet-all/console.log` (exit 1, before any training step): LeRobot 0.7.0 VQ-BeT raises "You must provide only one image among the inputs" (`configuration_vqbet.py`, `validate_features`); run F's recipe feeds two cameras (front and wrist). This is not a memory result: the probe rule above is unchanged and its one retry at batch 4 is not used. The probe is repeated with the front camera only (the wrist camera is left out of `--policy.input_features`; the dataset is unchanged). This is a change of the recipe, stated with any VQ-BeT result: run H differs from run F in policy, one camera, crop, batch size and steps, so a difference cannot be put on any one of them. Values are chosen, not measured; the front camera is chosen because it shows all three trays, not because it scored better.

## Added 2026-12-14 (evening), after the VQ-BeT probe, before run H: probe result, STEPS, how run H is scored
Probe (command `TRAY=all STEPS=200 VQ_STEPS=100 bash train_vqbet_draft.sh runs/20261213T204702Z-tray-state runs/20261212T163458Z-sort-demos`, REPO line fixed to the repo root, front camera only, folder `runs/20261214T202059Z-sort-vqbet-all`, exit 0, no NaN in the log, memgate 4000): peak GPU memory.used 2964 MiB of the 3891 limit (sampler `probe_monitor_draft.sh`, 60 samples, 1 per second), peak trainer RSS 3477 MiB; about 0.16 s/step in the VQ-VAE phase (steps 50 to 100) and about 0.35 s/step in the transformer phase (steps 110 to 150), read from the progress bar in console.log; the first step took 13.8 s (start-up). The probe passes.
Derived by the rule: memgate MB for run H = 3477 x 1.25 = 4346, so 4350. STEPS = floor(21600 s / 0.35 s) = 61714, rounded down to a multiple of 10000 = 60000 (20000 VQ-VAE steps about 55 min, 40000 transformer steps about 3.9 h). Checkpoints every 10000; candidates after step 20000: 30000, 40000, 50000, 60000 (4).
Run H = run F's data (300 noisy episodes, tray as 3 extra state values) with VQ-BeT, front camera only, crop 216x288, batch 8, 60000 steps, seed 0. Bundle: policy, one camera, crop, steps; a difference cannot be put on any one of them. The first-try-only demonstrations (run G) are not used. Values are chosen, not measured.
Scoring by hand, as run G: tune seeds (9900-9999, `TRAY=all`, `--seeds tune`, default serving of VQ-BeT with its own queue, no flag changed) on each of the 4 candidates, `scripts/pick_checkpoint.py`, then TWO fresh tune scorings of the picked checkpoint (the picker's scoring not in the mean). Dev is not read before this comparison. Nulls: do-nothing 0 and random at most 2 per tray in every scoring, or the scoring is rerun once and both are reported.
Reading: go-on 30 per tray (of 100 tune); H "better than F" on tune only if the mean of the two fresh scorings is at least 226 of 300 (F reference 201) and no tray mean is more than 10 below F's (62/73.5/65.5); then the first dev scoring per tray against F's 63/72/66 and 70/77/66, better only if all three trays are at least 85/92/81; mixed and "tune only" wording as in the 2026-12-14 amendment; a tray lower on tune is named; a second dev scoring before any claim, then the finish line. Selection bias: the picked checkpoint was chosen on the same tune seeds as the fresh scorings. Outcomes on tune (mean of the two fresh scorings, per tray): below 30 on ANY tray: "VQ-BeT in this bundle does not reach go-on on tray X", no dev scoring, no reason claimed. At or above 30 on ALL trays but not better than F (mean below 226 of 300, or a tray mean more than 10 below F's): "VQ-BeT in this bundle reaches go-on but is not better than run F", no dev scoring, no cause claimed. Better on tune: the dev steps above. Held-out seeds are not used here.

## Amendment 2026-12-14 (evening), before any run H score exists: seed blocks named
Run H rule above: tune seeds 9900-9999 (`SORT_TUNE_SEEDS`), dev seeds 60000-60099 (first and second dev scoring), held-out 70000-70099 not used for run H. Comparison numbers: tune bar 226 of 300 against F's reference 201 (the two fresh baselines, as in the run G amendment); dev bars 85/92/81 against F's 63/72/66 and 70/77/66. The launcher for run H retries while memgate blocks, without a time cap, and never lowers the 4350 MB.

## Added 2026-12-14 (night), before any recording or training: run I (ACT, 2 mm noise, first-try demonstrations only), how it is recorded, scored and read
Values are chosen, not measured. Question: does ACT trained on first-try demonstrations with less action noise do at least as well as run F (5 mm noise, retries included)? Run G (first-try only, 5 mm, 194 episodes) scored 52.5 of 300 on tune; run I changes the noise and the episode count together with the retry filter, so a difference between I and F cannot be put on one of them.
(1) Recording: seed block LOWNOISE_SORT_DEMO_SEEDS 5600-5999 (400 seeds, test `tests/test_seed_blocks.py::test_lownoise_sort_seeds_are_reserved_and_disjoint`), `--noise-mm 2`, scripted expert as run F's data. An episode is kept only if it succeeds in the simulator AND has fewer than two gripper closes (`joint_targets[:, 5]` open-to-closed transitions, the same count as `scripts/demo_retries.py`). The recorder writes the number of seeds tried, kept and dropped to its result file. Recording stops when 300 kept episodes exist (100 per tray) or the 400 seeds are used up. If fewer than 240 are kept (80 per tray), run I is not trained and the count is reported as the result. Seeds are never replaced by seeds from another block.
(2) Training: run F's recipe unchanged (ACT, 40000 steps, tray as 3 extra state values, 2 cameras, chunk 100), checkpoints every 10000; candidates 10000-40000 as for run G.
(3) Scoring by hand, as run G: tune seeds (9900-9999) on each of the 4 candidates, `scripts/pick_checkpoint.py --tray all`, the picked step written down, then TWO fresh tune scorings of the picked checkpoint (the picker's scoring not in the mean). Dev is not read before this comparison. Nulls: do-nothing 0 and random at most 2 per tray in every scoring, or the scoring is rerun once and both are reported.
(4) Reading, as run G: I is "better than F" on tune only if the mean of the two fresh scorings is at least 226 of 300 (F reference 201) and no tray mean is more than 10 below F's 62/73.5/65.5. Then the first dev scoring (`--seeds dev`) against F's 63/72/66 and 70/77/66: better only if all three trays are at least 85/92/81; mixed and "tune only" wording as in the 2026-12-14 amendment; a lower tray is named. If the mean is at least 90 of 300 (30 per tray) but below 226: "reaches go-on, not better than run F", no dev scoring. If below 90: "less noise with first-try demonstrations does not reach go-on in this bundle", no cause claimed, and no further demonstration change is tried on ACT; run F stays the sorting demo. Held-out seeds are not used here. Selection bias: the picked checkpoint was chosen on the same tune seeds as the fresh scorings.
(5) GPU: after run H (VQ-BeT) and its scoring, one heavy job at a time, memgate sizes as for run F and G.

## Amendment 2026-12-15 (morning), run H was stopped and is resumed: how it is worded
Run H (`runs/20261214T202314Z-sort-vqbet-all`) was stopped by Khoi at the night stop (the computer had run three days), at about step 20500, after the step 20000 checkpoint was saved (the end of the VQ-VAE phase; `checkpoints/020000/training_state/training_step.json` reads step 20000). No score of run H exists yet. It is resumed from checkpoint 020000 with LeRobot's `--config_path=<checkpoint>/pretrained_model/train_config.json --resume=true`, same output folder, same data, 60000 steps, memgate 4350 MB unchanged. The steps between 20000 and about 20500 are trained again. Any run H result states that the run was stopped and resumed once. A resume can differ from an uninterrupted run (data order and random state are not guaranteed identical), so no difference to an uninterrupted run is claimed or excluded. The scoring rule above is unchanged.

## Amendment 2026-12-15 (morning), before any run I recording: per-tray counts and a per-tray floor
Values are chosen, not measured; the 80 below is a floor fixed now, before any run I data exists, not chosen from results. The recorder fills the trays in the order left, middle, right from one shared block of 400 seeds, so a low first-try rate would leave the last tray short while the total still looks fine. Added to the run I rule (section 1): (a) the result reports the kept count per tray, next to the tried, kept and dropped counts; (b) recording stops at 300 kept or when the 400 seeds are used up, whichever comes first (unchanged); (c) fewer than 240 kept in total means run I is not trained (unchanged); (d) NEW: a tray with fewer than 80 kept also means run I is not trained, and the per-tray counts are reported as the result. Nothing else in the run I rule changes.

## Amendment 2026-12-15 (morning), before any run H score exists: run H is scored with `--one-camera front`
Found while preparing the scoring commands (not from a score): `rll.sort_harness score` refuses any checkpoint that is not fed both cameras (`_need_both_cameras`, before the first episode), and `check` re-checks it. Run H is trained on the front camera only (amendment "VQ-BeT takes one camera"), so every run H scoring would have stopped with "must be fed the cameras front, wrist". The run H rule did not account for this. Change: a flag `--one-camera front` on `score`; it accepts only a checkpoint fed exactly the front camera, writes `one_camera` into result.json, and `check` then requires that same feed. Without the flag a front-only checkpoint is still refused and a two-camera result is checked as before (a result file from before the flag has no `one_camera` key and is read as two cameras). The scoring rule, seeds, nulls and bars of run H are unchanged; only the flag is added to each run H scoring command. The wrist camera is not fed to the checkpoint and is still rendered by the harness (it is not used by this policy), so run H and run F see the same scene and differ in the cameras the policy reads, which is part of the stated bundle.

## Result 2026-12-15: run H (VQ-BeT, front camera only) reaches go-on but is not better than run F, by the rule
Training: `runs/20261214T202314Z-sort-vqbet-all`, 60000 steps, "End of training", exit 0. The run was stopped once by Khoi at the night stop (about step 20500, after the step 20000 checkpoint) and resumed from that checkpoint on 2026-12-15 (amendment above); a resume is not guaranteed identical to an uninterrupted run. All scorings used `--one-camera front` (amendment above; the wrist camera is not fed to the policy). Four tune scorings (3 trays x tune seeds 9900-9999, nulls 0/100 and 0/100 on every tray, "null checks: pass" in each), read with `cat runs/<folder>/table.txt` (exit 0 each): step 30000 `runs/20261215T140955Z-sort-harness` 1/1/3 = 5 of 300; 40000 `runs/20261215T143616Z-sort-harness` 2/5/2 = 9; 50000 `runs/20261215T150241Z-sort-harness` 12/16/11 = 39; 60000 `runs/20261215T152332Z-sort-harness` 51/48/60 = 159. Picker (`env -u PYTHONPATH uv run python scripts/pick_checkpoint.py --results <the four folders in step order> --tray all`, exit 0, folder `runs/20261215T152425Z-pick-checkpoint`, `"chosen_step": 60000`): written down before the fresh scorings were read. Two fresh tune scorings of step 60000: `runs/20261215T154507Z-sort-harness` 50/50/63 = 163 and `runs/20261215T160526Z-sort-harness` 53/56/65 = 174, nulls 0 and 0 in both. Mean 168.5 of 300; tray means 51.5/53/64.
Reading by the rule: go-on (30 per tray) is met on all three trays. "Better than F" needed a mean of at least 226 of 300 (F reference 201) and no tray mean more than 10 below F's 62/73.5/65.5: the mean is 168.5, 32.5 below F's reference, and the left (10.5 below) and middle (20.5 below) tray means are more than 10 below F's (right is 1.5 below). Result: "VQ-BeT in this bundle reaches go-on but is not better than run F". No dev scoring is made and no held-out seed was read. No cause is claimed: run H differs from run F in policy, one camera, crop, batch size and steps, and in the stop and resume. Stated, not acted on: step 60000 is the last checkpoint, so the picker had no later step, and the tune score was still rising (5, 9, 39, 159 of 300 at steps 30000 to 60000); a longer VQ-BeT run would be a new run with its own rule written first. The scoring sequence ran from two scratch scripts that only chain the commands listed in the run H amendments; the numbers above come from the result folders.
