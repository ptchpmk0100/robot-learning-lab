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
