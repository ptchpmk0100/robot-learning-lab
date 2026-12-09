# Architecture: a language-conditioned policy in the closed loop

One control step at 20 steps per second. The policy sees the camera image, the six joint positions and a sentence; the
simulator, not the policy, says whether the task was done. Every box that names code names a file (and where it can, a
symbol in it), and `tools/check_diagram.py` fails if one does not exist.

```mermaid
flowchart LR
    S["Task sentence<br>one of three paraphrases<br>`src/rll/tasks.py::TASKS`"]
    I["Camera image 96x128x3<br>rendered by the simulator<br>`vendor/teleop-il/src/teleop_il/env.py::render`"]
    Q["Joint state, six numbers<br>`src/rll/policy_harness.py::score_cell`"]
    W["Pipe to the policy process<br>`src/rll/pipe_policy.py::PipePolicy`<br>`src/rll/policy_wire.py::encode_request`"]
    P["Policy: ACT or SmolVLA<br>LeRobot 0.7.0, own environment<br>`tools/lerobot_policy_server.py`"]
    C["Action chunk<br>queued by the policy, one action used per step"]
    T["Joint targets, six numbers"]
    M["Simulator: MuJoCo SO-101<br>`vendor/teleop-il/src/teleop_il/env.py::Env`<br>`src/rll/place.py::PlaceEnv`"]
    K["Independent checker<br>success read from simulator state<br>`vendor/teleop-il/src/teleop_il/env.py::success`<br>null policies: `src/rll/gate.py::null_counts`"]
    R["Run folder: result.json, table.txt, videos<br>`runs/`<br>`src/rll/run_folder.py`"]
    S --> W
    I --> W
    Q --> W
    W --> P
    P --> C
    C -->|first queued action| T
    T --> M
    M --> I
    M --> Q
    M --> K
    K --> R
```

## How to read it

- The harness (`score_cell`) runs one episode per seed. It builds the observation from the simulator, calls the policy, applies the
  six joint targets, and after the episode reads success from the simulator.
- LeRobot needs numpy below 2.3 and the main environment has 2.5, so the policy runs in `tools/lerobot_check` behind a pipe. The pipe
  carries the sentence, the image and the state one way and six numbers the other; a bad reply is a loud failure, not an action.
- The policy returns a chunk of actions and LeRobot hands them out one per step. The harness never sees the chunk.
- The null policies (do-nothing, random) go through the same path and must score 0 and at most 2 of 100, or the run exits 1.

## Named blocks of the two policies

The names below come from the pinned LeRobot 0.7.0 source in `tools/lerobot_check/.venv` (that folder is not committed, so this
table is checked on a machine that has run `uv sync` there). ACT is a conditional variational autoencoder with a transformer;
SmolVLA is a small vision-language model plus a separate action expert that predicts the chunk by flow matching.

<!-- arch-blocks -->
| block | file | name |
|---|---|---|
| ACT policy wrapper | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py` | ACTPolicy |
| ACT transformer encoder | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py` | ACTEncoder |
| ACT transformer decoder | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py` | ACTDecoder |
| SmolVLA policy wrapper | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | SmolVLAPolicy |
| SmolVLA flow-matching head | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | VLAFlowMatching |
| SmolVLA vision-language model with action expert | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | vlm_with_expert |
| SmolVLA state projection | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | state_proj |
| SmolVLA action in projection | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | action_in_proj |
| SmolVLA action out projection | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | action_out_proj |
| SmolVLA chunk length (config) | `tools/lerobot_check/.venv/lib/python3.12/site-packages/lerobot/policies/smolvla/modeling_smolvla.py` | chunk_size |
<!-- /arch-blocks -->

## Check

```
env -u PYTHONPATH uv run python tools/check_diagram.py docs/ARCHITECTURE.md
```
