# Failure and fix log

Each row is one thing that broke and the commit that fixed it: the symptom, where the evidence is, the cause, the fix commit and
the command that checks it again. `tools/check_fixlog.py` checks every row against git and the folder tree: the commit must exist and
be in the history of HEAD, the evidence paths and the re-check files must exist, and the fix commit must have changed a file the
re-check names. New rows are added when a fix is made, not at the end of the project. Seeded from the repo's FIX commits.

<!-- fixlog -->
| id | symptom | evidence | cause | fix commit | re-check |
|---|---|---|---|---|---|
| F1 | A new test that image policies see the same picture under `noise` and `delay` passed in a plain script and failed under pytest | `scripts/render_repeatability.py` | Two EGL renders of one simulator state differ by one gray level at a few pixels, and not on every try; the older exact-equality image test had passed by luck | `4c33c7b` | `env -u PYTHONPATH uv run pytest tests/test_policy_harness.py -q` |
| F2 | `check` printed a traceback for `--trials 0` and an unwritable runs folder, and `compare` for a deeply nested file; it also accepted a seed listed twice and a policy compared with itself | `runs/20261124T142513Z-sequential-check` | The malformed-input and same-seed rules were not enforced, and two wrong-winner tests measured 0.0000 so they could not fail | `bf423ac` | `env -u PYTHONPATH uv run pytest tests/test_sequential.py -q` |
| F3 | The progress metrics reported "limit hits" and "slips" that read as many events | `runs/20261124T141901Z-progress-metrics` | It was one joint (wrist_flex) pinned at its upper bound for about half of each expert episode; the slips on random actions were knocked cubes; a missing policy file raised a traceback | `35436fa` | `env -u PYTHONPATH uv run pytest tests/test_progress_metrics.py -q` |
| F4 | A 16-bit PNG made both calibration commands raise `cv2.error`, and a four-channel image was silently read as "no board" | `tests/test_calibration.py` | Images were read in several places with no check on bit depth, size or channels | `5855b3d` | `env -u PYTHONPATH uv run pytest tests/test_calibration.py tests/test_marker_tracking.py -q` |
| F5 | The plan's "ONNX within 1e-4 of PyTorch" clause had no test, and the driver's exit 1 on a failed request was claimed and never measured | `tests/test_browser_check.py` | The browser network had been compared with ONNX Runtime only, and the failing request path had no test that removed a fixture | `6e17a1c` | `env -u PYTHONPATH uv run pytest tests/test_browser_check.py tests/test_browser_parity.py -q` |
| F6 | `compare` raised a `TypeError` for a seed that is not an integer and a `KeyError` for a seed with no start position; clean-looking data from a fault-injected run could pass | `tests/test_browser_compare.py` | The malformed-file cases were not handled, and the `fault` field of `results.json` was never read | `6713751` | `env -u PYTHONPATH uv run pytest tests/test_browser_compare.py -q` |
| F7 | The calibration paragraph's numbers (0.171 px, principal point 3.58 px) no longer reproduced, and the cube-tracking medians came from an unnamed aggregation | `runs/20261124T113735Z-calibration-synthetic` | `render_views` was refactored after the numbers were taken; the aggregation was a scratch script | `90386b1` | `env -u PYTHONPATH uv run python scripts/cube_tracking_summary.py runs/20261124T112251Z-cube-tracking` |
| F8 | `check_bars_first` printed FAIL on the real `runs/` folder, so it could not pass on the repository it was written for | `tests/test_check_bars_first.py` | It read every `runs/*/result.json` as a harness result, and 53 of them are other kinds (stress scores, gates); its tests used only harness-shaped files | `25a701b` | `env -u PYTHONPATH uv run pytest tests/test_check_bars_first.py -q` |
| F9 | The closed-loop place image had no target marker (0 marker pixels where the target is), so an image policy in the S1/A2 harness could not see where to place | `src/rll/place.py` | `PlaceEnv.render()` inherited the foundation's render, whose scratch state copy carries qpos and qvel only; the marker is a mocap body, so the copy kept the model's default marker position | `930a071` | `env -u PYTHONPATH uv run pytest tests/test_place_env.py -q` |
| F10 | The first trained ACT checkpoint crashed the harness with `MemoryError`, and a GPU-trained checkpoint would not load on a CPU-only machine | `tests/test_policy_server_hygiene.py` | LeRobot prints `Loading weights from local directory` on the server's stdout, which carries the framed replies (its first 8 bytes read as a length of about 2e19); a checkpoint trained on a GPU saves `device: cuda` in its preprocessor; the random-weight test checkpoint showed neither | `a30f66a` | `env -u PYTHONPATH uv run pytest tests/test_policy_server_hygiene.py tests/test_pipe_policy.py -q` |
| F11 | Two fully trained 20000-step ACT runs were recorded as `steps_done` 800 with the loss of step 800 (2.381 and 2.246, against 0.231 and 0.129 in the log), and the checker would have failed both | `runs/20261209T161110Z-colab-act-core/lift_act_100.json` | LeRobot prints `step:800` below a thousand and `step:19K`, `step:20K` above; the parser matched plain digits only, and the 8-step local run never reached 1000 | `ce8e132` | `env -u PYTHONPATH uv run pytest tests/test_colab_train.py tests/test_train_summary.py -q` (`tests/test_colab_train.py`) |
<!-- /fixlog -->

The commit message of `96ea5aa` still carries the old 3.58 px; `90386b1` corrects it. History is not rewritten.

## Check

```
env -u PYTHONPATH uv run python tools/check_fixlog.py docs/FIXLOG.md
```
