"""Exercise the stored trace and input validation with synthetic demonstrations."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "early_trace.py"
SPEC = importlib.util.spec_from_file_location("early_trace", SCRIPT)
early_trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(early_trace)


def write_tasks(folder, **overrides):
    entry = {"seed": 9400, "file": "episode_00000.npz", "sentence": "Put the green cube in the left tray."}
    entry.update(overrides)
    (folder / "tasks.json").write_text(json.dumps({"episodes": [entry]}))


def write_demo(folder, joint_moves, action_moves):
    write_tasks(folder)
    dataset = folder / "dataset"
    dataset.mkdir()
    qpos = np.zeros((len(joint_moves) + 1, 7))
    qpos[1:, 0] = np.cumsum(joint_moves)
    qpos[:, 6] = np.arange(len(qpos))
    targets = np.zeros((len(action_moves) + 1, 6))
    targets[1:, 5] = np.cumsum(action_moves)
    np.savez(dataset / "episode_00000.npz", qpos=qpos, qvel=np.zeros_like(qpos), joint_targets=targets)


def run(demos, *args, part="a"):
    return early_trace.main(["--demos", str(demos), "--episodes", "0", "--part", part, *args])


def assert_clean_fail(code, capsys):
    captured = capsys.readouterr()
    assert code == 1
    lines = captured.out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("FAIL:")
    assert "Traceback" not in captured.out
    assert captured.err == ""
    return lines[0]


def test_stored_trace_finds_the_longest_hidden_window(tmp_path, capsys):
    write_demo(tmp_path, [0.01, 0, 0, 0, 0.01, 0, 0.01], [0.01, 0.01, 0.01, 0.01, 0, 0.01, 0.01])

    assert run(tmp_path, "--steps", "7") == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "episode 0 seed 9400 tray left: longest still run 3 (first step 1, last step 3), longest hidden run 3 (first step 1, last step 3), "
        "hidden steps 4, stored descent proxy 4\n"
        "0 of 1 episodes have a still run longer than 5 steps in the first 7: []\n"
    )
    assert captured.err == ""


def test_descent_proxy_includes_transition_out_of_the_last_still_row(tmp_path, capsys):
    write_demo(tmp_path, [0.01, 0, 0, 0.01], [0, 0, 0.01, 0])

    assert run(tmp_path, "--steps", "4") == 0
    assert "stored descent proxy 3\n" in capsys.readouterr().out


def test_stored_trace_reports_zero_hidden_steps_for_a_moving_arm(tmp_path, capsys):
    write_demo(tmp_path, [0.01] * 4, [0.01] * 4)

    assert run(tmp_path, "--steps", "4") == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "episode 0 seed 9400 tray left: longest still run none, longest hidden run 0 (first step none, last step none), "
        "hidden steps 0, stored descent proxy never\n"
        "0 of 1 episodes have a still run longer than 5 steps in the first 4: []\n"
    )
    assert captured.err == ""


def test_fails_cleanly_on_a_missing_demo_folder(tmp_path, capsys):
    assert_clean_fail(run(tmp_path / "missing"), capsys)


def test_fails_cleanly_when_tasks_are_not_json(tmp_path, capsys):
    (tmp_path / "tasks.json").write_text("no JSON here\n")
    assert_clean_fail(run(tmp_path), capsys)


@pytest.mark.parametrize("seed", [[9400], None], ids=["list", "null"])
def test_fails_cleanly_on_an_invalid_seed_type(tmp_path, capsys, seed):
    write_tasks(tmp_path, seed=seed)
    assert_clean_fail(run(tmp_path), capsys)


def test_fails_cleanly_on_a_missing_seed(tmp_path, capsys):
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [{"file": "episode_00000.npz"}]}))
    assert "seed" in assert_clean_fail(run(tmp_path), capsys)


def test_refuses_a_seed_outside_the_demonstration_range(tmp_path, capsys):
    write_tasks(tmp_path, seed=10000)
    assert "below 10000" in assert_clean_fail(run(tmp_path), capsys)


@pytest.mark.parametrize("steps", ["0", "many"])
def test_fails_cleanly_on_an_invalid_step_count(tmp_path, capsys, steps):
    assert "--steps" in assert_clean_fail(run(tmp_path, "--steps", steps), capsys)


def test_fails_cleanly_when_the_stored_trace_is_too_short(tmp_path, capsys):
    write_demo(tmp_path, [0], [0])
    assert "needs at least 3 stored rows" in assert_clean_fail(run(tmp_path, "--steps", "2"), capsys)


def test_fails_cleanly_on_a_checkpoint_without_config(tmp_path, capsys):
    write_demo(tmp_path, [0], [0])
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    result = run(tmp_path, "--steps", "1", "--checkpoint", str(checkpoint), part="b")
    assert "no config.json" in assert_clean_fail(result, capsys)


def test_a_still_run_over_the_limit_is_listed_in_the_summary(tmp_path, capsys):
    write_demo(tmp_path, [0.0] * 8 + [0.01], [0.0] * 8 + [0.01])

    assert run(tmp_path, "--steps", "9") == 0
    out = capsys.readouterr().out
    assert "1 of 1 episodes have a still run longer than 5 steps in the first 9: ['episode 0 seed 9400 run 8']" in out


def test_episodes_all_takes_every_episode_of_the_folder(tmp_path, capsys):
    write_demo(tmp_path, [0.01] * 4, [0.01] * 4)

    assert run(tmp_path, "--steps", "4", "--episodes", "all") == 0
    assert capsys.readouterr().out.count("episode 0 seed 9400") == 1
