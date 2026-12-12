import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN

from rll.seeds import SORT_DEMO_SEEDS, SORT_TUNE_SEEDS
from rll.sort_scene import SORT_HOME, build_sort_model, sentence_for

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sort_failure_phase.py"
SPEC = importlib.util.spec_from_file_location("sort_failure_phase", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
close_frame_errors, main = MODULE.close_frame_errors, MODULE.main


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


def frame(step, *, near=True, grasp=False, lift=False, over=False):
    return {"step": step, "ee_cube": 0.01 if near else 0.15, "grasp": grasp,
            "bottom": 0.03 if lift else 0.002, "in_tray": over}


def result_digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def phase_files(tmp_path):
    seeds = list(SORT_TUNE_SEEDS[:6])
    trajectories = [
        [frame(step, near=False) for step in range(3)],  # No motion in the do-nothing episode.
        [frame(0)],
        [{**frame(0, grasp=True), "bottom": 0.021}],
        [frame(0, grasp=True, over=True), frame(1, lift=True)],  # Over the tray only before lifting.
        [frame(0, grasp=True, lift=True), frame(1, over=True)],
        [frame(0, grasp=True, lift=True, over=True)],
    ]
    episodes = [{"seed": seed, "success": i == 5, "ended": "left" if i >= 4 else "none"}
                for i, seed in enumerate(seeds)]
    harness = {"task": "sort", "seeds": seeds, "trays": [
        {"tray": "left", "episodes": episodes, "n": len(seeds), "successes": 1,
         "null": {"n": len(seeds), "do_nothing": 0, "random": 0}},
    ]}
    traces = {"result_sha256": result_digest(harness),
              "episodes": [{"tray": "left", "seed": episode["seed"], "success": episode["success"], "rows": rows}
                           for episode, rows in zip(episodes, trajectories, strict=True)]}
    return write_json(tmp_path / "harness.json", harness), write_json(tmp_path / "traces.json", traces)


def assert_fail(capsys, match):
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: ")
    assert match in line


def build(phase_files, runs, capsys):
    harness, traces = phase_files
    assert main(["tally", str(harness), "--traces", str(traces), "--runs-dir", str(runs)]) == 0
    output = capsys.readouterr().out
    folder = Path(output.splitlines()[-1].removeprefix("PASS: "))
    assert folder.parent == runs and folder.name.endswith("-sort-failure-phase")
    assert (folder / "output.txt").read_text() == output[:output.rindex("PASS: ")]
    return folder / "result.json"


def test_tally_and_flags(phase_files, tmp_path, capsys):
    runs = tmp_path / "runs"
    result = build(phase_files, runs, capsys)
    assert build(phase_files, runs, capsys) != result
    record = json.loads(result.read_text())
    assert [episode["stage"] for episode in record["episodes"]] == [1, 2, 3, 4, 5, None]
    assert record["tally"] == dict.fromkeys("12345", 1)
    assert sum(record["tally"].values()) == record["failed"] == 5
    assert [episode["success"] for episode in record["episodes"]] == [False] * 5 + [True]
    assert main(["check", str(result), str(phase_files[0])]) == 0


def test_embedded_traces_and_no_traces(phase_files, tmp_path, capsys):
    harness, traces = phase_files
    args = ["tally", str(harness), "--runs-dir", str(tmp_path / "runs")]
    assert main(args) == 1
    assert_fail(capsys, "supply --traces")
    assert not (tmp_path / "runs").exists()
    data = json.loads(harness.read_text())
    saved = json.loads(traces.read_text())["episodes"]
    for episode, trace in zip(data["trays"][0]["episodes"], saved, strict=True):
        episode["trace"] = {field: trace[field] for field in ("success", "rows")}
    embedded = write_json(tmp_path / "embedded.json", data)
    args[1] = str(embedded)
    assert main(args) == 0


def test_trace_digest_rejects_another_run_with_identical_outcomes(phase_files, tmp_path, capsys):
    harness, traces = phase_files
    data = json.loads(harness.read_text())
    other = write_json(tmp_path / "other.json", {**data, "seconds": 1})
    runs = tmp_path / "runs"
    argv = ["tally", str(other), "--traces", str(traces), "--runs-dir", str(runs)]
    for override in ([], ["--allow-undigested"]):
        assert main([*argv, *override]) == 1
        assert_fail(capsys, "digest does not match")
    assert not runs.exists()


def test_undigested_trace_needs_explicit_override(phase_files, tmp_path, capsys):
    harness, traces = phase_files
    data = json.loads(traces.read_text())
    del data["result_sha256"]
    legacy = write_json(tmp_path / "legacy.json", data)
    runs = tmp_path / "runs"
    argv = ["tally", str(harness), "--traces", str(legacy), "--runs-dir", str(runs)]
    assert main(argv) == 1
    assert_fail(capsys, "missing result digest")
    assert not runs.exists()
    assert main([*argv, "--allow-undigested"]) == 0
    assert "undigested" in capsys.readouterr().out
    (run,) = runs.iterdir()
    assert "undigested" in (run / "output.txt").read_text()


def test_malformed_trace_digest_is_refused_even_with_override(phase_files, tmp_path, capsys):
    harness, traces = phase_files
    data = json.loads(traces.read_text())
    malformed = write_json(tmp_path / "malformed.json", {**data, "result_sha256": None})
    assert main(["tally", str(harness), "--traces", str(malformed), "--allow-undigested",
                 "--runs-dir", str(tmp_path / "runs")]) == 1
    assert_fail(capsys, "invalid result digest")


def test_disagreement_prints_all_seeds(phase_files, tmp_path, capsys):
    harness, traces = phase_files
    data = json.loads(traces.read_text())
    for episode in data["episodes"][:2]:
        episode["success"] = True
    mismatched = write_json(tmp_path / "mismatched.json", data)
    assert main(["tally", str(harness), "--traces", str(mismatched), "--runs-dir", str(tmp_path / "runs")]) == 1
    assert_fail(capsys, f"disagreeing success flags left/{SORT_TUNE_SEEDS[0]}, left/{SORT_TUNE_SEEDS[1]}")
    assert not (tmp_path / "runs").exists()


def test_bad_tally(phase_files, tmp_path, capsys):
    result = build(phase_files, tmp_path / "runs", capsys)
    data = json.loads(result.read_text())
    data["tally"]["1"] += 1
    wrong = write_json(tmp_path / "wrong.json", data)
    assert main(["check", str(wrong), str(phase_files[0])]) == 1
    assert_fail(capsys, "failure tally disagrees")


@pytest.mark.parametrize("role", ["result", "harness", "traces"])
@pytest.mark.parametrize("damage", ["null", "list-seed", "missing-seed", "missing-key"])
def test_malformed_episode(phase_files, tmp_path, capsys, role, damage):
    harness, traces = phase_files
    result = build(phase_files, tmp_path / "runs", capsys)
    good = {"harness": harness, "result": result, "traces": traces}[role]
    value = json.loads(good.read_text())
    entries = value["trays"][0]["episodes"] if role == "harness" else value["episodes"]
    if damage == "null":
        entries[0] = None
    elif damage == "list-seed":
        entries[0]["seed"] = [entries[0]["seed"]]
    elif damage == "missing-seed":
        del entries[0]["seed"]
    else:
        del entries[0]["success"]
    malformed = write_json(tmp_path / "malformed.json", value)
    if role == "traces":
        args = ["tally", harness, "--traces", malformed, "--runs-dir", tmp_path / "runs"]
    else:
        args = ["check", malformed if role == "result" else result, malformed if role == "harness" else harness]
    command = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False)
    assert command.returncode == 1
    assert command.stderr == ""
    (line,) = command.stdout.splitlines()
    assert line.startswith(f"FAIL: {malformed}:")


@pytest.mark.parametrize(("hold", "random", "status"), [(0, 2, 0), (1, 0, 1), (0, 3, 1)])
def test_harness_null_limits(phase_files, tmp_path, capsys, hold, random, status):
    harness = json.loads(phase_files[0].read_text())
    seeds = list(SORT_TUNE_SEEDS)
    harness["seeds"] = seeds
    row = harness["trays"][0]
    row.update(n=len(seeds), successes=0, null={"n": len(seeds), "do_nothing": hold, "random": random},
               episodes=[{"seed": seed, "success": False, "ended": "none",
                          "trace": {"success": False, "rows": [frame(0, near=False)]}} for seed in seeds])
    path = write_json(tmp_path / "nulls.json", harness)
    assert main(["tally", str(path), "--runs-dir", str(tmp_path / "runs")]) == status
    if status:
        assert_fail(capsys, "policy succeeded")


@pytest.fixture
def demo(tmp_path):
    expert = np.array([*SORT_HOME[:5], GRIPPER_CLOSED])
    directory = tmp_path / "dataset"
    directory.mkdir()
    filename = "episode_00000.npz"
    write_json(tmp_path / "tasks.json", {"episodes": [
        {"file": filename, "seed": SORT_DEMO_SEEDS[0], "sentence": sentence_for("left")},
    ]})
    before = np.array([*SORT_HOME[:5], GRIPPER_OPEN])
    before[0] += 0.2
    later = expert.copy()
    later[0] += 0.3
    np.savez(directory / filename, joint_targets=np.stack((before, expert, later)))
    return tmp_path, expert


def test_close_frame_errors_and_check_exit(demo, capsys):
    folder, expert = demo
    rows = close_frame_errors(folder, expert[None, :])
    assert rows[0]["step"] == 1
    assert rows[0]["error_mm"] == pytest.approx(0.0, abs=1e-9)

    model = build_sort_model()
    data = mujoco.MjData(model)
    data.qpos[:6] = expert
    mujoco.mj_kinematics(model, data)
    displacement = data.site("gripperframe").xpos - data.joint("shoulder_pan").xanchor
    axis = data.joint("shoulder_pan").xaxis
    radius = np.linalg.norm(np.cross(displacement, axis))
    offset = expert.copy()
    offset[0] += 2 * np.arcsin(0.010 / (2 * radius))
    assert close_frame_errors(folder, offset[None, :])[0]["error_mm"] == pytest.approx(10, abs=1)

    for action, code in ((expert, 0), (offset, 1)):
        file = folder / f"predictions-{code}.npy"
        np.save(file, action[None, :])
        assert main(["check-close", str(folder), str(file)]) == code
        lines = capsys.readouterr().out.splitlines()
        assert lines[0].startswith("left: mean ")
        assert sum(line.startswith("FAIL: ") for line in lines) == code


def test_close_check_malformed_predictions(demo, capsys):
    folder, _ = demo
    malformed = folder / "bad.npy"
    malformed.write_text("invalid")
    assert main(["check-close", str(folder), str(malformed)]) == 1
    assert_fail(capsys, "pickle")
