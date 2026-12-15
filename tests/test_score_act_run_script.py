import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from teleop_il.evaluation import wilson_interval

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS
from rll.sort_scene import EPISODE_STEPS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_act_run.sh"
PICKER = SCRIPT.with_name("pick_checkpoint.py")
STEPS = ("010000", "020000", "030000", "040000")


@pytest.fixture
def launch(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "memgate": """\
[[ $1 == run && $3 == -- ]] || exit 98
printf '%s\n' "$2" >> gate-budgets
if [[ ${BLOCK_ONCE:-} == yes && ! -e gate-blocked ]]; then
    touch gate-blocked
    exit 5
fi
shift 3
exec "$@"
""",
        "uv": """\
[[ $1 == run && $2 == --project && $4 == python ]] || exit 98
shift 3
exec "$@"
""",
        "python": 'exec "$TEST_PYTHON" "$STUB_FILE" "$@"\n',
        "sleep": "exit 0\n",
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("TRAY", raising=False)
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("STUB_FILE", str(Path(__file__).resolve()))

    def run(*args, **settings):
        return subprocess.run(
            ["bash", SCRIPT, *args], cwd=tmp_path, env=os.environ | settings,
            capture_output=True, text=True, check=False, timeout=30,
        )

    return run


def training_run(tmp_path, steps=STEPS, tray="right"):
    run = tmp_path / "noisy act run"
    checkpoints = run / f"sort-{tray}_act-train" / "checkpoints"
    for step in (*steps, "last"):
        (checkpoints / step / "pretrained_model").mkdir(parents=True)
    return run


def harness_args(run, step, block, tray="right"):
    model = run / f"sort-{tray}_act-train" / "checkpoints" / step / "pretrained_model"
    return ["-m", "rll.sort_harness", "score", "--policy", f"lerobot-cuda:{model}", "--tray", tray, "--seeds", block]


def calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]


def summary_rows(completed):
    _, summary = completed.stdout.split("\nExit  Result", maxsplit=1)
    return [line.split(maxsplit=2) for line in summary.splitlines()[1:]]


@pytest.mark.parametrize("block_once", ["", "yes"])
def test_scores_all_tune_checkpoints_before_one_dev_score(tmp_path, launch, block_once):
    run = training_run(tmp_path, reversed(STEPS))
    completed = launch(run, BLOCK_ONCE=block_once)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    attempts = calls(tmp_path)
    assert attempts[:4] == [harness_args(run, step, "tune") for step in STEPS]
    folders = [line.removeprefix("PASS: ") for line in completed.stdout.splitlines() if line.startswith("PASS: ")]
    assert attempts[4:] == [
        [str(PICKER), "--results", ",".join(folders[:4]), "--tray", "right"],
        harness_args(run, "030000", "dev"),
    ]
    assert len(set(folders)) == len(folders) == len(attempts)
    for folder in folders:
        assert (tmp_path / folder / "result.json").is_file()
    rows = summary_rows(completed)
    if block_once:
        blocked = rows.pop(0)
        assert blocked == ["5", "-", rows[0][2]]
    assert [row[:2] for row in rows] == [["0", folder] for folder in folders]
    assert [" ".join(row[2].split()[:3]) for row in rows] == [
        "memgate run 4000", "memgate run 4000", "memgate run 4000", "memgate run 4000",
        "memgate run 2000", "memgate run 4000",
    ]
    budgets = (tmp_path / "gate-budgets").read_text(encoding="utf-8").splitlines()
    assert budgets == (["4000"] if block_once else []) + ["4000"] * 4 + ["2000", "4000"]


@pytest.mark.parametrize("steps", [(), STEPS[:-1]])
def test_refuses_missing_numbered_checkpoint_before_scoring(tmp_path, launch, steps):
    completed = launch(training_run(tmp_path, steps))
    assert completed.returncode == 2
    assert completed.stderr.startswith("FAIL: expected at least 4 numbered checkpoints")
    assert not (tmp_path / "gate-budgets").exists()


def test_refuses_seed_arguments(tmp_path, launch):
    completed = launch(training_run(tmp_path), "--seeds", "held-out")
    assert completed.returncode == 2
    assert not (tmp_path / "gate-budgets").exists()


@pytest.mark.parametrize("status", ["1", "5", "7"])
def test_failed_tune_score_stops_with_its_exit_code(tmp_path, launch, status):
    run = training_run(tmp_path)
    completed = launch(run, TUNE_EXIT=status)
    assert completed.returncode == int(status), completed.stdout + completed.stderr
    assert calls(tmp_path) == [harness_args(run, step, "tune") for step in STEPS[:2]]
    failure, = (line for line in completed.stdout.splitlines() if line.startswith("FAIL: "))
    first, second = summary_rows(completed)
    assert first[0] == "0"
    assert second[:2] == [status, failure.removeprefix("FAIL: ")]


def test_picker_reports_malformed_result_in_one_line(tmp_path, launch):
    run = training_run(tmp_path)
    completed = launch(run, MALFORMED="yes")
    assert completed.returncode == 1, completed.stdout + completed.stderr
    failure, = (line for line in completed.stdout.splitlines() if line.startswith("FAIL: "))
    assert "/result.json:" in failure
    assert "Traceback" not in completed.stdout + completed.stderr
    assert [call[-1] for call in calls(tmp_path)] == ["tune"] * 4 + ["right"]
    assert summary_rows(completed)[-1][:2] == ["1", "-"]


def stub_python(args):
    with Path("calls.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\n")
    if args[0] == str(PICKER):
        os.execv(sys.executable, [sys.executable, *args])

    if len(args) == 7:      # TRAY=all: no --tray, the harness scores the three trays in one run
        mode, module, action, policy_flag, policy, seeds_flag, block = args
        tray, trays = "all", ["left", "middle", "right"]
        assert (policy_flag, seeds_flag) == ("--policy", "--seeds")
    else:
        mode, module, action, policy_flag, policy, tray_flag, tray, seeds_flag, block = args
        trays = [tray]
        assert (policy_flag, tray_flag, seeds_flag) == ("--policy", "--tray", "--seeds") and tray in ("left", "middle", "right")
    assert (mode, module, action) == ("-m", "rll.sort_harness", "score")
    assert policy.startswith("lerobot-cuda:") and block in ("tune", "dev")
    step = Path(policy).parent.name
    seeds = SORT_TUNE_SEEDS if block == "tune" else SORT_DEV_SEEDS
    n = len(seeds)
    successes = 40 if step == "030000" else 30
    status = int(os.environ.get("TUNE_EXIT", "0")) if (block, step) == ("tune", "020000") else 0
    data = {
        "command": ["python", *args], "task": "sort", "policy": policy, "seed_block": block,
        "seeds": seeds, "trial": None, "max_steps": EPISODE_STEPS, "passed": status == 0, "null_problems": [],
        "trays": [{
            "tray": name, "n": n, "successes": successes, "ci": wilson_interval(successes, n),
            "episodes": [
                {"seed": seed, "success": i < successes, "ended": name if i < successes else "none"}
                for i, seed in enumerate(seeds)
            ],
            "null": {"n": n, "do_nothing": 0, "random": 0},
        } for name in trays],
    }
    folder = new_run_folder(Path("runs"), "sort-harness")
    malformed = os.environ.get("MALFORMED") == "yes" and step == STEPS[0]
    with (folder / "result.json").open("x", encoding="utf-8") as stream:
        stream.write("{" if malformed else json.dumps(data))
    print(f"Stub score for {block}, step {step}")
    print(f"{'FAIL' if status else 'PASS'}: {folder}")
    return status


if __name__ == "__main__":
    sys.exit(stub_python(sys.argv[1:]))


@pytest.mark.parametrize("tray", ["left", "middle"])
def test_other_trays_score_their_own_folder_on_their_own_tray(tmp_path, launch, tray):
    run = training_run(tmp_path, tray=tray)
    completed = launch(run, TRAY=tray)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    attempts = calls(tmp_path)
    assert attempts[:4] == [harness_args(run, step, "tune", tray) for step in STEPS]
    assert attempts[4][-2:] == ["--tray", tray]
    assert attempts[5] == harness_args(run, "030000", "dev", tray)


def test_unknown_tray_is_refused_before_scoring(tmp_path, launch):
    completed = launch(training_run(tmp_path), TRAY="top")
    assert completed.returncode == 2 and "TRAY must be" in completed.stderr
    assert not (tmp_path / "calls.jsonl").exists()


def test_all_trays_scores_the_three_trays_in_one_run_each_and_picks_on_all_of_them(tmp_path, launch):
    run = training_run(tmp_path, tray="all")
    completed = launch(run, TRAY="all")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    attempts = calls(tmp_path)
    model = "lerobot-cuda:" + str(run / "sort-all_act-train" / "checkpoints" / "{}" / "pretrained_model")
    assert attempts[:4] == [["-m", "rll.sort_harness", "score", "--policy", model.format(step), "--seeds", "tune"]
                            for step in STEPS]
    assert attempts[4][-2:] == ["--tray", "all"]
    assert attempts[5] == ["-m", "rll.sort_harness", "score", "--policy", model.format("030000"), "--seeds", "dev"]


def test_finish_tune2_scores_the_picked_checkpoint_twice_on_tune_and_never_on_dev(tmp_path, launch):
    run = training_run(tmp_path)
    completed = launch(run, FINISH="tune2")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    attempts = calls(tmp_path)
    assert attempts[:4] == [harness_args(run, step, "tune") for step in STEPS]
    assert attempts[5:] == [harness_args(run, "030000", "tune")] * 2
    assert all(call[-1] != "dev" for call in attempts)
    folders = [line.removeprefix("PASS: ") for line in completed.stdout.splitlines() if line.startswith("PASS: ")]
    assert len(set(folders)) == len(folders) == 7
    budgets = (tmp_path / "gate-budgets").read_text(encoding="utf-8").splitlines()
    assert budgets == ["4000"] * 4 + ["2000", "4000", "4000"]


def test_finish_rejects_an_unknown_value_before_scoring(tmp_path, launch):
    completed = launch(training_run(tmp_path), FINISH="dev2")
    assert completed.returncode == 2
    assert completed.stderr.splitlines() == ["FAIL: FINISH must be dev or tune2, not dev2"]
    assert not (tmp_path / "gate-budgets").exists()
