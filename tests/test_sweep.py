"""S3: the sweep command and the camera-accuracy budget it prints."""
import json
import os
import subprocess
import sys

import pytest
from teleop_il.evaluation import EvalResult, HoldPolicy, wilson_interval

from rll.seeds import DEV_V2
from rll.sweep import BUDGET_MIN_SUCCESSES, budget_mm, main

FEW = DEV_V2[:4]


def _row(noise_mm, successes, n=100):
    return {"noise_mm": noise_mm, "delay_steps": 0, "successes": successes, "n": n}


def test_the_budget_threshold_is_95_of_100():
    assert BUDGET_MIN_SUCCESSES == 95


def test_the_budget_is_the_largest_noise_that_lifts_at_least_95_of_100_with_every_smaller_noise_also_passing():
    rows = [_row(0, 100), _row(2, 100), _row(5, 95), _row(10, 80), _row(20, 7)]
    assert budget_mm(rows) == 5


def test_a_noise_level_that_passes_only_after_a_failing_one_does_not_count_toward_the_budget():
    rows = [_row(0, 100), _row(2, 94), _row(5, 99), _row(10, 99), _row(20, 99)]
    assert budget_mm(rows) == 0


def test_the_budget_is_scaled_by_the_sample_size_and_missing_when_even_no_noise_fails():
    assert budget_mm([_row(0, 4, 4), _row(2, 3, 4)]) == 0                     # 3 of 4 is under 95 percent
    assert budget_mm([_row(0, 90), _row(2, 100)]) is None


def test_the_sweep_exits_0_prints_the_table_and_the_budget_and_writes_a_new_folder(tmp_path, capsys):
    code = main(["--runs-dir", str(tmp_path)], seeds=FEW, noise_mm=(0, 5), delays=(0, 2))
    out = capsys.readouterr().out
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and folder.name.endswith("-stress-sweep") and "budget" in out.lower()
    assert [(r["noise_mm"], r["delay_steps"]) for r in result["rows"]] == [(0, 0), (5, 0), (0, 2)]
    assert result["budget_mm"] in (0, 5) and all(r["null_problems"] == [] for r in result["rows"])
    assert (folder / "table.txt").read_text() in out


def test_a_second_sweep_makes_a_second_folder_and_leaves_the_first_alone(tmp_path):
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], noise_mm=(0,), delays=(0,))
    first = {p.name: (p / "result.json").read_text() for p in tmp_path.iterdir()}
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], noise_mm=(0,), delays=(0,))
    assert len(list(tmp_path.iterdir())) == 2
    assert all((tmp_path / n / "result.json").read_text() == t for n, t in first.items())


def test_an_expert_that_cannot_lift_without_noise_has_no_budget_and_the_sweep_exits_non_zero(tmp_path):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW, noise_mm=(0, 5), delays=(0,), expert_factory=HoldPolicy) != 0
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "result.json").read_text())["budget_mm"] is None


def test_a_broken_harness_fails_the_sweep_through_its_null_checks(tmp_path, monkeypatch):
    monkeypatch.setattr("rll.sweep.null_problems", lambda env, seeds: ["do-nothing policy succeeded 100/100"])
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], noise_mm=(0,), delays=(0,)) != 0


def test_the_module_runs_as_a_command_without_pythonpath():
    done = subprocess.run([sys.executable, "-m", "rll.sweep", "--help"], capture_output=True, text=True,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0 and "--runs-dir" in done.stdout
