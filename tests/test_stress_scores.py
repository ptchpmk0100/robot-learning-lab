"""S3: the stress_scores command: exit status, run folder, table. Small seed samples keep the tests fast; the real
command defaults to the whole development v2 block."""
import json
import os
import subprocess
import sys

import pytest
from teleop_il.evaluation import HoldPolicy
from teleop_il.expert import ExpertPolicy

from rll.condition import STANDARD, TURNED
from rll.seeds import DEV_V2
from rll.stress_scores import CONDITIONS, main

FEW = DEV_V2[:5]
FAST = (STANDARD, TURNED)         # the real command runs every condition; tests run two to stay quick


def test_the_command_exits_0_and_writes_a_run_folder_with_the_table_and_the_result(tmp_path, capsys):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW, conditions=FAST) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-stress-scores")
    table = (folder / "table.txt").read_text()
    result = json.loads((folder / "result.json").read_text())
    assert table in capsys.readouterr().out
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]     # the command as it is run
    assert [c["name"] for c in result["conditions"]] == ["standard", "turned"]
    turned = result["conditions"][1]
    assert turned["status"] == "kept" and turned["final"] == {"yaw_deg": [-45.0, 45.0]} and turned["n"] == 5
    assert turned["reference"]["successes"] == 5 and "yaw_deg -45..45" in table
    assert turned["null_problems"] == [] and "turned" in table and "kept" in table


def test_a_second_run_makes_a_second_folder_and_leaves_the_first_alone(tmp_path):
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], conditions=FAST)
    first = {p.name: (p / "result.json").read_text() for p in tmp_path.iterdir()}
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], conditions=FAST)
    assert len(list(tmp_path.iterdir())) == 2
    assert all((tmp_path / name / "result.json").read_text() == text for name, text in first.items())


def test_an_expert_that_cannot_lift_standard_exits_non_zero_and_still_writes_its_folder(tmp_path):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], conditions=FAST, expert_factory=HoldPolicy) != 0
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "result.json").read_text())["conditions"][0]["status"] == "failed"


def test_the_module_runs_as_a_command_without_pythonpath():
    done = subprocess.run([sys.executable, "-m", "rll.stress_scores", "--help"], capture_output=True, text=True,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0 and "--runs-dir" in done.stdout


def test_the_command_covers_every_condition_of_the_slice_in_order():
    assert [c.name for c in CONDITIONS] == ["standard", "turned", "size", "heavy_slippery", "start_pose", "push", "noise",
                                          "delay", "physics_timestep", "physics_solver", "physics_softness", "physics"]


def test_a_physics_condition_is_gated_with_null_checks_and_records_its_ranges(tmp_path):
    from rll.condition import PHYSICS_SOFTNESS
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW, conditions=(STANDARD, PHYSICS_SOFTNESS)) == 0
    (folder,) = tmp_path.iterdir()
    entry = json.loads((folder / "result.json").read_text())["conditions"][1]
    assert entry["name"] == "physics_softness" and entry["final"] == {"softness": [0.5, 3.0]}
    assert entry["null_problems"] == [] and entry["status"] == "kept"


def test_a_condition_the_expert_cannot_solve_is_dropped_and_reported_without_failing_the_run(tmp_path):
    class OnlyUpright(ExpertPolicy):
        """Lifts a cube that starts upright; gives up when it starts turned (decided at the first observation)."""

        def reset(self):
            super().reset()
            self._turned = None

        def __call__(self, obs):
            if self._turned is None:
                self._turned = abs(obs["cube_pose"][6]) > 1e-9
            return obs["joint_pos"] if self._turned else super().__call__(obs)

    code = main(["--runs-dir", str(tmp_path)], seeds=FEW[:3], conditions=FAST, expert_factory=OnlyUpright)
    (folder,) = tmp_path.iterdir()
    turned = json.loads((folder / "result.json").read_text())["conditions"][1]
    assert code == 0
    assert (turned["status"], turned["halvings"], turned["final"]) == ("dropped", 3, {"yaw_deg": [-5.625, 5.625]})
    assert turned["null_problems"] == []                       # a dropped condition is null-checked too


# ---- A1-03: push, the reactive expert and the push-strength rule ----

from rll.condition import PUSH
from rll.experts import ReactiveExpert

FIVE = DEV_V2[:5]


def _push_run(tmp_path, **factories):
    code = main(["--runs-dir", str(tmp_path)], seeds=FIVE, conditions=(STANDARD, PUSH), **factories)
    (folder,) = tmp_path.iterdir()
    return code, json.loads((folder / "result.json").read_text()), (folder / "table.txt").read_text()


def test_push_is_gated_by_the_reactive_expert_after_the_strength_rule_and_standard_by_it_too(tmp_path):
    code, result, table = _push_run(tmp_path)
    push = result["conditions"][1]
    assert code == 0 and push["name"] == "push" and push["status"] == "kept" and push["expert"] == "reactive"
    assert push["successes"] == 5                                              # the reactive expert, 5 of 5
    assert push["reference"]["successes"] * 100 <= 50 * push["reference"]["n"]    # the foundation expert needs reaction
    assert 0 < push["raises"] <= 3 and push["initial"]["push_speed"] == [0.2, 0.2]
    assert push["final"]["push_speed"][0] == pytest.approx(0.2 * 1.5 ** push["raises"])
    assert push["null_problems"] == []
    assert result["reactive_standard"]["successes"] == 5 and result["reactive_standard"]["passed"] is True
    assert "reactive" in table and "push_speed" in table


def test_a_push_the_foundation_expert_still_lifts_after_the_raises_fails_the_run_loudly(tmp_path):
    code, result, _ = _push_run(tmp_path, reference_factory=ReactiveExpert)      # a "foundation" that follows the cube
    push = result["conditions"][1]
    assert code != 0 and push["status"] == "failed" and push["raises"] == 3


def test_a_reactive_expert_that_cannot_lift_a_push_has_it_dropped_after_three_halvings_of_its_speed(tmp_path):
    _, result, _ = _push_run(tmp_path, reactive_factory=HoldPolicy)
    push = result["conditions"][1]
    assert (push["status"], push["halvings"]) == ("dropped", 3)


def test_a_reactive_expert_that_fails_on_standard_fails_the_run(tmp_path):
    code, result, _ = _push_run(tmp_path, reactive_factory=HoldPolicy)
    assert code != 0 and result["reactive_standard"]["passed"] is False


# ---- A1-04: noise and delay are gated by the reactive expert reading the corrupted observation ----
from rll.condition import DELAY


def test_delay_is_gated_by_the_reactive_expert_and_has_no_push_rule_applied(tmp_path):
    code = main(["--runs-dir", str(tmp_path)], seeds=FIVE, conditions=(STANDARD, DELAY))
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    delay = result["conditions"][1]
    assert code == 0 and delay["expert"] == "reactive" and delay["status"] == "kept" and delay["raises"] == 0
    assert delay["final"] == {"obs_delay": [2, 2]} and delay["null_problems"] == []
    assert result["reactive_standard"]["passed"] is True


def test_a_noise_the_reactive_expert_cannot_beat_is_halved_and_the_final_noise_is_recorded(tmp_path):
    class NeedsLittleNoise(ReactiveExpert):
        """Gives up when the first view is visibly off (a stand-in for an expert that noise defeats)."""

        def __call__(self, obs):
            if self._cube is None:
                self._giveup = abs(obs["cube_pose"][2] - 0.02) > 0.0035
            return obs["joint_pos"] if self._giveup else super().__call__(obs)

    from rll.condition import NOISE
    main(["--runs-dir", str(tmp_path)], seeds=FIVE, conditions=(STANDARD, NOISE), reactive_factory=NeedsLittleNoise)
    (folder,) = tmp_path.iterdir()
    noise = json.loads((folder / "result.json").read_text())["conditions"][1]
    assert noise["halvings"] >= 1 and noise["final"]["obs_noise"][0] < 0.01
