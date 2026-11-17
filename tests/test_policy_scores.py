"""S1: the policy_scores command: a policy scored through ConditionEnv on development v2 seeds, with null checks."""
import json

from teleop_il.evaluation import HoldPolicy
from teleop_il.expert import ExpertPolicy

from rll.condition import STANDARD, TURNED
from rll.policy_scores import main
from rll.seeds import DEV_V2

FEW = DEV_V2[:4]
FAST = (STANDARD, TURNED)


def _run(tmp_path, factory, policies=("some/policy",), conditions=FAST, seeds=FEW):
    code = main(["--runs-dir", str(tmp_path), *[a for p in policies for a in ("--policy", p)]],
                seeds=seeds, conditions=conditions, policy_factory=factory)
    return code, sorted(tmp_path.iterdir())


def test_the_command_scores_the_policy_on_each_condition_and_writes_a_new_folder(tmp_path, capsys):
    code, folders = _run(tmp_path, lambda path: ExpertPolicy())
    assert code == 0
    (folder,) = folders
    assert folder.name.endswith("-policy-scores")
    result = json.loads((folder / "result.json").read_text())
    table = (folder / "table.txt").read_text()
    assert table in capsys.readouterr().out
    (policy,) = result["policies"]
    assert policy["path"] == "some/policy"
    assert [c["name"] for c in policy["conditions"]] == ["standard", "turned"]
    assert [c["successes"] for c in policy["conditions"]] == [4, 4] and policy["conditions"][0]["n"] == 4
    assert "turned" in table and "4/4" in table
    assert result["seeds"] == [DEV_V2[0], DEV_V2[3]]
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]


def test_the_result_records_how_long_the_scoring_took(tmp_path):
    _, (folder,) = _run(tmp_path, lambda path: ExpertPolicy())
    seconds = json.loads((folder / "result.json").read_text())["seconds"]
    assert isinstance(seconds, float) and 0 < seconds < 600       # four short episodes on two conditions


POLICY = "vendor/teleop-il/models/state_policy_v2/copies_seed0"


def test_a_shipped_policy_folder_loads_and_lifts_on_the_standard_condition(tmp_path):
    code = main(["--runs-dir", str(tmp_path), "--policy", POLICY], seeds=DEV_V2[:3], conditions=(STANDARD,))
    (folder,) = tmp_path.iterdir()
    entry = json.loads((folder / "result.json").read_text())["policies"][0]["conditions"][0]
    assert code == 0 and entry["successes"] == 3 and entry["null_problems"] == []


def test_a_folder_without_a_policy_fails_loudly(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        main(["--runs-dir", str(tmp_path), "--policy", str(tmp_path / "nothing")], seeds=FEW[:1], conditions=(STANDARD,))


def _stress_result(tmp_path, conditions):
    path = tmp_path / "stress.json"
    path.write_text(json.dumps({"conditions": conditions}))
    return str(path)


def test_conditions_come_from_a_stress_result_at_their_final_ranges_and_dropped_ones_are_left_out(tmp_path):
    source = _stress_result(tmp_path, [
        {"name": "standard", "status": "kept", "final": {}},
        {"name": "turned", "status": "kept", "final": {"yaw_deg": [-10.0, 10.0]}},
        {"name": "size", "status": "dropped", "final": {"half_edge": [0.0155, 0.0245]}}])
    out = tmp_path / "out"
    code = main(["--runs-dir", str(out), "--conditions-from", source, "--policy", "p"], seeds=FEW[:2],
                policy_factory=lambda path: ExpertPolicy())
    (folder,) = out.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["conditions_from"] == source
    assert [c["name"] for c in result["policies"][0]["conditions"]] == ["standard", "turned"]
    assert result["policies"][0]["conditions"][1]["final"] == {"yaw_deg": [-10.0, 10.0]}


def test_the_module_runs_as_a_command_without_pythonpath():
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-m", "rll.policy_scores", "--help"], capture_output=True, text=True,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0 and "--policy" in done.stdout and "--conditions-from" in done.stdout
