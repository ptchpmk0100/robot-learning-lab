"""H1 seam 3: the reach_scores command: the expert's gate on development v2 and the null checks, as a command that exits
non-zero when anything fails."""
import json

from teleop_il.evaluation import HoldPolicy

from rll.reach_scores import GATE_MIN_PER_100, main
from rll.seeds import DEV_V2

FEW = DEV_V2[:4]


def _run(tmp_path, **kw):
    code = main(["--runs-dir", str(tmp_path)], seeds=FEW, **kw)
    return code, sorted(tmp_path.iterdir())


def test_the_gate_is_the_roadmaps_90_of_100():
    assert GATE_MIN_PER_100 == 90


def test_the_command_writes_a_new_folder_and_exits_zero_when_the_expert_and_the_null_checks_pass(tmp_path, capsys):
    code, (folder,) = _run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and folder.name.endswith("-reach-scores") and result["passed"] is True
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert result["seeds"] == [DEV_V2[0], DEV_V2[3]] and result["n"] == 4
    assert result["expert"]["successes"] == 4 and result["null_problems"] == []
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_an_expert_under_the_gate_fails_the_command(tmp_path):
    code, (folder,) = _run(tmp_path, expert_factory=lambda: HoldPolicy())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False and result["expert"]["successes"] == 0


def test_a_policy_folder_is_scored_as_a_measurement_and_a_low_score_does_not_fail_the_command(tmp_path):
    code = main(["--runs-dir", str(tmp_path), "--policy", "weak-one"], seeds=FEW, policy_factory=lambda path: HoldPolicy())
    (folder,) = sorted(tmp_path.iterdir())
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["passed"] is True
    assert result["policies"][0]["path"] == "weak-one" and result["policies"][0]["successes"] == 0
    assert result["policies"][0]["failed_seeds"] == list(FEW)
