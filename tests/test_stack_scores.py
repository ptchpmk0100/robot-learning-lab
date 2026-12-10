"""G2a seam 3: the stack_scores command: the expert's gate on development v2 and the null checks, as a command that exits
non-zero when anything fails. The tests run on stack demo seeds, so no development seed is used while building."""
import json

from teleop_il.evaluation import HoldPolicy

from rll.seeds import DEV_V2, STACK_DEMO_SEEDS
from rll.stack import StackEnv
from rll.stack_expert import StackExpert
from rll.stack_scores import GATE_MIN_PER_100, main

FEW = STACK_DEMO_SEEDS[:3]


def _run(tmp_path, **kw):
    code = main(["--runs-dir", str(tmp_path)], seeds=FEW, **kw)
    return code, sorted(tmp_path.iterdir())


def test_the_gate_is_90_of_100_on_development_v2_by_default():
    import inspect

    import rll.stack_scores as scores
    assert GATE_MIN_PER_100 == 90
    params = inspect.signature(scores.main).parameters
    assert params["seeds"].default == DEV_V2 and params["expert_factory"].default is StackExpert


def test_the_command_writes_a_new_folder_and_exits_zero_when_the_expert_and_the_null_checks_pass(tmp_path, capsys):
    code, (folder,) = _run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and folder.name.endswith("-stack-scores") and result["passed"] is True
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert result["seeds"] == [FEW[0], FEW[-1]] and result["n"] == 3
    assert result["expert"]["successes"] == 3 and result["null_problems"] == []
    assert result["foundation_lift_expert"]["successes"] == 0              # lifting alone is not stacking
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_an_expert_under_the_gate_fails_the_command(tmp_path):
    code, (folder,) = _run(tmp_path, expert_factory=lambda: HoldPolicy())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False and result["expert"]["successes"] == 0


def test_a_success_rule_that_a_do_nothing_policy_can_meet_fails_the_command(tmp_path, monkeypatch):
    import rll.stack_scores as scores

    class Always(StackEnv):
        def success(self):
            return True
    monkeypatch.setattr(scores, "StackEnv", Always)
    code, (folder,) = _run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["null_problems"] and result["foundation_lift_expert"]["successes"] == 3
    assert result["passed"] is False
