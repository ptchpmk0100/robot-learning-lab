"""G1 seam 3: the place_scores command: the expert's gate on development v2 and the null checks, as a command that exits
non-zero when anything fails."""
import json

from teleop_il.evaluation import HoldPolicy

from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.place_scores import GATE_MIN_PER_100, main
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
    assert code == 0 and folder.name.endswith("-place-scores") and result["passed"] is True
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert result["seeds"] == [DEV_V2[0], DEV_V2[3]] and result["n"] == 4
    assert result["expert"]["successes"] == 4 and result["null_problems"] == []
    assert result["foundation_lift_expert"]["successes"] == 0              # lifting alone is not placing
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_an_expert_under_the_gate_fails_the_command(tmp_path):
    code, (folder,) = _run(tmp_path, expert_factory=lambda: HoldPolicy())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False and result["expert"]["successes"] == 0


def test_a_success_rule_that_a_do_nothing_policy_can_meet_fails_the_command(tmp_path, monkeypatch):
    import rll.place_scores as scores

    class Always(PlaceEnv):
        def success(self):
            return True
    monkeypatch.setattr(scores, "PlaceEnv", Always)
    code, (folder,) = _run(tmp_path)
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["null_problems"] and result["foundation_lift_expert"]["successes"] == 4
    assert result["passed"] is False


def test_the_default_expert_is_the_place_expert():
    import inspect

    import rll.place_scores as scores
    assert inspect.signature(scores.main).parameters["expert_factory"].default is PlaceExpert


# ---- policies on development v2: a measurement, never a gate ------------------------------------------------------------

def test_a_policy_is_scored_next_to_the_expert_and_a_low_score_does_not_fail_the_command(tmp_path):
    code = main(["--runs-dir", str(tmp_path), "--policy", "some/folder"], seeds=FEW, policy_factory=lambda path: HoldPolicy())
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["passed"] is True
    assert [p["path"] for p in result["policies"]] == ["some/folder"]
    assert result["policies"][0]["successes"] == 0 and result["policies"][0]["n"] == 4
    assert "some/folder" in (folder / "table.txt").read_text()


def test_a_policy_that_places_is_counted_from_simulator_state(tmp_path):
    main(["--runs-dir", str(tmp_path), "--policy", "p"], seeds=FEW, policy_factory=lambda path: PlaceExpert())
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "result.json").read_text())["policies"][0]["successes"] == 4


def test_the_failed_seeds_of_the_expert_and_of_each_policy_are_in_the_result(tmp_path):
    main(["--runs-dir", str(tmp_path), "--policy", "p"], seeds=FEW, policy_factory=lambda path: HoldPolicy())
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert result["expert"]["failed_seeds"] == [] and result["policies"][0]["failed_seeds"] == list(FEW)
