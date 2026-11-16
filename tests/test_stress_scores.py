"""S3: the stress_scores command: exit status, run folder, table. Small seed samples keep the tests fast; the real
command defaults to the whole development v2 block."""
import json
import subprocess
import sys

from teleop_il.evaluation import HoldPolicy

from rll.seeds import DEV_V2
from rll.stress_scores import main

FEW = DEV_V2[:5]


def test_the_command_exits_0_and_writes_a_run_folder_with_the_table_and_the_result(tmp_path, capsys):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-stress-scores")
    table = (folder / "table.txt").read_text()
    result = json.loads((folder / "result.json").read_text())
    assert table in capsys.readouterr().out
    assert [c["name"] for c in result["conditions"]] == ["standard", "turned"]
    turned = result["conditions"][1]
    assert turned["status"] == "kept" and turned["final"]["yaw_deg"] == [-45.0, 45.0] and turned["n"] == 5
    assert turned["null_problems"] == [] and "turned" in table and "kept" in table


def test_a_second_run_makes_a_second_folder_and_leaves_the_first_alone(tmp_path):
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2])
    first = {p.name: (p / "result.json").read_text() for p in tmp_path.iterdir()}
    main(["--runs-dir", str(tmp_path)], seeds=FEW[:2])
    assert len(list(tmp_path.iterdir())) == 2
    assert all((tmp_path / name / "result.json").read_text() == text for name, text in first.items())


def test_an_expert_that_cannot_lift_standard_exits_non_zero_and_still_writes_its_folder(tmp_path):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW[:2], expert_factory=HoldPolicy) != 0
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "result.json").read_text())["conditions"][0]["status"] == "failed"


def test_the_module_runs_as_a_command_without_pythonpath():
    done = subprocess.run([sys.executable, "-m", "rll.stress_scores", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "--runs-dir" in done.stdout
