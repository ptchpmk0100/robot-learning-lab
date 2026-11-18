"""G1 seam 5: place_demos: scripted-expert demonstrations written to a new dataset folder."""
import json

from teleop_il.dataset import read_dataset
from teleop_il.evaluation import HoldPolicy

from rll.place_demos import main
from rll.seeds import PLACE_DEMO_SEEDS

FEW = PLACE_DEMO_SEEDS[:3]


def test_the_command_writes_a_new_dataset_of_successful_place_episodes_and_exits_zero(tmp_path):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-place-demos")
    data = read_dataset(folder / "dataset")
    assert [e.seed for e in data.episodes] == list(FEW) and all(e.success for e in data.episodes)
    assert all("target" in e.initial_state for e in data.episodes)
    run = json.loads((folder / "run.json").read_text())
    assert run["seeds"] == [FEW[0], FEW[-1]] and run["successes"] == 3 and run["command"][:6] == [
        "env", "-u", "PYTHONPATH", "uv", "run", "python"]


def test_an_expert_that_fails_makes_the_command_fail_loudly(tmp_path):
    assert main(["--runs-dir", str(tmp_path)], seeds=FEW, expert_factory=lambda: HoldPolicy()) == 1


def test_seeds_outside_the_demo_block_are_refused(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        main(["--runs-dir", str(tmp_path)], seeds=(10_000,))
    assert list(tmp_path.iterdir()) == []
