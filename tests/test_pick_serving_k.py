import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

import pytest

from scripts import pick_serving_k as psk

SEEDS = {"left": [9400, 9401], "middle": [9507, 9508], "right": [9611, 9612]}


def make(tmp_path, name, tray, k, successes, **over):
    """One E1 result folder: the old checkpoint, one tray's two demonstration seeds, served at k actions per prediction."""
    folder = tmp_path / name
    folder.mkdir()
    seeds = over.pop("seeds", SEEDS[tray])
    data = {"seed_block": "list:" + ",".join(map(str, seeds)), "seeds": seeds, "policy": "lerobot-cuda:ckpt003000",
            "execution": {"n_action_steps": k}, "null_problems": [], "passed": False,
            "trays": [{"tray": tray, "n": len(seeds), "successes": successes,
                       "null": {"n": len(seeds), "do_nothing": 0, "random": 0}}]}
    data.update(over)
    (folder / "result.json").write_text(json.dumps(data))
    return str(folder)


def six(tmp_path, k10=(0, 0, 0), k5=(0, 0, 0)):
    out = []
    for k, counts in ((10, k10), (5, k5)):
        for tray, successes in zip(SEEDS, counts, strict=True):
            out.append(make(tmp_path, f"k{k}-{tray}", tray, k, successes))
    return out


def run(args, capsys):
    code = psk.main(args)
    seen = capsys.readouterr()
    return code, seen.out, seen.err


def test_two_of_six_at_one_k_is_a_lever_and_the_row_names_that_k(tmp_path, capsys):
    code, out, _ = run(six(tmp_path, k10=(1, 1, 0)), capsys)
    assert code == 0
    assert "K=10: left 1/2, middle 1/2, right 0/2, total 2/6" in out
    assert "K=5: left 0/2, middle 0/2, right 0/2, total 0/6" in out
    assert out.strip().splitlines()[-1] == "lever: yes, K=10 reached 2 of 6"


def test_one_of_six_counts_as_under_two(tmp_path, capsys):
    code, out, _ = run(six(tmp_path, k10=(1, 0, 0), k5=(0, 0, 1)), capsys)
    assert code == 0
    assert out.strip().splitlines()[-1] == "lever: no (no K reached 2 of 6)"


def test_the_k_with_more_successes_is_named_and_a_tie_goes_to_the_larger_k(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, out, _ = run(six(tmp_path / "a", k10=(1, 1, 0), k5=(1, 1, 1)), capsys)
    assert out.strip().splitlines()[-1] == "lever: yes, K=5 reached 3 of 6"
    _, out, _ = run(six(tmp_path / "b", k10=(1, 1, 0), k5=(1, 0, 1)), capsys)
    assert out.strip().splitlines()[-1] == "lever: yes, K=10 reached 2 of 6"


def test_it_reads_the_folders_in_any_order(tmp_path, capsys):
    folders = six(tmp_path, k10=(2, 0, 0))
    code, out, _ = run(list(reversed(folders)), capsys)
    assert code == 0 and "total 2/6" in out


@pytest.mark.parametrize("count", [0, 5, 7])
def test_it_wants_exactly_six_folders(tmp_path, capsys, count):
    folders = (six(tmp_path) * 2)[:count]
    code, out, err = run(folders, capsys)
    assert code == 1 and out == ""
    assert err.splitlines() == [f"FAIL: expected 6 result folders (3 trays x K=10 and K=5), got {count}"]


def _bad(tmp_path, capsys, index, mutate):
    folders = six(tmp_path)
    path = Path(folders[index]) / "result.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    code, out, err = run(folders, capsys)
    assert code == 1 and out == ""
    assert len(err.splitlines()) == 1 and err.startswith("FAIL: ")
    return err


def test_a_missing_result_file_is_one_fail_line(tmp_path, capsys):
    folders = six(tmp_path)
    (Path(folders[2]) / "result.json").unlink()
    code, _, err = run(folders, capsys)
    assert code == 1 and err.count("\n") == 1 and err.startswith("FAIL: ")


def test_a_file_that_is_not_json_is_one_fail_line(tmp_path, capsys):
    folders = six(tmp_path)
    (Path(folders[0]) / "result.json").write_text("{not json")
    code, _, err = run(folders, capsys)
    assert code == 1 and err.count("\n") == 1 and err.startswith("FAIL: ")


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("trays"), lambda d: d.update(trays=None), lambda d: d.update(trays=[]),
    lambda d: d.update(trays=[None]), lambda d: d["trays"][0].pop("successes"),
    lambda d: d["trays"][0].update(successes="2"), lambda d: d["trays"][0].update(successes=True),
    lambda d: d["trays"][0].update(successes=3), lambda d: d.update(execution=None),
    lambda d: d.update(execution={}), lambda d: d.update(execution={"n_action_steps": "10"}),
    lambda d: d.update(seed_block=None), lambda d: d.update(seeds=[1, 2]), lambda d: d.update(seeds="9400,9401"),
    lambda d: d.update(policy=None), lambda d: d.update(null_problems=None),
])
def test_a_malformed_or_wrong_field_is_one_fail_line_never_a_traceback(tmp_path, capsys, mutate):
    _bad(tmp_path, capsys, 0, mutate)


def test_a_failed_null_check_is_refused(tmp_path, capsys):
    err = _bad(tmp_path, capsys, 1, lambda d: d.update(null_problems=["do-nothing policy succeeded 1/2"]))
    assert "null" in err


def test_a_result_that_is_not_a_listed_diagnosis_is_refused(tmp_path, capsys):
    err = _bad(tmp_path, capsys, 0, lambda d: d.update(seed_block="tune", passed=True))
    assert "list:" in err


def test_other_demonstration_seeds_are_refused(tmp_path, capsys):
    folders = six(tmp_path)
    folders[0] = make(tmp_path, "wrong-seeds", "left", 10, 0, seeds=[9402, 9403])
    code, _, err = run(folders, capsys)
    assert code == 1 and "9400" in err and err.count("\n") == 1


def test_a_k_other_than_10_and_5_is_refused(tmp_path, capsys):
    folders = six(tmp_path)
    folders[0] = make(tmp_path, "k20", "left", 20, 0)
    code, _, err = run(folders, capsys)
    assert code == 1 and "K=10 and K=5" in err


def test_one_tray_twice_at_the_same_k_is_refused(tmp_path, capsys):
    folders = six(tmp_path)
    folders[1] = make(tmp_path, "left-again", "left", 10, 0)
    code, _, err = run(folders, capsys)
    assert code == 1 and "left" in err and err.count("\n") == 1


def test_two_different_checkpoints_are_refused(tmp_path, capsys):
    err = _bad(tmp_path, capsys, 3, lambda d: d.update(policy="lerobot-cuda:another"))
    assert "checkpoint" in err
