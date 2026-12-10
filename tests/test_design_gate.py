"""C1 seams S6 and S7: the expert-clone gate command exits 0 only when the design lifts at least 90 of 100 development
seeds, the null checks pass and the exported network matches PyTorch; the gate seeds overlap nothing that trains."""
import json

import pytest
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll.design_gate import main
from rll.seeds import DEV_V2, HELD_OUT_V2

DEMOS = "vendor/teleop-il/datasets/human_demos_100"     # stands in for the expert demos: the gate's logic is the same


def _scorer(successes):
    return lambda onnx, seeds, m, execute: [i < successes for i in range(len(seeds))]


def _run(tmp_path, successes, nulls=(), design="mlp", data=DEMOS):
    args = ["--design", design, "--data", str(data), "--seed", "0", "--epochs", "1", "--runs-dir", str(tmp_path / "runs")]
    code = main(args, scorer=_scorer(successes), null_checks=lambda: list(nulls))
    (folder,) = (tmp_path / "runs").iterdir()
    return code, folder, json.loads((folder / "result.json").read_text())


def test_90_of_100_passes(tmp_path):
    code, folder, result = _run(tmp_path, 90)
    assert code == 0 and result["passed"] and result["successes"] == 90 and result["n"] == 100
    assert folder.name.endswith("-design-gate") and (folder / "table.txt").exists()


def test_89_of_100_fails_with_a_nonzero_exit(tmp_path):
    code, _, result = _run(tmp_path, 89)
    assert code == 1 and not result["passed"] and result["required"] == 90


def test_a_failed_null_check_fails_the_gate_even_at_100_of_100(tmp_path):
    code, _, result = _run(tmp_path, 100, nulls=["random policy succeeded 5/100"])
    assert code == 1 and result["null_problems"] == ["random policy succeeded 5/100"]


@pytest.mark.slow
def test_the_result_records_the_design_the_onnx_agreement_and_the_policy_folder(tmp_path):
    _code, folder, result = _run(tmp_path, 100, design="act")
    assert result["design"] == "act" and result["onnx_max_abs_diff"] < 1e-4 and result["seeds"] == [20000, 20099]
    assert (folder / result["policy_folder"] / "policy.onnx").exists()
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]


def test_the_gate_seeds_are_the_development_block_and_overlap_no_training_or_held_out_seed():
    assert list(DEV_SEEDS) == list(range(20_000, 20_100))
    for other in (set(range(10_000)), set(HELD_OUT_SEEDS), set(HELD_OUT_V2), set(DEV_V2)):
        assert set(DEV_SEEDS).isdisjoint(other)


def test_a_scorer_that_returns_fewer_than_100_outcomes_fails_the_gate(tmp_path):
    args = ["--design", "mlp", "--data", DEMOS, "--seed", "0", "--epochs", "1", "--runs-dir", str(tmp_path / "runs")]
    code = main(args, scorer=lambda onnx, seeds, m, execute: [True] * 10, null_checks=list)
    (folder,) = (tmp_path / "runs").iterdir()
    assert code == 1 and not json.loads((folder / "result.json").read_text())["passed"]


def test_training_on_fewer_than_80_demos_fails_the_gate_even_at_100_of_100(tmp_path):
    from teleop_il.dataset import DatasetWriter, read_dataset
    ds = read_dataset(DEMOS)
    writer = DatasetWriter(tmp_path / "small")
    for e in ds.episodes[:30]:
        writer.add(e)
    writer.close()
    code, _, result = _run(tmp_path, 100, data=tmp_path / "small")
    assert code == 1 and result["train_episodes"] < 80 and result["required_train_episodes"] == 80


@pytest.mark.slow
def test_the_real_null_checks_find_nothing_wrong_with_the_harness():
    from rll.design_gate import default_null_checks
    assert default_null_checks() == []


def test_workers_reach_the_scorer_and_the_result_when_given(tmp_path):
    seen = []

    def scorer(onnx, seeds, m, execute, workers=None):
        seen.append(workers)
        return [True] * len(seeds)

    args = ["--design", "mlp", "--data", DEMOS, "--seed", "0", "--epochs", "1", "--workers", "1",
            "--runs-dir", str(tmp_path / "runs")]
    assert main(args, scorer=scorer, null_checks=list) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    assert seen == [1] and json.loads((folder / "result.json").read_text())["workers"] == 1
