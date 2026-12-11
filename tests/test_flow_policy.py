"""P5 gate cycle 2: the flow policy draws fresh noise at each plan, seeded by the episode, and the gate can score a
trained flow folder without retraining it."""
import json
import shutil

import numpy as np
import pytest

from rll import design_gate, flow_policy, train_design

DEMOS = "vendor/teleop-il/datasets/human_demos_100"     # stands in for the expert demos: the logic is the same


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    runs = tmp_path_factory.mktemp("flow")
    args = ["--design", "flow", "--data", DEMOS, "--seed", "0", "--epochs", "1", "--width", "32", "--runs-dir", str(runs)]
    folder, _, _ = train_design.train_folder(train_design.parser().parse_args(args), args)
    return folder


def _observations():
    return np.random.default_rng(1).normal(0.0, 0.02, (1, 6)).astype(np.float32)


def test_each_plan_draws_new_noise_and_the_episode_seed_fixes_the_sequence(trained):
    policy, x = flow_policy.FreshNoise(trained), _observations()
    policy.start_episode(7)
    first, second = policy(x), policy(x)
    assert not np.array_equal(first, second)
    policy.start_episode(7)
    np.testing.assert_array_equal(policy(x), first)
    policy.start_episode(8)
    assert not np.array_equal(policy(x), first)


def _gate(trained, tmp_path, successes=100, seed="0", policy=None):
    args = ["--design", "flow", "--data", DEMOS, "--seed", seed, "--policy", str(policy or trained),
            "--runs-dir", str(tmp_path / "runs")]
    code = design_gate.main(args, scorer=lambda onnx, seeds, m, execute: [i < successes for i in range(len(seeds))],
                            null_checks=list)
    found = list((tmp_path / "runs").glob("*/result.json")) if (tmp_path / "runs").exists() else []
    return code, json.loads(found[0].read_text()) if found else None


def test_a_trained_folder_is_scored_without_retraining_and_says_how_noise_was_drawn(trained, tmp_path):
    code, result = _gate(trained, tmp_path)
    assert code == 0 and result["passed"] and result["trained_here"] is False
    assert result["train_episodes"] == 80 and "fresh" in result["noise"] and result["sampler_max_abs_diff"] <= 1e-4
    assert result["policy_folder"] == str(trained.resolve())


def test_a_rescored_folder_below_the_bar_fails(trained, tmp_path):
    assert _gate(trained, tmp_path, successes=89)[0] == 1


@pytest.mark.parametrize("damage", ["no run.json", "run.json not json", "rows edited", "train_episodes null",
                                    "execute edited", "policy.pt garbage", "velocity.onnx changed", "other seed"])
def test_a_folder_that_does_not_check_out_fails_without_a_traceback(trained, tmp_path, capsys, damage):
    bad = tmp_path / "bad"
    shutil.copytree(trained, bad)
    run = json.loads((bad / "run.json").read_text())
    if damage == "no run.json":
        (bad / "run.json").rename(bad / "run.was")
    elif damage == "run.json not json":
        (bad / "run.json").write_text("{")
    elif damage == "policy.pt garbage":
        (bad / "policy.pt").write_bytes(b"nonsense")
    elif damage == "velocity.onnx changed":
        (bad / "velocity.onnx").write_bytes((bad / "velocity.onnx").read_bytes() + b" ")
    elif damage != "other seed":
        run.update({"rows edited": {"rows": 5}, "train_episodes null": {"train_episodes": None},
                    "execute edited": {"execute": 5}}[damage])
        (bad / "run.json").write_text(json.dumps(run))
    code, result = _gate(trained, tmp_path, seed="1" if damage == "other seed" else "0", policy=bad)
    assert code == 1 and result is None
    assert capsys.readouterr().out.startswith("FAIL:")


def test_rescoring_is_for_flow_folders_only(trained, tmp_path, capsys):
    args = ["--design", "act", "--data", DEMOS, "--seed", "0", "--policy", str(trained), "--runs-dir", str(tmp_path)]
    assert design_gate.main(args, null_checks=list) == 1
    assert capsys.readouterr().out.startswith("FAIL:")
