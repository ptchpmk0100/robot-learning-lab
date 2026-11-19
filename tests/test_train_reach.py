"""H1 seam 6: train_reach: PPO into a new folder, and the folder loads as a harness policy."""
import json

import numpy as np
import torch
from teleop_il.evaluation import evaluate

from rll.reach import ReachEnv
from rll.reach_policy import load_reach_policy
from rll.seeds import DEV_V2
from rll.train_reach import main as train

TINY = ["--steps", "256", "--n-envs", "2", "--n-steps", "16", "--minibatch", "16"]


def test_training_writes_a_new_folder_with_weights_a_log_and_a_run_record(tmp_path):
    assert train(["--seed", "0", *TINY, "--runs-dir", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    run = json.loads((folder / "run.json").read_text())
    assert folder.name.endswith("-reach-policy") and (folder / "policy.pt").exists()
    assert run["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert run["seed"] == 0 and run["steps"] == 256 and run["obs_size"] == 12 and run["act_size"] == 5
    assert run["config"]["n_envs"] == 2 and run["config"]["lr"] == 3e-4
    assert run["reward"] == {"dist_scale": 10.0, "action_penalty": 0.01, "success_bonus": 1.0}
    assert run["episode_seed_block"] == [6000, 6999]
    lines = [json.loads(line) for line in (folder / "train_log.jsonl").read_text().splitlines()]
    assert len(lines) == 8 and lines[-1]["steps"] == 256


def test_two_runs_with_the_same_seed_give_the_same_weights(tmp_path):
    for sub in ("a", "b"):
        train(["--seed", "1", *TINY, "--runs-dir", str(tmp_path / sub)])
    a, b = (torch.load(next((tmp_path / s).iterdir()) / "policy.pt") for s in ("a", "b"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_reward_weights_are_arguments_and_are_recorded(tmp_path):
    train(["--seed", "0", *TINY, "--dist-scale", "5", "--success-bonus", "2", "--runs-dir", str(tmp_path)])
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "run.json").read_text())["reward"]["dist_scale"] == 5.0
    assert json.loads((folder / "run.json").read_text())["reward"]["success_bonus"] == 2.0


def test_the_folder_loads_as_a_policy_the_foundation_scorer_runs(tmp_path):
    train(["--seed", "0", *TINY, "--runs-dir", str(tmp_path)])
    (folder,) = tmp_path.iterdir()
    policy = load_reach_policy(folder)
    result = evaluate(policy, seeds=DEV_V2[:2], env=ReachEnv())
    assert result.n == 2
    obs = ReachEnv().reset(DEV_V2[0])
    policy.reset()
    first = np.array(policy(obs))
    policy.reset()
    assert np.array_equal(first, policy(obs))                       # deterministic, and reset forgets the commanded pose
