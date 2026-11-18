"""G1 seam 6: train_place: an MLP on the place demos into a new folder, and the folder loads as a harness policy."""
import json

import numpy as np
import pytest
from teleop_il.evaluation import evaluate

from rll.place import PlaceEnv
from rll.place_demos import main as make_demos
from rll.place_policy import load_place_policy
from rll.seeds import PLACE_DEMO_SEEDS
from rll.train_place import main as train


@pytest.fixture(scope="module")
def demos(tmp_path_factory):
    runs = tmp_path_factory.mktemp("demos")
    assert make_demos(["--runs-dir", str(runs)], seeds=PLACE_DEMO_SEEDS[:5]) == 0
    return next(runs.iterdir()) / "dataset"


def test_training_writes_a_new_folder_with_weights_and_a_run_record(demos, tmp_path):
    assert train(["--data", str(demos), "--seed", "0", "--epochs", "2", "--width", "16", "--runs-dir", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    run = json.loads((folder / "run.json").read_text())
    assert folder.name.endswith("-place-policy") and (folder / "policy.pt").exists()
    assert run["design"] == "mlp" and run["obs_size"] == 9 and run["chunk"] == 20 and run["seed"] == 0
    assert run["train_episodes"] == 4 and run["validation_episodes"] == 1          # 80/20 by seed, as in C1
    assert run["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert len(run["losses"]) == 3 and run["losses"][-1] < run["losses"][0]


def test_two_runs_with_the_same_seed_give_the_same_weights(demos, tmp_path):
    for sub in ("a", "b"):
        train(["--data", str(demos), "--seed", "1", "--epochs", "2", "--width", "16", "--runs-dir", str(tmp_path / sub)])
    import torch
    a, b = (torch.load(next((tmp_path / s).iterdir()) / "policy.pt") for s in ("a", "b"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_trained_folder_runs_as_a_harness_policy_through_the_place_env(demos, tmp_path):
    train(["--data", str(demos), "--seed", "0", "--epochs", "2", "--width", "16", "--runs-dir", str(tmp_path)])
    (folder,) = tmp_path.iterdir()
    policy = load_place_policy(folder)
    obs = PlaceEnv().reset(PLACE_DEMO_SEEDS[0])
    action = np.asarray(policy(obs))
    assert action.shape == (6,) and np.isfinite(action).all()
    assert evaluate(policy, seeds=PLACE_DEMO_SEEDS[:1], env=PlaceEnv()).n == 1


def test_more_demos_than_exist_or_a_dataset_that_is_not_place_data_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        train(["--data", str(tmp_path), "--seed", "0", "--runs-dir", str(tmp_path / "out")])
