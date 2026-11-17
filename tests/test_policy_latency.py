"""C1: the latency command times one-observation calls of an exported policy and writes a new runs folder."""
import json

from rll.policy_latency import main
from rll.train_design import main as train

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


def test_it_times_single_observation_calls_and_writes_a_new_folder(tmp_path, capsys):
    assert train(["--design", "mlp", "--data", DEMOS, "--seed", "0", "--epochs", "1", "--train-episodes", "2",
                  "--runs-dir", str(tmp_path / "runs")]) == 0
    (policy,) = (tmp_path / "runs").iterdir()
    args = ["--policy", str(policy), "--calls", "50", "--runs-dir", str(tmp_path / "latency")]
    assert main(args) == 0 and main(args) == 0
    first, second = sorted((tmp_path / "latency").iterdir())
    assert first != second and first.name.endswith("-policy-latency")
    result = json.loads((first / "result.json").read_text())
    assert result["calls"] == 50 and 0 < result["median_ms"] <= result["p95_ms"] and result["design"] == "mlp"
    assert result["parameters"] > 0 and result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert f"{result['median_ms']:.3f}" in capsys.readouterr().out
