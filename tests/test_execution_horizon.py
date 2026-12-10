"""Re-scoring a chunked policy with fewer actions executed per prediction, or with temporal ensembling, without retraining.
Default off: without the flags the server command and result.json are what they were."""
import importlib.util
import json
from pathlib import Path

import pytest

from rll import policy_harness as h

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lerobot_policy_server", ROOT / "tools" / "lerobot_policy_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


def test_no_execution_option_leaves_the_config_untouched():
    assert server.execution_overrides(100, None, None) == {}


def test_fewer_actions_per_prediction_sets_n_action_steps():
    assert server.execution_overrides(100, 10, None) == {"n_action_steps": 10}


def test_temporal_ensembling_executes_one_action_per_prediction():
    assert server.execution_overrides(100, None, 0.01) == {"temporal_ensemble_coeff": 0.01, "n_action_steps": 1}


@pytest.mark.parametrize("steps,coeff", [(0, None), (101, None), (10, 0.01), (None, float("nan"))])
def test_an_impossible_execution_option_is_refused(steps, coeff):
    with pytest.raises(SystemExit):
        server.execution_overrides(100, steps, coeff)


def test_the_server_command_is_unchanged_by_default_and_carries_the_options_when_given():
    base = h._server_command("lerobot", "/tmp")
    assert "--n-action-steps" not in base and "--temporal-ensemble" not in base
    assert h._server_command("lerobot", "/tmp", n_action_steps=20)[-2:] == ["--n-action-steps", "20"]
    assert h._server_command("lerobot", "/tmp", temporal_ensemble=0.01)[-2:] == ["--temporal-ensemble", "0.01"]


def _score(tmp_path, *args, **kw):
    return h.main(["score", "--runs-dir", str(tmp_path), *args], **kw)


FEW = {"dev": (40_000, 40_001), "held-out": (30_000, 30_001)}


def test_default_result_has_no_execution_key(tmp_path):
    assert _score(tmp_path, "--policy", "do-nothing", "--task", "lift", seed_blocks=FEW) == 0
    result = json.loads(next(tmp_path.glob("*/result.json")).read_text())
    assert "execution" not in result


def test_an_execution_option_is_refused_for_a_policy_that_is_not_a_lerobot_checkpoint(tmp_path, capsys):
    assert _score(tmp_path, "--policy", "do-nothing", "--n-action-steps", "10", seed_blocks=FEW) == 1
    assert "FAIL" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_both_execution_options_together_are_refused(tmp_path, capsys):
    assert _score(tmp_path, "--policy", f"lerobot:{tmp_path}", "--n-action-steps", "10", "--temporal-ensemble", "0.01",
                  seed_blocks=FEW) == 1
    assert "FAIL" in capsys.readouterr().out


def test_held_out_with_an_execution_option_still_needs_a_checkpoint_label(tmp_path, capsys):
    assert _score(tmp_path, "--policy", f"lerobot:{tmp_path}", "--seeds", "held-out", "--n-action-steps", "10",
                  seed_blocks=FEW) == 1
    assert "--checkpoint" in capsys.readouterr().out


def test_the_horizon_tuning_block_is_its_own_100_training_range_seeds_and_the_harness_offers_it():
    from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

    from rll import seeds
    block = seeds.ACT_HORIZON_TUNE_SEEDS
    assert block == tuple(range(9_300, 9_400)) and h.SEED_BLOCKS["horizon-tune"] == block
    others = [set(v) for k, v in vars(seeds).items() if k.isupper() and k != "ACT_HORIZON_TUNE_SEEDS"]
    for other in [*others, set(range(2_000)), set(HELD_OUT_SEEDS), set(DEV_SEEDS)]:
        assert other.isdisjoint(block)


@pytest.mark.parametrize("flag", ["--n-action", "--temporal"])
def test_a_shortened_flag_is_refused_because_the_run_could_not_be_labelled(tmp_path, flag):
    with pytest.raises(SystemExit):
        _score(tmp_path, "--policy", f"lerobot:{tmp_path}", flag, "1", seed_blocks=FEW)
