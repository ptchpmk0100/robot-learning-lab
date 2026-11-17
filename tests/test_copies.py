"""S2: condition copies: kept only if the cube lifts, replayable from what is stored, named in the manifest, drawn from
the declared seed block only."""
import json

import numpy as np
import pytest
from teleop_il.dataset import read_dataset

from rll.condition import HEAVY_SLIPPERY, TURNED, Condition
from rll.condition_env import ConditionEnv
from rll.copies import generate
from rll.seeds import CONDITION_COPY_SEEDS

DEMOS = "vendor/teleop-il/datasets/human_demos_100"
CONDITIONS = (TURNED, HEAVY_SLIPPERY)
SEEDS = CONDITION_COPY_SEEDS[:4]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("copies") / "out"
    generate(DEMOS, out, conditions=CONDITIONS, seeds=SEEDS)
    return out


def _condition_of(manifest, name):
    ranges = manifest["transform"]["conditions"][name]
    return Condition(name, **{k: tuple(v) for k, v in ranges.items()})


def test_every_kept_copy_lifts_when_replayed_from_the_stored_targets_in_a_fresh_env(made):
    ds = read_dataset(made)
    assert len(ds.episodes) >= 1
    for e, entry in zip(ds.episodes, ds.manifest["episodes"]):
        cond = _condition_of(ds.manifest, ds.manifest["transform"]["copies"][entry["file"]]["condition"])
        env = ConditionEnv(cond)
        env.reset(e.seed)
        for action in e.joint_targets:
            env.step(action)
            if env.success():
                break
        assert env.success(), f"{entry['file']} does not lift on replay"


def test_the_manifest_names_the_source_demo_the_seed_the_condition_and_its_draw(made):
    manifest = read_dataset(made).manifest
    copies = manifest["transform"]["copies"]
    source_files = {e["file"] for e in read_dataset(DEMOS).manifest["episodes"]}
    seeds = {e["file"]: e["seed"] for e in manifest["episodes"]}
    assert copies and set(copies) == set(seeds)
    for name, c in copies.items():
        assert c["source_file"] in source_files and c["disturbance"] is None
        condition = _condition_of(manifest, c["condition"])
        assert seeds[name] in SEEDS
        draw = c["draw"]       # whatever the draw did, it must lie inside the ranges the condition declares
        for axis in ("yaw_deg", "half_edge", "mass_scale", "friction_scale"):
            lo, hi = getattr(condition, axis)
            assert lo <= draw[axis] <= hi, f"{name}: {axis} {draw[axis]} outside {(lo, hi)}"
        lo, hi = condition.start_offset_rad
        assert all(lo <= v <= hi for v in draw["start_offset"])
    assert manifest["transform"]["counts"]["tried"] == len(SEEDS)


def test_a_seed_outside_the_declared_block_is_refused(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        generate(DEMOS, tmp_path / "out", conditions=CONDITIONS, seeds=(1500,))
    assert not (tmp_path / "out").exists()


def test_a_condition_that_pushes_or_corrupts_the_observation_is_refused(tmp_path):
    from rll.condition import NOISE, PUSH
    for bad in (PUSH, NOISE):
        with pytest.raises(ValueError, match=bad.name):
            generate(DEMOS, tmp_path / bad.name, conditions=(bad,), seeds=SEEDS[:1])


def test_the_source_demos_are_left_untouched(made, tmp_path):
    import hashlib
    from pathlib import Path
    before = hashlib.sha256((Path(DEMOS) / "manifest.json").read_bytes()).hexdigest()
    assert read_dataset(made).manifest["transform"]["source"]["manifest_sha256"] == before


def test_the_command_writes_a_new_run_folder_each_time_and_reports_tried_and_kept_per_condition(tmp_path, capsys):
    from rll.copies import main
    for _ in range(2):
        assert main([DEMOS, "--runs-dir", str(tmp_path)], seeds=SEEDS, conditions=CONDITIONS) == 0
    first, second = sorted(tmp_path.iterdir())
    assert first.name.endswith("-condition-copies") and second != first
    counts = read_dataset(first / "dataset").manifest["transform"]["counts"]
    assert set(counts["by_condition"]) == {"turned", "heavy_slippery"}
    assert all(v["tried"] == 2 and 0 <= v["kept"] <= 2 for v in counts["by_condition"].values())
    assert "turned" in capsys.readouterr().out
