import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import opening_chunks as oc


def test_pair_gaps_are_zero_for_identical_chunks_and_exact_for_a_known_gap():
    same = np.zeros((2, 6, 6))
    rows = oc.pair_gaps(same, same, ["left", "left"], 3)
    assert rows == [(0, 1, 0.0, 0.0)]
    policy = np.zeros((2, 6, 6))
    policy[1, 3, 2] = 0.25
    demo = np.zeros((2, 6, 6))
    demo[1, 3, 4] = -0.5
    rows = oc.pair_gaps(policy, demo, ["left", "left"], 3)
    assert rows == [(0, 1, 0.25, 0.5)]


def test_only_pairs_with_the_same_tray_are_compared():
    chunks = np.zeros((4, 4, 6))
    chunks[2] += 1.0
    rows = oc.pair_gaps(chunks, chunks, ["left", "left", "middle", "middle"], 1)
    assert [(a, b) for a, b, _, _ in rows] == [(0, 1), (2, 3)]


def test_step_beyond_the_chunk_is_refused():
    with pytest.raises(ValueError, match="action index"):
        oc.pair_gaps(np.zeros((2, 4, 6)), np.zeros((2, 4, 6)), ["left", "left"], 4)


def _fail_line(capsys, argv):
    assert oc.main(argv) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("FAIL:")


def test_missing_demo_folder_is_one_fail_line(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(tmp_path / "none"), "--episodes", "0,1"])


def test_malformed_tasks_json_is_one_fail_line(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    demos = tmp_path / "demos"
    demos.mkdir()
    (demos / "tasks.json").write_text(json.dumps({"episodes": [None, None]}))
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(demos), "--episodes", "0,1"])


def test_seed_at_or_above_10000_is_refused(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    demos = tmp_path / "demos"
    demos.mkdir()
    entry = {"file": "e.npz", "seed": 60001, "sentence": "Put the green cube in the left tray."}
    (demos / "tasks.json").write_text(json.dumps({"episodes": [entry, entry]}))
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(demos), "--episodes", "0,1"])


def test_checkpoint_without_config_is_one_fail_line(tmp_path, capsys):
    _fail_line(capsys, ["--checkpoint", str(tmp_path), "--demos", str(tmp_path), "--episodes", "0,1"])


def test_fewer_than_two_episodes_or_a_bad_action_index_is_one_fail_line(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(tmp_path), "--episodes", "0"])
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(tmp_path), "--episodes", "0,1", "--action", "-1"])


def test_script_starts_when_run_the_way_the_docstring_says(tmp_path):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-I", str(root / "scripts" / "opening_chunks.py"), "--help"],
                          cwd=tmp_path, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-400:]
    assert "--action" in done.stdout
