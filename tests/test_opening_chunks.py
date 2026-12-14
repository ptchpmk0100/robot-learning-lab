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


def _chunks(vectors):
    out = np.zeros((len(vectors), 4, 6))
    for i, v in enumerate(vectors):
        out[i, 2] = v
    return out


def test_cosine_is_one_for_the_same_direction_minus_one_for_opposite_and_zero_for_square():
    demo = _chunks([[0] * 6, [1, 0, 0, 0, 0, 0]])
    same = _chunks([[0] * 6, [3, 0, 0, 0, 0, 0]])
    opposite = _chunks([[0] * 6, [-2, 0, 0, 0, 0, 0]])
    square = _chunks([[0] * 6, [0, 5, 0, 0, 0, 0]])
    assert oc.pair_cosines(same, demo, ["left", "left"], 2) == [(0, 1, pytest.approx(1.0))]
    assert oc.pair_cosines(opposite, demo, ["left", "left"], 2) == [(0, 1, pytest.approx(-1.0))]
    assert oc.pair_cosines(square, demo, ["left", "left"], 2) == [(0, 1, pytest.approx(0.0))]


def test_cosine_uses_the_difference_not_the_position():
    demo = _chunks([[1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1]])
    policy = _chunks([[9, 9, 9, 9, 9, 9], [9.5, 9, 9, 9, 9, 9]])
    assert oc.pair_cosines(policy, demo, ["right", "right"], 2)[0][2] == pytest.approx(1.0)


def test_zero_length_difference_gives_none_never_nan():
    demo = _chunks([[0] * 6, [1, 0, 0, 0, 0, 0]])
    still = _chunks([[0.5] * 6, [0.5] * 6])
    assert oc.pair_cosines(still, demo, ["left", "left"], 2) == [(0, 1, None)]
    assert oc.pair_cosines(demo, still, ["left", "left"], 2) == [(0, 1, None)]


def test_cosine_refuses_an_action_outside_the_chunk_and_skips_other_trays():
    chunks = _chunks([[0] * 6, [1] * 6, [0] * 6, [2] * 6])
    with pytest.raises(ValueError):
        oc.pair_cosines(chunks, chunks, ["a", "a", "b", "b"], 9)
    rows = oc.pair_cosines(chunks, chunks, ["a", "a", "b", "b"], 2)
    assert [(a, b) for a, b, _ in rows] == [(0, 1), (2, 3)]


def test_cosine_with_nan_in_a_chunk_is_none_not_a_number():
    demo = _chunks([[0] * 6, [1, 0, 0, 0, 0, 0]])
    bad = _chunks([[0] * 6, [np.nan, 0, 0, 0, 0, 0]])
    assert oc.pair_cosines(bad, demo, ["left", "left"], 2) == [(0, 1, None)]


def test_table_prints_undefined_and_one_fail_line_for_a_zero_pair(capsys):
    lines, failed = oc.format_table([(0, 1, 0.2, 0.4, 0.9), (2, 3, 0.0, 0.3, None)],
                                    [0, 1, 2, 3], ["left", "left", "middle", "middle"], 10)
    assert failed is True
    text = "\n".join(lines)
    assert "| 0.90" in text and "undefined" in text and "nan" not in text.lower()
    assert sum(line.startswith("FAIL") for line in lines) == 1


def test_queue_length_reads_n_action_steps_or_none(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"n_action_steps": 50, "chunk_size": 50}')
    assert oc.queue_length(config) == 50
    config.write_text("{}")
    assert oc.queue_length(config) is None


def test_action_beyond_the_checkpoint_queue_is_one_fail_line(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"n_action_steps": 8}')
    assert oc.main(["--checkpoint", str(ckpt), "--demos", str(tmp_path), "--episodes", "0,1", "--action", "10"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("FAIL:") and "n_action_steps 8" in out[0]


def test_malformed_checkpoint_config_is_one_fail_line(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{not json")
    _fail_line(capsys, ["--checkpoint", str(ckpt), "--demos", str(tmp_path), "--episodes", "0,1"])
