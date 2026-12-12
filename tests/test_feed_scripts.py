"""The memorize-test diagnostics print one FAIL line and exit 1 on a bad input, never a traceback."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], capture_output=True, text=True, cwd=ROOT, check=False)


def assert_clean_fail(result):
    assert result.returncode == 1
    assert result.stdout.startswith("FAIL")
    assert "Traceback" not in result.stdout + result.stderr


def test_replay_fails_cleanly_on_a_missing_folder(tmp_path):
    assert_clean_fail(run("replay_stored_actions.py", "--demos", str(tmp_path / "nothing"), "--episodes", "0"))


def test_replay_fails_cleanly_on_a_malformed_task_list(tmp_path):
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [None]}))
    assert_clean_fail(run("replay_stored_actions.py", "--demos", str(tmp_path), "--episodes", "0"))


def test_replay_fails_cleanly_on_an_episode_that_is_not_listed(tmp_path):
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": []}))
    assert_clean_fail(run("replay_stored_actions.py", "--demos", str(tmp_path), "--episodes", "5"))


def test_render_never_overwrites_its_output(tmp_path):
    out = tmp_path / "first.npz"
    out.write_bytes(b"keep")
    assert_clean_fail(run("feed_render_first.py", "--seed", "9400", "--tray", "left", "--out", str(out)))
    assert out.read_bytes() == b"keep"


def test_compare_fails_cleanly_on_a_missing_render(tmp_path):
    assert_clean_fail(run("feed_compare.py", "--checkpoint", str(tmp_path), "--dataset", str(tmp_path), "--episode", "0",
                          "--rendered", str(tmp_path / "missing.npz")))


def chunk(tmp_path, demos, *extra, with_config=True):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    if with_config:
        (checkpoint / "config.json").write_text("{}")
    return run("chunk_from_demo_state.py", "--checkpoint", str(checkpoint), "--demos", str(demos), *extra)


def test_chunk_fails_cleanly_on_a_folder_that_is_not_a_checkpoint(tmp_path):
    assert_clean_fail(chunk(tmp_path, tmp_path, with_config=False))


def test_chunk_fails_cleanly_on_a_missing_demo_folder(tmp_path):
    assert_clean_fail(chunk(tmp_path, tmp_path / "nothing"))


def test_chunk_refuses_a_seed_that_is_not_a_demonstration_seed(tmp_path):
    entry = {"file": "episode_00000.npz", "seed": 20001, "sentence": "Put the green cube in the left tray."}
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [entry]}))
    result = chunk(tmp_path, tmp_path, "--episodes", "0")
    assert_clean_fail(result)
    assert "below 10000" in result.stdout


def test_chunk_fails_cleanly_on_a_block_of_zero(tmp_path):
    assert_clean_fail(chunk(tmp_path, tmp_path, "--block", "0"))
