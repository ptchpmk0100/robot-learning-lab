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
