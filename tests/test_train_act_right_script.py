import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_act_right.sh"
SEEDS = (9605, 9653, 9668, 9606)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "memgate": """\
if [[ ${BLOCK_ONCE:-} == yes && ! -e memgate-blocked ]]; then
    touch memgate-blocked
    echo 'memgate blocked' >&2
    exit 5
fi
shift 3
command=("$@")
for i in "${!command[@]}"; do
    if [[ ${command[i]} == */lerobot_check/.venv/bin/python ]]; then
        command[i]=stub-trainer
        exec "${command[@]}"
    fi
done
exit 99
""",
        "stub-trainer": """\
[[ ! -e trainer-invoked ]] || exit 98
touch trainer-invoked
echo 'trainer called'
printf '%s\n' "$@"
exit "${TRAINER_EXIT:-7}"
""",
        "nvidia-smi": "echo 0\n",
        "sleep": "exit 0\n",
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def run(*args, block_once=False, trainer_exit=7):
        env = os.environ | {"BLOCK_ONCE": "yes" if block_once else "", "TRAINER_EXIT": str(trainer_exit)}
        return subprocess.run(["bash", SCRIPT, *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                              check=False, timeout=15)

    return run


def write_pair(tmp_path, *, seeds=SEEDS, indices=None, malformed=False):
    export = tmp_path / "explicit export"
    mix = tmp_path / "combined input"
    meta = export / "dataset" / "meta"
    meta.mkdir(parents=True)
    mix.mkdir(parents=True)
    if indices is None:
        indices = range(len(seeds))
    episodes = [{"episode_index": i, "seed": seed} for i, seed in zip(indices, seeds, strict=True)]
    (meta / "rll_episodes.json").write_text("{" if malformed else json.dumps({"episodes": episodes}), encoding="utf-8")
    (mix / "tasks.json").write_text(json.dumps({"episodes": [{"seed": seed} for seed in SEEDS]}), encoding="utf-8")
    return export, mix


def console_log(tmp_path):
    log, = (tmp_path / "runs").glob("*-sort-act-right/console.log")
    return log.read_text(encoding="utf-8")


def test_returns_trainer_exit_and_prints_default_selection(tmp_path, launch):
    export, mix = write_pair(tmp_path)
    completed = launch(export.name, mix.name)
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert "Selected 2 episodes" in completed.stdout
    log = console_log(tmp_path)
    assert f"--dataset.root={export.name}/dataset\n" in log
    assert "--dataset.episodes=[0,3]\n" in log
    assert "exit 7\n" in log


@pytest.mark.parametrize("difference", ["seed", "seed order", "episode index"])
def test_refuses_mismatched_export(tmp_path, launch, difference):
    options = {
        "seed": {"seeds": (*SEEDS[:-1], 9607)},
        "seed order": {"seeds": (*SEEDS[1:], SEEDS[0])},
        "episode index": {"indices": (0, 2, 1, 3)},
    }
    completed = launch(*write_pair(tmp_path, **options[difference]))
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "do not match" in completed.stderr
    assert not (tmp_path / "trainer-invoked").exists()
    assert not list((tmp_path / "runs").glob("*-sort-act-right"))


def test_retry_appends_to_console_log(tmp_path, launch):
    completed = launch(*write_pair(tmp_path), block_once=True)
    log = console_log(tmp_path)
    assert "memgate blocked\n" in log
    assert log.index("memgate blocked\n") < log.index("trainer called\n")
    assert completed.returncode == 7


def test_returns_exit_five_when_trainer_started(tmp_path, launch):
    completed = launch(*write_pair(tmp_path), trainer_exit=5)
    assert completed.returncode == 5, completed.stdout + completed.stderr
    assert "trainer called\n" in console_log(tmp_path)


def test_uses_explicit_skip_seeds(tmp_path, launch):
    completed = launch(*write_pair(tmp_path), "9605")
    assert "--dataset.episodes=[1,2,3]\n" in console_log(tmp_path)
    assert "Selected 3 episodes" in completed.stdout


def test_reports_malformed_export_in_one_line(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, malformed=True))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    line, = completed.stderr.splitlines()
    assert line.startswith("FAIL: ") and "rll_episodes.json" in line
    assert not (tmp_path / "trainer-invoked").exists()


def test_requires_export_and_merge_paths(tmp_path, launch):
    write_pair(tmp_path)
    completed = launch()
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "EXP MIX" in completed.stderr
    assert not (tmp_path / "trainer-invoked").exists()
