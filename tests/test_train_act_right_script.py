import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_act_right.sh"
SEEDS = (9605, 9653, 9668, 9606)
RIGHT = "Put the green cube in the right tray."
LEFT = "Put the green cube in the left tray."
MIDDLE = "Put the green cube in the middle tray."


SEQUENCE_STUB = """\
n=$(( $(cat {tag}.n 2>/dev/null || echo 0) + 1 ))
echo $n > {tag}.n
line=$(sed -n "${{n}}p" {seq} 2>/dev/null)
[[ -n $line ]] || line=$(tail -n 1 {seq} 2>/dev/null)
line=${{line:-{default}}}
echo "{tag} $line" >> events.log
{found}
[[ "{tag}" == smi ]] && echo "$line"
exit 0
"""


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
echo train >> events.log
echo 'trainer called'
printf '%s\n' "$@"
exit "${TRAINER_EXIT:-7}"
""",
        # nvidia-smi and pgrep follow a scripted sequence (files smi.seq, pgrep.seq in the working folder; the last line
        # repeats). pgrep line "found" exits 0, anything else exits 1. Every call and every trainer start goes to events.log.
        "nvidia-smi": SEQUENCE_STUB.format(seq="smi.seq", default="0", tag="smi", found=""),
        "pgrep": SEQUENCE_STUB.format(seq="pgrep.seq", default="none", tag="pgrep", found="[[ $line == found ]] && echo 4242; [[ $line == found ]]; exit $?"),
        "sleep": 'echo "sleep $1" >> events.log\nexit 0\n',
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.delenv("TRAY", raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def run(*args, block_once=False, trainer_exit=7, tray=None):
        env = os.environ | {"BLOCK_ONCE": "yes" if block_once else "", "TRAINER_EXIT": str(trainer_exit)}
        if tray is not None:
            env["TRAY"] = tray
        return subprocess.run(["bash", SCRIPT, *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                              check=False, timeout=15)

    return run


def write_pair(tmp_path, *, state_dim=6, info=None, seeds=SEEDS, task_seeds=None, indices=None, sentences=None, tasks_sentence=None, change=None):
    export = tmp_path / "explicit export"
    mix = tmp_path / "combined input"
    meta = export / "dataset" / "meta"
    meta.mkdir(parents=True)
    mix.mkdir(parents=True)
    if indices is None:
        indices = range(len(seeds))
    if sentences is None:
        sentences = (RIGHT,) * len(SEEDS)
    tasks = [{"seed": seed, "sentence": sentence, "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
             for i, (seed, sentence) in enumerate(zip(task_seeds or SEEDS, sentences, strict=True))]
    raw_tasks = json.dumps({"episodes": tasks}).encode()
    episodes = [task | {"episode_index": i, "seed": seed}
                for task, i, seed in zip(tasks, indices, seeds, strict=True)]
    sidecar = {"source": {"tasks_json_sha256": hashlib.sha256(raw_tasks).hexdigest()}, "episodes": episodes}
    if tasks_sentence is not None:
        tasks[0]["sentence"] = tasks_sentence
        raw_tasks = json.dumps({"episodes": tasks}).encode()
    if change == "sidecar sentence":
        episodes[0]["sentence"] = LEFT
    elif change == "archive digest":
        episodes[0]["sha256"] = "0" * 64
    elif change == "source digest":
        raw_tasks += b"\n"
    elif change == "null episodes":
        sidecar["episodes"] = None
    raw_sidecar = json.dumps(sidecar)
    if change == "duplicate episodes":
        raw_sidecar = '{"episodes": null, ' + raw_sidecar[1:]
    elif change == "truncated JSON":
        raw_sidecar = "{"
    (meta / "rll_episodes.json").write_text(raw_sidecar, encoding="utf-8")
    if info is None:
        info = json.dumps({"features": {"observation.state": {"dtype": "float32", "shape": [state_dim]}}})
    if info is not False:
        (meta / "info.json").write_text(info, encoding="utf-8")
    (mix / "tasks.json").write_bytes(raw_tasks)
    return export, mix


def console_log(tmp_path):
    log, = (tmp_path / "runs").glob("*-sort-act-right/console.log")
    return log.read_text(encoding="utf-8")


def assert_failure(tmp_path, completed, status, message):
    assert completed.returncode == status, completed.stdout + completed.stderr
    line, = completed.stderr.splitlines()
    assert line.startswith("FAIL: ") and message in line
    assert completed.stdout == ""
    assert not (tmp_path / "trainer-invoked").exists()
    assert not (tmp_path / "runs").exists()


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


def test_refuses_all_tray_export(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, sentences=(LEFT, MIDDLE, RIGHT, RIGHT)))
    assert_failure(tmp_path, completed, 2, RIGHT)


def test_refuses_changed_tasks_sentence(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, tasks_sentence=LEFT))
    assert_failure(tmp_path, completed, 2, RIGHT)


@pytest.mark.parametrize(("change", "message"), [
    ("sidecar sentence", "sentence"), ("archive digest", "archive digest"), ("source digest", "tasks_json_sha256"),
])
def test_refuses_export_provenance_mismatch(tmp_path, launch, change, message):
    completed = launch(*write_pair(tmp_path, change=change))
    assert_failure(tmp_path, completed, 2, message)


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
    completed = launch(*write_pair(tmp_path, sentences=(LEFT, RIGHT, RIGHT, RIGHT)), "9605")
    assert "--dataset.episodes=[1,2,3]\n" in console_log(tmp_path)
    assert "Selected 3 episodes" in completed.stdout


@pytest.mark.parametrize("change", ["truncated JSON", "duplicate episodes", "null episodes"])
def test_reports_malformed_export_in_one_line(tmp_path, launch, change):
    completed = launch(*write_pair(tmp_path, change=change))
    assert_failure(tmp_path, completed, 1, "rll_episodes.json")


def test_requires_export_and_merge_paths(tmp_path, launch):
    write_pair(tmp_path)
    completed = launch()
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "EXP MIX" in completed.stderr
    assert not (tmp_path / "trainer-invoked").exists()


@pytest.mark.parametrize("seed", [-1, 9900, 9999, 10000, 60000, 70000])
def test_refuses_seeds_that_are_not_training_seeds(tmp_path, launch, seed):
    completed = launch(*write_pair(tmp_path, seeds=(*SEEDS[:-1], seed), task_seeds=(*SEEDS[:-1], seed)))
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "training seeds must be from 0 to 9899" in completed.stderr
    assert not (tmp_path / "trainer-invoked").exists()


def test_left_tray_picks_only_left_episodes_and_names_the_folder_after_it(tmp_path, launch):
    sentences = (LEFT, MIDDLE, RIGHT, LEFT)
    completed = launch(*write_pair(tmp_path, sentences=sentences), tray="left")
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert "Selected 2 episodes" in completed.stdout
    log, = (tmp_path / "runs").glob("*-sort-act-left/console.log")
    text = log.read_text(encoding="utf-8")
    assert "--dataset.episodes=[0,3]\n" in text
    assert "/sort-left_act-train" in text


def test_left_tray_does_not_skip_the_right_tray_default_seeds(tmp_path, launch):
    sentences = (LEFT, LEFT, LEFT, RIGHT)
    completed = launch(*write_pair(tmp_path, sentences=sentences), tray="left")
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert "Selected 3 episodes" in completed.stdout
    log, = (tmp_path / "runs").glob("*-sort-act-left/console.log")
    assert "--dataset.episodes=[0,1,2]\n" in log.read_text(encoding="utf-8")


def test_middle_tray_picks_only_middle_episodes(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, sentences=(MIDDLE, LEFT, MIDDLE, RIGHT)), tray="middle")
    assert completed.returncode == 7, completed.stdout + completed.stderr
    log, = (tmp_path / "runs").glob("*-sort-act-middle/console.log")
    text = log.read_text(encoding="utf-8")
    assert "--dataset.episodes=[0,2]\n" in text and "/sort-middle_act-train" in text


def test_left_tray_without_any_left_episode_fails_loudly(tmp_path, launch):
    completed = launch(*write_pair(tmp_path), tray="left")
    assert_failure(tmp_path, completed, 2, "no episodes selected")


def test_unknown_tray_is_refused(tmp_path, launch):
    completed = launch(*write_pair(tmp_path), tray="top")
    assert_failure(tmp_path, completed, 2, "TRAY must be")


def test_all_trays_takes_every_episode_with_a_nine_value_state_and_names_the_folder_after_all(tmp_path, launch):
    sentences = (LEFT, MIDDLE, RIGHT, RIGHT)
    completed = launch(*write_pair(tmp_path, sentences=sentences, state_dim=9), tray="all")
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert "Selected 4 episodes" in completed.stdout
    log, = (tmp_path / "runs").glob("*-sort-act-all/console.log")
    text = log.read_text(encoding="utf-8")
    assert "--dataset.episodes=[0,1,2,3]\n" in text
    assert '"observation.state": {"type": "STATE", "shape": [9]}' in text
    assert "/sort-all_act-train" in text


def test_every_other_tray_keeps_the_six_value_state(tmp_path, launch):
    completed = launch(*write_pair(tmp_path))
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert '"observation.state": {"type": "STATE", "shape": [6]}' in console_log(tmp_path)


def test_all_trays_refuses_an_unknown_sentence(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, state_dim=9, sentences=(LEFT, MIDDLE, "Put the green cube in the top tray.", RIGHT)),
                       tray="all")
    assert_failure(tmp_path, completed, 2, "unknown sentence")


def test_all_trays_still_refuses_a_held_out_seed(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, task_seeds=(9605, 9653, 9668, 70000), seeds=(9605, 9653, 9668, 70000),
                                   sentences=(LEFT, MIDDLE, RIGHT, RIGHT)), tray="all")
    assert_failure(tmp_path, completed, 2, "training seeds must be from 0 to 9899")


def test_all_trays_refuses_an_export_with_a_six_value_state(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, sentences=(LEFT, MIDDLE, RIGHT, RIGHT), state_dim=6), tray="all")
    assert_failure(tmp_path, completed, 2, "state has 6 values but this run needs 9")


def test_one_tray_refuses_an_export_with_a_nine_value_state(tmp_path, launch):
    completed = launch(*write_pair(tmp_path, state_dim=9))
    assert_failure(tmp_path, completed, 2, "state has 9 values but this run needs 6")


@pytest.mark.parametrize("info", [False, "{", "[]", '{"features": {}}',
                                  '{"features": {"observation.state": {"shape": "6"}}}',
                                  '{"features": {"observation.state": {"shape": [6, 1]}}}'])
def test_refuses_a_missing_or_malformed_info_json_in_one_line(tmp_path, launch, info):
    completed = launch(*write_pair(tmp_path, info=info))
    assert_failure(tmp_path, completed, 1, "info.json")


def events(tmp_path):
    return (tmp_path / "events.log").read_text(encoding="utf-8").splitlines()


def start_with(tmp_path, launch, smi, pgrep):
    (tmp_path / "smi.seq").write_text("\n".join(smi) + "\n", encoding="utf-8")
    (tmp_path / "pgrep.seq").write_text("\n".join(pgrep) + "\n", encoding="utf-8")
    completed = launch(*write_pair(tmp_path))
    assert completed.returncode == 7, completed.stdout + completed.stderr
    return events(tmp_path)


def test_waits_while_a_gpu_job_process_exists_even_with_a_quiet_gpu(tmp_path, launch):
    log = start_with(tmp_path, launch, smi=["0"], pgrep=["found", "found", "none"])
    assert log == ["pgrep found", "sleep 60", "pgrep found", "sleep 60",
                   "pgrep none", "smi 0", "sleep 20", "pgrep none", "smi 0", "sleep 20", "pgrep none", "smi 0", "train"]


def test_starts_after_three_quiet_readings_twenty_seconds_apart(tmp_path, launch):
    log = start_with(tmp_path, launch, smi=["1500"], pgrep=["none"])
    assert log == ["pgrep none", "smi 1500", "sleep 20", "pgrep none", "smi 1500", "sleep 20",
                   "pgrep none", "smi 1500", "train"]


def test_a_reading_above_1500_resets_the_count(tmp_path, launch):
    log = start_with(tmp_path, launch, smi=["0", "1501", "0", "0", "0"], pgrep=["none"])
    assert log == ["pgrep none", "smi 0", "sleep 20", "pgrep none", "smi 1501", "sleep 60",
                   "pgrep none", "smi 0", "sleep 20", "pgrep none", "smi 0", "sleep 20",
                   "pgrep none", "smi 0", "train"]


def start_output(tmp_path, launch, smi, pgrep):
    (tmp_path / "smi.seq").write_text("\n".join(smi) + "\n", encoding="utf-8")
    (tmp_path / "pgrep.seq").write_text("\n".join(pgrep) + "\n", encoding="utf-8")
    completed = launch(*write_pair(tmp_path))
    assert completed.returncode == 7, completed.stdout + completed.stderr
    return completed.stdout.splitlines()


def test_prints_one_waiting_line_with_the_pid_for_each_minute_it_waits_on_a_process(tmp_path, launch):
    lines = start_output(tmp_path, launch, smi=["0"], pgrep=["found", "found", "found", "none"])
    assert [line for line in lines if line.startswith("waiting")] == ["waiting for GPU job: pid 4242"] * 3


def test_prints_the_gpu_memory_when_only_the_gpu_is_busy(tmp_path, launch):
    lines = start_output(tmp_path, launch, smi=["1501", "2000", "0"], pgrep=["none"])
    assert [line for line in lines if line.startswith("waiting")] == [
        "waiting for GPU job: GPU memory 1501 MiB in use", "waiting for GPU job: GPU memory 2000 MiB in use"]


def test_prints_no_waiting_line_when_the_gpu_is_quiet_and_the_wait_has_no_time_cap(tmp_path, launch):
    lines = start_output(tmp_path, launch, smi=["0"], pgrep=["none"])
    assert not [line for line in lines if line.startswith("waiting")]
    assert "timeout" not in SCRIPT.read_text()


def test_prints_the_run_folder_it_made_so_a_chain_can_read_it(tmp_path, launch):
    completed = launch(*write_pair(tmp_path))
    (folder,) = (tmp_path / "runs").glob("*-sort-act-right")
    assert f"Run folder: runs/{folder.name}" in completed.stdout.splitlines()
