import os
import shlex
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "r0.sh"
CONTROL = (
    "runs/20261211T190500Z-sort-memorize-train/"
    "sort_memorize_2-train/checkpoints/001000/pretrained_model"
)
OUTPUT = "runs/fp32 trial/sort_memorize_2-train"
BASE_SNAPSHOTS = ".cache/huggingface/hub/models--lerobot--smolvla_base/snapshots"
TRAINER = ["--project", "tools/lerobot_check", "python", "tools/smolvla_fp32_expert.py"]
SCORES = [("left", "9400,9401"), ("middle", "9507,9508"), ("right", "9611,9612")]
INPUT_FEATURES = (
    '{"observation.state":{"type":"STATE","shape":[6]},'
    '"observation.images.camera1":{"type":"VISUAL","shape":[3,256,256]},'
    '"observation.images.camera2":{"type":"VISUAL","shape":[3,256,256]}}'
)
RENAME_MAP = (
    '{"observation.images.front":"observation.images.camera1",'
    '"observation.images.wrist":"observation.images.camera2"}'
)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "memgate": """\
[[ $1 == run && $2 == 6000 && $3 == -- ]] || exit 98
shift 3
exec "$@"
""",
        "uv": """\
[[ $1 == run && ! ${PYTHONPATH+x} ]] || exit 98
shift
case "$*" in
  'python -m rll.sort_harness score '*)
    [[ $MUJOCO_GL == egl && $LEROBOT_FP32_EXPERT == 1 ]] || exit 98
    tray=$8
    printf 'score %s\\n' "$tray" >> events.log
    [[ $tray != "$FAIL_TRAY" ]] || exit 7
    [[ $tray != "$SKIP_RESULT_TRAY" ]] || exit 0
    mkdir -p "runs/$tray-sort-harness"
    printf '%s\\n' "$RESULT_JSON" > "runs/$tray-sort-harness/result.json"
    if [[ $ANNOUNCE_RESULT == yes ]]; then
      mkdir -p "runs/concurrent-$tray-sort-harness"
      printf '{}\\n' > "runs/concurrent-$tray-sort-harness/result.json"
      printf 'PASS: runs/%s-sort-harness\\n' "$tray"
    fi
    [[ -z $EXIT_AFTER ]] || exit "$EXIT_AFTER"
    ;;
  '--project tools/lerobot_check python tools/smolvla_fp32_expert.py '*)
    [[ $HF_HUB_OFFLINE == 1 ]] || exit 98
    printf 'train\\n' >> events.log
    printf '%s\\n' "$@" > argv.log
    ;;
  'python scripts/expert_unchanged_share.py '*)
    printf 'mechanism\\n' >> events.log
    printf '%s\\n' "$@" > argv.log
    exit "$MECHANISM_EXIT"
    ;;
  *) exit 99 ;;
esac
""",
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/bash\nset -euo pipefail\n" + body)
        stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", "/unused")

    def run(*args, result='{"served_env":{"LEROBOT_FP32_EXPERT":"1"},"execution":{}}', **settings):
        env = os.environ | {
            "RESULT_JSON": result,
            "FAIL_TRAY": "",
            "SKIP_RESULT_TRAY": "",
            "ANNOUNCE_RESULT": "",
            "EXIT_AFTER": "",
            "MECHANISM_EXIT": "0",
            "R0_BATCH": "8",
        } | settings
        env = {key: value for key, value in env.items() if value is not None}
        return subprocess.run(
            ["bash", SCRIPT, *args], cwd=tmp_path, env=env, capture_output=True,
            text=True, check=False, timeout=15,
        )

    return run


def assert_failure(completed, message):
    assert completed.returncode == 1, completed.stdout + completed.stderr
    line, = completed.stderr.splitlines()
    assert line.startswith("FAIL: ") and message in line


@pytest.mark.parametrize("checkpoint", [None, "runs/other checkpoint"])
def test_scoring_dry_run(tmp_path, launch, checkpoint):
    completed = launch("--dry-run", "a", *([checkpoint] if checkpoint else []))
    assert completed.returncode == 0, completed.stderr
    assert [shlex.split(line) for line in completed.stdout.splitlines()] == [
        [
            "memgate", "run", "6000", "--", "env", "-u", "PYTHONPATH", "MUJOCO_GL=egl",
            "LEROBOT_FP32_EXPERT=1", "uv", "run", "python", "-m", "rll.sort_harness",
            "score", "--policy", f"lerobot-cuda:{checkpoint or CONTROL}", "--tray", tray,
            "--seeds", f"list:{seeds}",
        ]
        for tray, seeds in SCORES
    ]
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "events.log").exists()


@pytest.mark.parametrize("result", ["{}", "{", '{"served_env":{"LEROBOT_FP32_EXPERT":"0"}}'])
def test_scoring_rejects_void_result(tmp_path, launch, result):
    completed = launch("a", result=result)
    assert_failure(
        completed,
        "result has no LEROBOT_FP32_EXPERT=1 (void): runs/left-sort-harness/result.json",
    )
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left"]


@pytest.mark.parametrize(
    "result",
    ["[]", "null", '{"served_env":null}', '{"served_env":"x"}', '{"served_env":["LEROBOT_FP32_EXPERT"]}',
     '{"served_env":{"LEROBOT_FP32_EXPERT":1}}', '{"served_env":{"LEROBOT_FP32_EXPERT":"1","OTHER":"2"}}'],
)
def test_scoring_rejects_odd_shapes_of_served_env_with_one_fail_line(tmp_path, launch, result):
    # A non-object result, a null or non-object served_env, the number 1 instead of "1", and an extra variable are all void.
    completed = launch("a", result=result)
    assert_failure(completed, "result has no LEROBOT_FP32_EXPERT=1 (void): runs/left-sort-harness/result.json")
    assert "Traceback" not in completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left"]


def test_scoring_accepts_all_three_results(tmp_path, launch):
    completed = launch("a")
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == [
        "score left", "score middle", "score right",
    ]


def test_scoring_does_not_reuse_previous_result(tmp_path, launch):
    completed = launch("a", SKIP_RESULT_TRAY="middle")
    assert_failure(completed, "result")
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left", "score middle"]


def test_scoring_uses_result_announced_by_its_harness(launch):
    completed = launch("a", ANNOUNCE_RESULT="yes")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        f"PASS: runs/{tray}-sort-harness" for tray, _ in SCORES
    ]


def test_scoring_propagates_first_harness_failure(tmp_path, launch):
    completed = launch("a", FAIL_TRAY="middle")
    assert completed.returncode == 7, completed.stdout + completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left", "score middle"]


def test_train_refuses_existing_folder(tmp_path, launch):
    existing = tmp_path / "runs/fp32 trial"
    existing.mkdir(parents=True)
    (existing / "keep").write_text("existing output")
    assert_failure(launch("train", "10", "5", "fp32 trial"), "runs/fp32 trial")
    assert (existing / "keep").read_text() == "existing output"
    assert not (tmp_path / "events.log").exists()


@pytest.mark.parametrize(("steps", "save_freq"), [("1.5", "5"), ("10", "no"), ("0", "5"), ("10", "-1")])
def test_train_requires_positive_integers(tmp_path, launch, steps, save_freq):
    assert_failure(launch("train", steps, save_freq, "fp32 trial"), "positive integer")
    assert not (tmp_path / "events.log").exists()


@pytest.mark.parametrize("dry_run", [True, False])
def test_train_passes_control_arguments_intact(tmp_path, launch, dry_run):
    completed = launch(*(["--dry-run"] if dry_run else []), "train", "10", "5", "fp32 trial")
    assert completed.returncode == 0, completed.stderr
    expected = TRAINER + [
        "--dataset.repo_id=local/s1_sort_images",
        "--dataset.root=runs/20261211T134612Z-lerobot-export/dataset",
        "--dataset.episodes=[0,1,100,101,200,201]",
        "--policy.path=lerobot/smolvla_base",
        f"--policy.input_features={INPUT_FEATURES}",
        "--policy.empty_cameras=0",
        f"--rename_map={RENAME_MAP}",
        "--policy.push_to_hub=false",
        "--steps=10",
        "--batch_size=8",
        "--seed=0",
        "--save_checkpoint=true",
        "--save_freq=5",
        "--num_workers=2",
        "--log_freq=100",
        f"--output_dir={OUTPUT}",
        "--policy.device=cuda",
    ]
    if dry_run:
        line, = completed.stdout.splitlines()
        assert shlex.split(line) == [
            "memgate", "run", "6000", "--", "env", "-u", "PYTHONPATH",
            "HF_HUB_OFFLINE=1", "uv", "run", *expected,
        ]
        assert not (tmp_path / "events.log").exists()
        assert not (tmp_path / "runs").exists()
    else:
        assert (tmp_path / "events.log").read_text().splitlines() == ["train"]
        assert (tmp_path / "argv.log").read_text().splitlines() == expected
        assert (tmp_path / "runs/fp32 trial").is_dir()


def test_train_batch_comes_from_r0_batch_and_is_strict(tmp_path, launch):
    completed = launch("--dry-run", "train", "10", "5", "fp32 trial", R0_BATCH="6")
    assert completed.returncode == 0, completed.stderr
    argv = shlex.split(completed.stdout.splitlines()[0])
    assert "--batch_size=6" in argv and "--batch_size=8" not in argv
    assert not any(a.startswith("--policy.scheduler_warmup_steps") for a in argv)
    for bad in (None, "", "04", "0", "2.5", "four", "1234", " 4", "4;ls"):
        assert_failure(launch("--dry-run", "train", "10", "5", "fp32 trial", R0_BATCH=bad), "R0_BATCH")
    assert not (tmp_path / "events.log").exists()


def test_train_refuses_r0_warmup(launch):
    assert_failure(launch("--dry-run", "train", "10", "5", "fp32 trial", R0_BATCH="6", R0_WARMUP="2000"), "R0_WARMUP")


def test_scoring_seeds_come_from_r0_seeds_and_are_strict(launch):
    completed = launch("--dry-run", "a", R0_SEEDS="5600,5601 5706,5707 5816,5817")
    assert completed.returncode == 0, completed.stderr
    words = [word for line in completed.stdout.splitlines() for word in shlex.split(line)]
    for expected in ("list:5600,5601", "list:5706,5707", "list:5816,5817"):
        assert expected in words
    assert not any("9400" in word for word in words)
    for bad in ("", "5600,5601", "5600,5601 5706,5707", "a,b c,d e,f", "5600,5601 5706,5707 5816,5817 1,2", "5600,5601;ls 1,2 3,4"):
        assert_failure(launch("--dry-run", "a", R0_SEEDS=bad), "R0_SEEDS")


def test_train_seed_and_trainer_variants_in_the_dry_run(launch):
    default = shlex.split(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6").stdout.splitlines()[0])
    assert "--seed=0" in default and "tools/smolvla_fp32_expert.py" in default
    seeded = shlex.split(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6", R0_SEED="1").stdout.splitlines()[0])
    assert "--seed=1" in seeded and "--seed=0" not in seeded
    bf16 = shlex.split(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6", R0_BF16="1").stdout.splitlines()[0])
    assert "lerobot.scripts.lerobot_train" in bf16 and "tools/smolvla_fp32_expert.py" not in bf16
    assert bf16[bf16.index("lerobot.scripts.lerobot_train") - 1] == "-m"
    off = shlex.split(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6", R0_BF16="0").stdout.splitlines()[0])
    assert "tools/smolvla_fp32_expert.py" in off


def test_train_rejects_odd_seed_and_bf16_values(launch):
    for bad in ("", "01", "1234", "x", "-1", "1;ls"):
        assert_failure(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6", R0_SEED=bad), "R0_SEED")
    for bad in ("", "2", "yes"):
        assert_failure(launch("--dry-run", "train", "10", "5", "t", R0_BATCH="6", R0_BF16=bad), "R0_BF16")


def test_scoring_k_comes_from_r0_k_and_is_strict(launch):
    plain = " ".join(launch("--dry-run", "a", "ckpt").stdout.splitlines())
    assert "n-action-steps" not in plain
    words = [w for line in launch("--dry-run", "a", "ckpt", R0_K="10").stdout.splitlines() for w in shlex.split(line)]
    assert words.count("--n-action-steps") == 3 and words.count("10") == 3
    for bad in ("", "0", "05", "100", "x", "5;ls"):
        assert_failure(launch("--dry-run", "a", "ckpt", R0_K=bad), "R0_K")


def make_config(tmp_path, name, content, checkpoint="000010"):
    folder = tmp_path / f"runs/{name}/sort_memorize_2-train/checkpoints/{checkpoint}/pretrained_model"
    folder.mkdir(parents=True)
    (folder / "train_config.json").write_text(content)


GOOD_CONFIG = '{"batch_size": 6, "steps": 1334, "seed": 0, "dataset": {"root": "runs/x/dataset", "episodes": [0, 1]}}'


def test_config_prints_the_trained_batch(tmp_path, launch):
    make_config(tmp_path, "r0", GOOD_CONFIG)
    completed = launch("config", "r0", "6", "1334")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "batch_size=6 steps=1334 seed=0 dataset=runs/x/dataset episodes=[0, 1]"


@pytest.mark.parametrize("config", [GOOD_CONFIG.replace("6,", "8,"), GOOD_CONFIG.replace("1334", "1000"), "not json", "[]",
                                    '{"batch_size": 6}', '{"batch_size": 6, "steps": 1334, "dataset": null}'])
def test_config_fails_with_one_line_on_a_wrong_or_malformed_file(tmp_path, launch, config):
    make_config(tmp_path, "r0", config)
    assert_failure(launch("config", "r0", "6", "1334"), "train_config.json")


def test_config_fails_without_a_run(launch):
    assert_failure(launch("config", "missing", "6", "1334"), "no checkpoint")


def write_logs(tmp_path, smi, tqdm):
    (tmp_path / "smi.log").write_text(smi)
    (tmp_path / "train.log").write_text(tqdm)


TQDM = "Training:  95%|#| 19/20 [01:07<00:03,  3.01s/step]\rTraining: 100%|#| 20/20 [01:26<00:00,  4.30s/step]\n"


def test_limits_pass_and_print_the_numbers(tmp_path, launch):
    write_logs(tmp_path, "63\n3620\n3100\n", TQDM)
    completed = launch("limits", "smi.log", "train.log")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "limits ok: peak VRAM 3620 MiB, step 3.01 s"


@pytest.mark.parametrize(("smi", "tqdm"), [("3892\n", TQDM), ("3620\n", TQDM.replace("3.01s", "8.5s")), ("", TQDM),
                                           ("3620\n", "no tqdm here"), ("x\n", TQDM)])
def test_limits_fail_with_one_line(tmp_path, launch, smi, tqdm):
    write_logs(tmp_path, smi, tqdm)
    assert_failure(launch("limits", "smi.log", "train.log"), "FAIL")


def test_limits_fail_when_a_log_is_missing(launch):
    assert_failure(launch("limits", "nope.log", "nope2.log"), "cannot read")


def checkpoint(tmp_path, name, *, state=False):
    folder = tmp_path / OUTPUT / "checkpoints" / name
    model = folder / "pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text("{}")
    if state:
        (folder / "training_state").mkdir()
    return folder


def test_resume_requires_training_state(tmp_path, launch):
    checkpoint(tmp_path, "000010")
    assert_failure(launch("resume", "fp32 trial", "20"), "training_state")
    assert not (tmp_path / "events.log").exists()


@pytest.mark.parametrize("dry_run", [True, False])
def test_resume_uses_latest_complete_numbered_checkpoint(tmp_path, launch, dry_run):
    checkpoint(tmp_path, "9", state=True)
    checkpoint(tmp_path, "10", state=True)
    checkpoint(tmp_path, "20")
    completed = launch(*(["--dry-run"] if dry_run else []), "resume", "fp32 trial", "30")
    assert completed.returncode == 0, completed.stderr
    expected = TRAINER + [
        "--resume=true",
        f"--config_path={OUTPUT}/checkpoints/10/pretrained_model",
        "--steps=30",
        f"--output_dir={OUTPUT}",
    ]
    if dry_run:
        line, = completed.stdout.splitlines()
        assert shlex.split(line) == [
            "memgate", "run", "6000", "--", "env", "-u", "PYTHONPATH",
            "HF_HUB_OFFLINE=1", "uv", "run", *expected,
        ]
        assert not (tmp_path / "events.log").exists()
    else:
        assert (tmp_path / "events.log").read_text().splitlines() == ["train"]
        assert (tmp_path / "argv.log").read_text().splitlines() == expected


def test_resume_accepts_last_without_numbered_checkpoint(tmp_path, launch):
    checkpoint(tmp_path, "last", state=True)
    completed = launch("resume", "fp32 trial", "30")
    assert completed.returncode == 0, completed.stderr
    assert f"--config_path={OUTPUT}/checkpoints/last/pretrained_model" in (
        tmp_path / "argv.log"
    ).read_text().splitlines()


@pytest.mark.parametrize("dry_run", [True, False])
def test_mechanism_selects_newest_model_and_passes_through_exit(tmp_path, launch, dry_run):
    checkpoint(tmp_path, "000009")
    checkpoint(tmp_path, "000010")
    base_old = tmp_path / BASE_SNAPSHOTS / "z-old"
    base_new = tmp_path / BASE_SNAPSHOTS / "a-new"
    base_old.mkdir(parents=True)
    base_new.mkdir()
    os.utime(base_old, (100, 100))
    os.utime(base_new, (200, 200))
    completed = launch(*(["--dry-run"] if dry_run else []), "mechanism", "fp32 trial", MECHANISM_EXIT="1")
    expected = [
        "python", "scripts/expert_unchanged_share.py", str(base_new),
        f"{OUTPUT}/checkpoints/000010/pretrained_model", "--max-percent", "5",
    ]
    if dry_run:
        assert completed.returncode == 0, completed.stderr
        line, = completed.stdout.splitlines()
        assert shlex.split(line) == ["env", "-u", "PYTHONPATH", "uv", "run", *expected]
        assert not (tmp_path / "events.log").exists()
    else:
        assert completed.returncode == 1, completed.stdout + completed.stderr
        assert (tmp_path / "events.log").read_text().splitlines() == ["mechanism"]
        assert (tmp_path / "argv.log").read_text().splitlines() == expected


def test_mechanism_requires_cached_base(tmp_path, launch):
    checkpoint(tmp_path, "000010")
    assert_failure(launch("mechanism", "fp32 trial"), "snapshots")
    assert not (tmp_path / "events.log").exists()


@pytest.mark.parametrize("args", [(), ("other",), ("train", "10", "5"), ("resume", "trial"), ("mechanism",)])
def test_bad_invocation_prints_usage(tmp_path, launch, args):
    completed = launch(*args)
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "usage:" in completed.stderr.lower()
    assert not (tmp_path / "events.log").exists()


CLEAN = '{"served_env":{"LEROBOT_FP32_EXPERT":"1"},"null_problems":[],"execution":{}}'
NULL_FAIL = '{"served_env":{"LEROBOT_FP32_EXPERT":"1"},"null_problems":["do-nothing scored 1"],"execution":{}}'


def test_a_list_seeds_diagnosis_exit_1_with_clean_nulls_does_not_stop_the_three_trays(tmp_path, launch):
    # The harness exits 1 for every `--seeds list:` call because it is a diagnosis that cannot pass.
    completed = launch("a", result=CLEAN, EXIT_AFTER="1")
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left", "score middle", "score right"]


def test_exit_1_with_a_failed_null_check_stops_and_says_so(tmp_path, launch):
    completed = launch("a", result=NULL_FAIL, EXIT_AFTER="1")
    assert completed.returncode == 1 and "FAIL" in completed.stderr and "null" in completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left"]


def test_exit_1_without_the_null_field_is_not_trusted(tmp_path, launch):
    completed = launch("a", EXIT_AFTER="1")
    assert completed.returncode == 1 and "FAIL" in completed.stderr
    assert (tmp_path / "events.log").read_text().splitlines() == ["score left"]


def test_any_other_exit_with_a_result_is_passed_on(tmp_path, launch):
    completed = launch("a", result=CLEAN, EXIT_AFTER="7")
    assert completed.returncode == 7


def test_scoring_void_when_execution_does_not_match_r0_k(tmp_path, launch):
    import shutil

    def fresh():
        shutil.rmtree(tmp_path / "runs", ignore_errors=True)   # the script only reads results that are new

    good = '{"served_env":{"LEROBOT_FP32_EXPERT":"1"},"execution":{"n_action_steps":10}}'
    fresh()
    assert_failure(launch("a", "ckpt", R0_K="10"), "execution")
    fresh()
    assert launch("a", "ckpt", result=good, R0_K="10").returncode == 0
    fresh()
    assert_failure(launch("a", "ckpt", result=good), "execution")
    fresh()
    assert_failure(launch("a", "ckpt", result='{"served_env":{"LEROBOT_FP32_EXPERT":"1"}}'), "execution")


def test_config_checks_the_seed(tmp_path, launch):
    make_config(tmp_path, "r0", GOOD_CONFIG)
    assert_failure(launch("config", "r0", "6", "1334", R0_SEED="1"), "seed")
