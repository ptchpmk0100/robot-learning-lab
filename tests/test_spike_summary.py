"""S1/A1: the checks around the Colab spike. `tools/spike_summary.py` reads a spike run folder and exits 1 on anything
missing or malformed; `tools/colab_spike.py` builds the trainer commands and turns a trainer log into one result file.
Nothing here needs a GPU or LeRobot: the trainer is replaced by a small fake script."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "tools" / "spike_summary.py"
SPIKE = ROOT / "tools" / "colab_spike.py"

POLICIES = ("act", "smolvla_full", "smolvla_lora", "diffusion_smoke")
ENV_FIELDS = ("python", "torch", "lerobot", "gpu_name", "gpu_total_gb")


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def good_row(policy: str) -> dict:
    return {"policy": policy, "peak_vram_gb": 3.21, "step_s": 0.42, "exit": 0, "steps": 200, "batch_size": 8}


def make_run(tmp_path: Path) -> Path:
    run = tmp_path / "20261209T100000Z-colab-spike"
    run.mkdir(parents=True)
    (run / "env.json").write_text(json.dumps({
        "python": "3.12.1", "torch": "2.9.0+cu126", "lerobot": "0.7.0",
        "gpu_name": "Tesla T4", "gpu_total_gb": 14.56}))
    (run / "dataset_load.json").write_text(json.dumps({"n_episodes": 100, "n_frames": 16075, "image_shape": [3, 96, 128]}))
    for policy in POLICIES:
        (run / f"{policy}.json").write_text(json.dumps(good_row(policy)))
    return run


def summary(run) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SUMMARY), str(run)], check=False, capture_output=True, text=True)


def rewrite(run: Path, name: str, **changes) -> None:
    path = run / name
    data = json.loads(path.read_text())
    for key, value in changes.items():
        if value is KeyError:
            data.pop(key)
        else:
            data[key] = value
    path.write_text(json.dumps(data))


def assert_fails(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


# ---- spike_summary: a good folder, then every way a field can be wrong ----

def test_good_folder_passes_and_prints_the_four_columns(tmp_path):
    result = summary(make_run(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    for column in ("policy", "peak_vram_gb", "step_s", "exit"):
        assert column in result.stdout
    for policy in POLICIES:
        assert policy in result.stdout


@pytest.mark.parametrize("field", ("policy", "peak_vram_gb", "step_s", "exit"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_missing_result_field_fails(tmp_path, policy, field):
    run = make_run(tmp_path)
    rewrite(run, f"{policy}.json", **{field: KeyError})
    assert_fails(summary(run))


@pytest.mark.parametrize("field", ENV_FIELDS)
def test_a_missing_environment_field_fails(tmp_path, field):
    run = make_run(tmp_path)
    rewrite(run, "env.json", **{field: KeyError})
    assert_fails(summary(run))


def test_a_missing_policy_file_fails(tmp_path):
    run = make_run(tmp_path)
    (run / "smolvla_lora.json").unlink()
    assert_fails(summary(run))


@pytest.mark.parametrize("name", ("env.json", "dataset_load.json", "act.json", "smolvla_full.json"))
def test_a_malformed_file_prints_fail_not_a_traceback(tmp_path, name):
    run = make_run(tmp_path)
    (run / name).write_text("{not json")
    assert_fails(summary(run))


@pytest.mark.parametrize("name", ("env.json", "dataset_load.json", "act.json"))
def test_a_list_or_null_instead_of_an_object_fails(tmp_path, name):
    for i, text in enumerate(("[1, 2]", "null", '"act"')):
        run = make_run(tmp_path / f"case{i}")
        (run / name).write_text(text)
        assert_fails(summary(run))


@pytest.mark.parametrize("value", (True, "0.4", None, -1.0, 0, float("nan"), float("inf"), [0.4]))
@pytest.mark.parametrize("field", ("peak_vram_gb", "step_s"))
def test_a_bad_number_in_a_passing_row_fails(tmp_path, field, value):
    run = make_run(tmp_path)
    rewrite(run, "act.json", **{field: value})
    assert_fails(summary(run))


@pytest.mark.parametrize("value", (True, 0.0, "0", None, [0]))
def test_exit_must_be_an_integer(tmp_path, value):
    run = make_run(tmp_path)
    rewrite(run, "act.json", exit=value)
    assert_fails(summary(run))


def test_a_row_must_name_its_own_file(tmp_path):
    """The file name is the independent source for `policy`: a result copied under another name is caught."""
    run = make_run(tmp_path)
    rewrite(run, "smolvla_lora.json", policy="smolvla_full")
    assert_fails(summary(run))


@pytest.mark.parametrize("field,value", (("n_frames", 16074), ("n_episodes", 99), ("n_frames", "16075"), ("n_episodes", True)))
def test_the_dataset_numbers_are_compared_with_the_known_export(tmp_path, field, value):
    """100 episodes and 16075 frames come from the README N1 row, not from the file being checked."""
    run = make_run(tmp_path)
    rewrite(run, "dataset_load.json", **{field: value})
    assert_fails(summary(run))


def test_image_shape_is_compared_with_the_export_shape(tmp_path):
    run = make_run(tmp_path)
    rewrite(run, "dataset_load.json", image_shape=[1, 2, 3])
    assert_fails(summary(run))


def test_usage_error_starts_with_fail():
    result = subprocess.run([sys.executable, str(SUMMARY)], check=False, capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout.startswith("FAIL:")


def test_a_failed_training_row_with_its_reason_is_a_finding_not_a_failure(tmp_path):
    run = make_run(tmp_path)
    failed = {"policy": "smolvla_full", "peak_vram_gb": None, "step_s": None, "exit": 1,
              "failure": "torch.OutOfMemoryError: CUDA out of memory"}
    (run / "smolvla_full.json").write_text(json.dumps(failed))
    result = summary(run)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAILED" in result.stdout and "out of memory" in result.stdout


@pytest.mark.parametrize("failure", (KeyError, "", None, 7))
def test_a_failed_row_without_a_reason_fails(tmp_path, failure):
    run = make_run(tmp_path)
    row = {"policy": "smolvla_full", "peak_vram_gb": None, "step_s": None, "exit": 1}
    if failure is not KeyError:
        row["failure"] = failure
    (run / "smolvla_full.json").write_text(json.dumps(row))
    assert_fails(summary(run))


def test_a_missing_or_wrong_folder_fails(tmp_path):
    assert_fails(summary(tmp_path / "nope"))
    a_file = tmp_path / "file.txt"
    a_file.write_text("x")
    assert_fails(summary(a_file))


# ---- colab_spike: the log parser ----

LOG = """\
INFO step:20 smpl:160 ep:1 epch:0.01 loss:5.1 grdn:80.0 lr:1.0e-05 data_s:0.010 prep_s:0.001 updt_s:0.900 step_s:2.000 smp/s:4 mem_gb:2.10
INFO step:40 smpl:320 ep:2 epch:0.02 loss:4.1 grdn:70.0 lr:1.0e-05 data_s:0.010 prep_s:0.001 updt_s:0.300 step_s:0.400 smp/s:20 mem_gb:2.50
INFO step:60 smpl:480 ep:3 epch:0.03 loss:3.1 grdn:60.0 lr:1.0e-05 data_s:0.010 prep_s:0.001 updt_s:0.310 step_s:0.440 smp/s:18 mem_gb:2.55
INFO step:80 smpl:640 ep:4 epch:0.04 loss:2.1 grdn:50.0 lr:1.0e-05 data_s:0.010 prep_s:0.001 updt_s:0.290 step_s:0.420 smp/s:19 mem_gb:2.55
INFO num_learnable_params=51597190 (52M)
"""


def test_the_parser_takes_the_peak_and_the_median_without_the_warm_up_window():
    parsed = load(SPIKE).parse_train_log(LOG)
    assert parsed["windows"] == 4
    assert parsed["peak_vram_gb"] == 2.55
    assert parsed["step_s"] == 0.42          # median of 0.400, 0.440, 0.420; the 2.000 warm-up window is dropped
    assert parsed["last_step"] == 80
    assert parsed["learnable_params"] == 51597190


def test_the_parser_keeps_every_window_when_there_are_fewer_than_three():
    two = "\n".join(LOG.splitlines()[:2])
    parsed = load(SPIKE).parse_train_log(two)
    assert parsed["windows"] == 2
    assert parsed["step_s"] == 1.2           # median of 2.000 and 0.400


def test_the_parser_reports_nothing_for_a_log_without_metric_lines():
    parsed = load(SPIKE).parse_train_log("Traceback (most recent call last):\nValueError: bad\n")
    assert parsed["windows"] == 0
    assert parsed["peak_vram_gb"] is None and parsed["step_s"] is None and parsed["last_step"] is None


def test_a_cpu_log_without_a_memory_field_gives_no_vram_number():
    cpu = LOG.replace(" mem_gb:2.10", "").replace(" mem_gb:2.50", "").replace(" mem_gb:2.55", "")
    parsed = load(SPIKE).parse_train_log(cpu)
    assert parsed["peak_vram_gb"] is None and parsed["step_s"] is not None


# ---- colab_spike: the trainer commands ----

def command(policy: str, tmp_path: Path, **kwargs) -> list[str]:
    return load(SPIKE).build_command(policy, data_root=tmp_path / "data", out_dir=tmp_path / "out", **kwargs)


def test_every_command_is_local_and_never_pushes(tmp_path):
    for policy in POLICIES:
        cmd = command(policy, tmp_path)
        assert f"--dataset.root={tmp_path / 'data'}" in cmd
        assert "--policy.push_to_hub=false" in cmd
        assert "--save_checkpoint=false" in cmd
        assert any(arg.startswith("--output_dir=") and str(tmp_path / "out") in arg for arg in cmd)


def test_the_default_step_counts_are_200_and_the_diffusion_smoke_is_50(tmp_path):
    assert "--steps=200" in command("act", tmp_path)
    assert "--steps=200" in command("smolvla_full", tmp_path)
    assert "--steps=200" in command("smolvla_lora", tmp_path)
    assert "--steps=50" in command("diffusion_smoke", tmp_path)


def test_smolvla_commands_map_the_one_camera_and_pad_the_other_two(tmp_path):
    for policy in ("smolvla_full", "smolvla_lora"):
        cmd = command(policy, tmp_path)
        assert "--policy.path=lerobot/smolvla_base" in cmd
        assert "--policy.empty_cameras=2" in cmd
        rename = next(arg for arg in cmd if arg.startswith("--rename_map="))
        assert json.loads(rename.split("=", 1)[1]) == {"observation.images.policy": "observation.images.camera1"}


def test_lora_differs_from_full_only_by_the_adapter_flags(tmp_path):
    full = {a for a in command("smolvla_full", tmp_path) if not a.startswith("--output_dir=")}
    lora = {a for a in command("smolvla_lora", tmp_path) if not a.startswith("--output_dir=")}
    assert lora - full == {"--policy.use_peft=true", "--peft.method_type=LORA", "--peft.r=16"}
    assert full - lora == set()


def test_act_and_diffusion_train_from_scratch_on_the_policy_type(tmp_path):
    assert "--policy.type=act" in command("act", tmp_path)
    assert "--policy.type=diffusion" in command("diffusion_smoke", tmp_path)
    assert not any(arg.startswith("--policy.path") for arg in command("act", tmp_path))


def test_an_unknown_policy_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        command("pi0", tmp_path)


# ---- colab_spike: a whole run with a fake trainer ----

FAKE_OK = "import sys\nprint('INFO step:20 smpl:1 ep:1 epch:0.0 loss:1 grdn:1 lr:1e-4 data_s:0.01 prep_s:0.0 updt_s:0.2 step_s:0.9 smp/s:1 mem_gb:1.50')\n" \
          "print('INFO step:40 smpl:1 ep:1 epch:0.0 loss:1 grdn:1 lr:1e-4 data_s:0.01 prep_s:0.0 updt_s:0.2 step_s:0.3 smp/s:1 mem_gb:1.75')\n" \
          "print('INFO step:60 smpl:1 ep:1 epch:0.0 loss:1 grdn:1 lr:1e-4 data_s:0.01 prep_s:0.0 updt_s:0.2 step_s:0.5 smp/s:1 mem_gb:1.75')\n"
FAKE_OOM = "import sys\nprint('starting')\nprint('torch.OutOfMemoryError: CUDA out of memory', file=sys.stderr)\nsys.exit(3)\n"


def run_fake(tmp_path: Path, script: str, policy: str = "act"):
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    module = load(SPIKE)
    code = module.run_policy(policy, data_root=tmp_path / "data", out_dir=out, device="cuda",
                             trainer=[sys.executable, "-c", script, "--"])
    return code, out


def test_a_good_run_writes_the_four_fields_and_a_log(tmp_path):
    code, out = run_fake(tmp_path, FAKE_OK)
    row = json.loads((out / "act.json").read_text())
    assert code == 0
    assert row["policy"] == "act" and row["exit"] == 0
    assert row["peak_vram_gb"] == 1.75 and row["step_s"] == 0.4
    assert (out / "act.log").read_text().count("mem_gb") == 3


def test_a_crashing_trainer_is_recorded_with_its_reason_and_the_cell_does_not_stop(tmp_path):
    code, out = run_fake(tmp_path, FAKE_OOM, policy="smolvla_full")
    row = json.loads((out / "smolvla_full.json").read_text())
    assert code == 0                                      # the finding is in the file; the notebook goes on to the next cell
    assert row["exit"] == 3 and row["peak_vram_gb"] is None and row["step_s"] is None
    assert "out of memory" in row["failure"]


def test_a_trainer_that_exits_0_without_any_metric_line_is_a_failure(tmp_path):
    """Success is read from what the trainer logged, not from its status: exit 0 with no step lines is recorded as failed."""
    _code, out = run_fake(tmp_path, "print('all done')\n")
    row = json.loads((out / "act.json").read_text())
    assert row["exit"] != 0
    assert "no metric" in row["failure"]


def test_a_result_is_never_overwritten(tmp_path):
    _code, out = run_fake(tmp_path, FAKE_OK)
    before = (out / "act.json").read_text()
    with pytest.raises(SystemExit):
        run_fake(tmp_path, FAKE_OOM)
    assert (out / "act.json").read_text() == before


def test_a_run_folder_the_summary_accepts_comes_out_of_the_fake_runs(tmp_path):
    run = make_run(tmp_path)
    for policy in POLICIES:
        (run / f"{policy}.json").unlink()
    module = load(SPIKE)
    for policy in POLICIES:
        module.run_policy(policy, data_root=tmp_path / "data", out_dir=run, device="cuda",
                          trainer=[sys.executable, "-c", FAKE_OK, "--"])
    result = summary(run)
    assert result.returncode == 0, result.stdout + result.stderr
