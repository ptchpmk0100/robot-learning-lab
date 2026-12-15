"""scripts/expert_unchanged_share.py: share of the bf16 expert weights a training run left bit-identical to the base model."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "expert_unchanged_share.py"


def _bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def _write(folder, tensors, header_override=None, cut=0):
    folder.mkdir(parents=True, exist_ok=True)
    header, blob = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    if header_override is not None:
        header = header_override(header)
    text = json.dumps(header).encode()
    data = struct.pack("<Q", len(text)) + text + blob
    (folder / "model.safetensors").write_bytes(data[: len(data) - cut] if cut else data)


def _run(base, checkpoint, *args):
    return subprocess.run([sys.executable, SCRIPT, str(base), str(checkpoint), *args], capture_output=True, text=True, check=False)


def _pair(tmp_path, before, after, extra=None):
    extra = extra or {}
    _write(tmp_path / "base", {"model.lm_expert.w": ("BF16", [len(before)], _bf16(before)), **extra})
    _write(tmp_path / "ckpt", {"model.lm_expert.w": ("BF16", [len(after)], _bf16(after)), **extra})
    return tmp_path / "base", tmp_path / "ckpt"


def _one_fail_line(done):
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith("FAIL: ") and done.stderr.count("\n") == 1 and "Traceback" not in done.stderr


def test_identical_weights_are_all_unchanged(tmp_path):
    done = _run(*_pair(tmp_path, [0.5, -1.0, 2.0, 0.25], [0.5, -1.0, 2.0, 0.25]))
    assert done.returncode == 0, done.stderr
    assert "4 bf16 weights" in done.stdout and "4 bit-identical = 100.00%" in done.stdout


def test_a_changed_weight_is_not_counted_even_by_one_bit(tmp_path):
    base = [1.0, 1.0, 1.0, 1.0]
    after = [1.0, 1.0, 1.0078125, 1.0]                                          # one bf16 step above 1.0 in one place
    done = _run(*_pair(tmp_path, base, after))
    assert "3 bit-identical = 75.00%" in done.stdout


def test_a_negative_zero_is_a_change_and_a_nan_pattern_equal_to_itself_is_not(tmp_path):
    done = _run(*_pair(tmp_path, [0.0, float("nan")], [-0.0, float("nan")]))
    assert "1 bit-identical = 50.00%" in done.stdout


def test_only_the_named_prefix_is_compared_and_other_dtypes_are_reported_not_counted(tmp_path):
    extra = {"model.vlm.w": ("BF16", [1], _bf16([9.0])),
             "model.lm_expert.f": ("F32", [3], np.zeros(3, np.float32).tobytes())}
    done = _run(*_pair(tmp_path, [1.0, 2.0], [1.0, 3.0], extra))
    assert done.returncode == 0, done.stderr
    assert "2 bf16 weights" in done.stdout and "3 in other dtypes" in done.stdout and "1 bit-identical = 50.00%" in done.stdout


def test_max_percent_passes_below_the_limit_and_fails_loudly_above_it(tmp_path):
    base, ckpt = _pair(tmp_path, [1.0] * 20, [1.0] + [2.0] * 19)      # 5% unchanged
    ok = _run(base, ckpt, "--max-percent", "5")
    assert ok.returncode == 0 and "mechanism check: unchanged share 5.00% is within 5" in ok.stdout
    bad = _run(base, ckpt, "--max-percent", "4.9")
    assert bad.returncode == 1 and "1 bit-identical = 5.00%" in bad.stdout
    assert bad.stderr.startswith("FAIL: ") and bad.stderr.count("\n") == 1 and "4.9" in bad.stderr


@pytest.mark.parametrize("limit", ["-1", "100.5", "nan", "inf", "x"])
def test_a_bad_limit_is_one_fail_line(tmp_path, limit):
    _one_fail_line(_run(*_pair(tmp_path, [1.0], [1.0]), "--max-percent", limit))


def test_a_missing_file_is_one_fail_line(tmp_path):
    _one_fail_line(_run(tmp_path / "nowhere", tmp_path / "nowhere2"))


def test_a_file_that_is_not_safetensors_is_one_fail_line(tmp_path):
    base, ckpt = _pair(tmp_path, [1.0], [1.0])
    (ckpt / "model.safetensors").write_bytes(b"not a model")
    _one_fail_line(_run(base, ckpt))


def test_a_truncated_file_is_one_fail_line(tmp_path):
    base, _ = _pair(tmp_path, [1.0, 2.0], [1.0, 2.0])
    _write(tmp_path / "cut", {"model.lm_expert.w": ("BF16", [2], _bf16([1.0, 2.0]))}, cut=2)
    _one_fail_line(_run(base, tmp_path / "cut"))


def test_a_header_that_claims_a_huge_size_is_one_fail_line(tmp_path):
    base, ckpt = _pair(tmp_path, [1.0], [1.0])
    (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", 2**62) + b"{}")
    _one_fail_line(_run(base, ckpt))


@pytest.mark.parametrize("damage", [
    lambda h: {**h, "model.lm_expert.w": None},
    lambda h: {**h, "model.lm_expert.w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 99]}},
    lambda h: {**h, "model.lm_expert.w": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 2]}},
    lambda h: {**h, "model.lm_expert.w": {"dtype": "BF16", "shape": ["a"], "data_offsets": [0, 2]}},
    lambda h: {**h, "model.lm_expert.w": {"dtype": "BF16", "shape": [1]}},
    lambda h: {**h, "model.lm_expert.w": {"dtype": 5, "shape": [1], "data_offsets": [0, 2]}},
])
def test_a_malformed_tensor_entry_is_one_fail_line(tmp_path, damage):
    base, _ = _pair(tmp_path, [1.0], [1.0])
    _write(tmp_path / "bad", {"model.lm_expert.w": ("BF16", [1], _bf16([1.0]))}, header_override=damage)
    _one_fail_line(_run(base, tmp_path / "bad"))


def test_a_tensor_missing_from_the_checkpoint_or_with_another_shape_or_dtype_is_refused(tmp_path):
    base, _ = _pair(tmp_path, [1.0, 2.0], [1.0, 2.0])
    _write(tmp_path / "other-name", {"model.lm_expert.v": ("BF16", [2], _bf16([1.0, 2.0]))})
    _one_fail_line(_run(base, tmp_path / "other-name"))
    _write(tmp_path / "other-shape", {"model.lm_expert.w": ("BF16", [1, 2], _bf16([1.0, 2.0]))})
    _one_fail_line(_run(base, tmp_path / "other-shape"))
    _write(tmp_path / "other-dtype", {"model.lm_expert.w": ("F16", [2], np.array([1.0, 2.0], np.float16).tobytes())})
    _one_fail_line(_run(base, tmp_path / "other-dtype"))
    _write(tmp_path / "f32-base", {"model.lm_expert.w": ("F32", [2], np.array([1.0, 2.0], np.float32).tobytes())})
    _one_fail_line(_run(tmp_path / "f32-base", base))          # an fp32 base against a bf16 checkpoint is not a comparison we make


def test_a_checkpoint_with_extra_expert_tensors_is_refused(tmp_path):
    base, _ = _pair(tmp_path, [1.0], [1.0])
    _write(tmp_path / "more", {"model.lm_expert.w": ("BF16", [1], _bf16([1.0])), "model.lm_expert.extra": ("BF16", [1], _bf16([1.0]))})
    _one_fail_line(_run(base, tmp_path / "more"))


def test_no_bf16_tensor_with_the_prefix_is_one_fail_line(tmp_path):
    base, ckpt = _pair(tmp_path, [1.0], [1.0])
    _one_fail_line(_run(base, ckpt, "--prefix", "nothing_like_this"))


def test_an_fp32_checkpoint_is_compared_with_the_bf16_base_by_exact_value(tmp_path):
    """The fp32-expert run saves its expert as F32; a weight is unchanged only if it equals the base's bf16 value exactly."""
    _write(tmp_path / "base", {"model.lm_expert.w": ("BF16", [4], _bf16([1.0, 2.0, -0.5, 0.25]))})
    after = np.array([1.0, 2.0 + 1e-6, -0.5, 0.25 - 1e-7], np.float32)      # two weights moved by less than a bf16 step
    _write(tmp_path / "ckpt", {"model.lm_expert.w": ("F32", [4], after.tobytes())})
    done = _run(tmp_path / "base", tmp_path / "ckpt")
    assert done.returncode == 0, done.stderr
    assert "4 weights" in done.stdout and "2 bit-identical = 50.00%" in done.stdout and "fp32 checkpoint" in done.stdout


def test_an_fp32_checkpoint_that_moved_every_weight_passes_the_mechanism_check(tmp_path):
    _write(tmp_path / "base", {"model.lm_expert.w": ("BF16", [3], _bf16([1.0, 2.0, 3.0]))})
    _write(tmp_path / "ckpt", {"model.lm_expert.w": ("F32", [3], np.array([1.001, 2.001, 3.001], np.float32).tobytes())})
    done = _run(tmp_path / "base", tmp_path / "ckpt", "--max-percent", "5")
    assert done.returncode == 0 and "mechanism check: unchanged share 0.00% is within 5" in done.stdout


def test_rounding_the_fp32_checkpoint_to_bf16_first_shows_what_a_bf16_deployment_would_lose(tmp_path):
    """Two weights moved by less than half a bf16 step: unchanged once the fp32 file is rounded; two moved by a full step are not."""
    _write(tmp_path / "base", {"model.lm_expert.w": ("BF16", [4], _bf16([1.0, 2.0, 1.0, 2.0]))})
    after = np.array([1.0 + 1e-3, 2.0 + 1e-3, 1.0078125, 2.015625], np.float32)   # bf16 steps: 2^-7 at 1.0, 2^-6 at 2.0
    _write(tmp_path / "ckpt", {"model.lm_expert.w": ("F32", [4], after.tobytes())})
    plain = _run(tmp_path / "base", tmp_path / "ckpt")
    assert "0 bit-identical = 0.00%" in plain.stdout
    rounded = _run(tmp_path / "base", tmp_path / "ckpt", "--round-checkpoint-to-bf16")
    assert rounded.returncode == 0, rounded.stderr
    assert "2 bit-identical = 50.00%" in rounded.stdout and "rounded to bf16 first" in rounded.stdout


def test_rounding_goes_to_the_nearest_bf16_with_ties_to_even(tmp_path):
    base = [1.0, 1.0078125]                                    # 0x3F80 and 0x3F81
    _write(tmp_path / "base", {"model.lm_expert.w": ("BF16", [2], _bf16(base))})
    tie = np.array([1.00390625, 1.00390625], np.float32)       # exactly half way between 1.0 and 1.0078125: even is 1.0 (0x3F80)
    _write(tmp_path / "ckpt", {"model.lm_expert.w": ("F32", [2], tie.tobytes())})
    done = _run(tmp_path / "base", tmp_path / "ckpt", "--round-checkpoint-to-bf16")
    assert "1 bit-identical = 50.00%" in done.stdout


def test_the_rounding_flag_is_refused_when_the_checkpoint_is_not_fp32(tmp_path):
    base, ckpt = _pair(tmp_path, [1.0], [1.0])
    _one_fail_line(_run(base, ckpt, "--round-checkpoint-to-bf16"))
