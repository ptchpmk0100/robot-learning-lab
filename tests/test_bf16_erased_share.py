"""scripts/bf16_erased_share.py: share of bf16 expert weights whose update would be rounded away."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bf16_erased_share.py"


def _bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def _write(folder, tensors):
    header, blob = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    text = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + blob)


def _run(folder, *args):
    return subprocess.run([sys.executable, SCRIPT, str(folder), *args], capture_output=True, text=True, check=False)


def test_share_counts_weights_above_512_times_the_update(tmp_path):
    weights = [0.01, 0.02, 0.06, -0.07]          # update 1e-4: threshold 0.0512, so 0.06 and -0.07 lose it
    _write(tmp_path, {"model.lm_expert.w": ("BF16", [4], _bf16(weights)), "model.vlm.w": ("BF16", [1], _bf16([9.0]))})
    done = _run(tmp_path, "--update", "1e-4")
    assert done.returncode == 0, done.stderr
    assert "4 bf16 weights" in done.stdout and "2 weights = 50.00%" in done.stdout


def test_other_dtypes_are_reported_not_counted(tmp_path):
    _write(tmp_path, {"model.lm_expert.a": ("BF16", [2], _bf16([0.0, 0.1])),
                      "model.lm_expert.b": ("F32", [3], np.zeros(3, np.float32).tobytes())})
    done = _run(tmp_path)
    assert done.returncode == 0 and "2 bf16 weights, 3 in other dtypes" in done.stdout and "50.00%" in done.stdout


def test_missing_and_malformed_files_print_one_fail_line(tmp_path):
    done = _run(tmp_path)
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1 and "Traceback" not in done.stderr
    (tmp_path / "model.safetensors").write_bytes(b"\x05\x00\x00\x00\x00\x00\x00\x00{not")
    done = _run(tmp_path)
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1 and "Traceback" not in done.stderr


def test_no_matching_tensor_is_a_fail(tmp_path):
    _write(tmp_path, {"model.vlm.w": ("BF16", [1], _bf16([1.0]))})
    done = _run(tmp_path)
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1


def test_exact_rule_differs_from_the_loose_bound_where_the_binade_says_so(tmp_path):
    # bf16 spacing near 0.04 is 2**-5 * 2**-7 = 2**-12, so half a step is 1.2e-4 > 1e-4: the update is rounded away (exact),
    # although 0.04 < 512 * 1e-4 = 0.0512 (the loose bound counts it as safe).
    _write(tmp_path, {"model.lm_expert.w": ("BF16", [2], _bf16([0.04, 0.02]))})
    done = _run(tmp_path, "--update", "1e-4")
    assert done.returncode == 0, done.stderr
    assert "exactly 1 weights = 50.00%" in done.stdout and "loose bound 0 weights = 0.00%" in done.stdout


def test_exact_rule_agrees_that_tiny_weights_keep_their_update(tmp_path):
    _write(tmp_path, {"model.lm_expert.w": ("BF16", [3], _bf16([0.001, -0.002, 0.0]))})
    done = _run(tmp_path, "--update", "1e-4")
    assert "exactly 0 weights = 0.00%" in done.stdout
