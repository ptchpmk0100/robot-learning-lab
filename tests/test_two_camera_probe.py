"""scripts/two_camera_probe.py: only the parts that need no GPU, no camera and no model (percentile, out-of-memory test, table)."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    # The script sets two offline environment variables at import; undo them after this module's tests.
    patch = pytest.MonkeyPatch()
    patch.setenv("HF_HUB_OFFLINE", "0")
    patch.setenv("TRANSFORMERS_OFFLINE", "0")
    spec = importlib.util.spec_from_file_location("two_camera_probe_under_test", ROOT / "scripts" / "two_camera_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    patch.undo()


def test_percentile_known_values(probe):
    assert probe.percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert probe.percentile([4.0, 1.0, 3.0, 2.0], 0.0) == 1.0
    assert probe.percentile([4.0, 1.0, 3.0, 2.0], 1.0) == 4.0
    assert probe.percentile([7.0], 0.95) == 7.0
    assert probe.percentile([0.0, 10.0], 0.95) == pytest.approx(9.5)


def test_percentile_of_nothing_is_an_error_not_a_number(probe):
    with pytest.raises(IndexError):
        probe.percentile([], 0.5)


class _Oom(Exception):
    pass


def _fake_torch():
    return SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=_Oom))


def test_out_of_memory_is_recognised_by_type_or_by_message(probe):
    torch = _fake_torch()
    assert probe.is_oom(torch, _Oom("x"))
    assert probe.is_oom(torch, RuntimeError("CUDA Out Of Memory while allocating"))
    assert not probe.is_oom(torch, RuntimeError("shape mismatch"))


def test_table_reports_a_variant_that_did_not_load_and_an_out_of_memory_row(probe):
    results = {"gpu": "Test GPU", "variants": [
        {"variant": "act", "load": "no weights"},
        {"variant": "smolvla-pad0", "total_params": 450_000_000, "trainable_params": 100_000_000, "chunk_size": 50,
         "inference": {"status": "skipped"},
         "training": [
             {"batch": 1, "status": "ok", "step_s": 3.2, "step_s_max": 3.5, "samples_per_s": 0.3, "peak_allocated_mib": 10,
              "peak_reserved_mib": 12, "device_used_mib": 20},
             {"batch": 8, "status": "out_of_memory", "peak_allocated_mib": 900, "peak_reserved_mib": 950, "device_used_mib": 990}],
         "failure": "stopped after batch 8"}]}
    text = probe.table(results)
    assert "Test GPU" in text and "not measured: no weights" in text
    assert "450,000,000 total, 100,000,000 trainable" in text
    assert "out_of_memory" in text and "FAILED: stopped after batch 8" in text
    assert text.endswith("\n") and "peak reached before the failed allocation" in text
