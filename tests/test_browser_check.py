"""O2 T5 (seam S4): the gate end to end, with negative controls. Slow: each case runs the page in headless Chrome (the
browser is Chrome 157 at /usr/bin/google-chrome, or $CHROME) on a small fixture set (5 policy seeds, 10 null seeds).
Skipped with a message when `web/node_modules` or Chrome is missing: `cd web && npm ci`."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rll import browser_parity as bp

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (WEB / "node_modules" / "puppeteer-core").exists(), reason="web/node_modules missing: run `cd web && npm ci`"),
    pytest.mark.skipif(not Path(CHROME).exists() or shutil.which("node") is None, reason="needs Chrome (CHROME=) and node"),
]


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    return bp.write_fixtures(tmp_path_factory.mktemp("runs"), seeds=bp.BROWSER_SEEDS[:5], null_seeds=bp.NULL_SEEDS[:10])


def _drive(fixtures, tmp_path, *extra):
    out = tmp_path / "out"
    run = subprocess.run(["node", "check/run_browser.mjs", str(fixtures), "--runs", str(out), *extra], cwd=WEB,
                         capture_output=True, text=True, timeout=600, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    (folder,) = list(out.iterdir())
    return folder


def _compare(fixtures, folder):
    run = subprocess.run([sys.executable, "-m", "rll.browser_parity", "compare", str(fixtures), str(folder)],
                         capture_output=True, text=True, check=False)
    return run.returncode, run.stdout


def test_browser_check_passes_on_the_unmodified_page(fixtures, tmp_path):
    code, out = _compare(fixtures, _drive(fixtures, tmp_path))
    assert code == 0 and "PASS" in out, out
    assert "5/5 success flags equal, 5/5 step counts equal" in out


def test_browser_check_catches_stale_command(fixtures, tmp_path):
    code, out = _compare(fixtures, _drive(fixtures, tmp_path, "--fault", "stale-command"))
    assert code == 1 and "FAIL" in out and "steps in the browser" in out, out


def test_browser_check_catches_flipped_flag(fixtures, tmp_path):
    code, out = _compare(fixtures, _drive(fixtures, tmp_path, "--fault", "flip-flag"))
    assert code == 1 and "FAIL" in out and "success False in the browser" in out, out


def test_browser_check_catches_changed_weight(fixtures, tmp_path):
    """One weight tensor of the network scaled by 1.5: the page loads a different policy, and the check says so."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(fixtures / "policy" / "policy.onnx"))
    biggest = max(model.graph.initializer, key=lambda t: int(numpy_helper.to_array(t).size))
    changed = numpy_helper.from_array(numpy_helper.to_array(biggest) * 1.5, biggest.name)
    biggest.CopyFrom(changed)
    bad = tmp_path / "changed.onnx"
    onnx.save(model, str(bad))
    code, out = _compare(fixtures, _drive(fixtures, tmp_path, "--onnx", str(bad)))
    assert code == 1 and "FAIL" in out and "sha256" in out, out
    # The changed network also behaves differently, and the behaviour clauses see it without the hash (review finding).
    assert "in the browser" in out or "differs by" in out, out


def _view(fixtures, *extra):
    return subprocess.run(["node", "check/run_view.mjs", str(fixtures), *extra], cwd=WEB, capture_output=True, text=True,
                          timeout=300, check=False)


def test_view_check_passes_on_the_unmodified_page(fixtures):
    """T6: the page's view runs one episode in headless Chrome, its outcome equals Python's, and the canvas draws the scene."""
    run = _view(fixtures, "--seed", str(bp.BROWSER_SEEDS[0]))
    assert run.returncode == 0 and "view ok" in run.stdout, run.stdout + run.stderr


def test_view_check_fails_when_python_disagrees(fixtures, tmp_path):
    """Negative control: the same page against fixtures whose Python outcome for the seed has a flipped flag exits 1."""
    import json
    import shutil as sh
    copy = tmp_path / "fixtures"
    sh.copytree(fixtures, copy)
    path = copy / "python_policy.json"
    data = json.loads(path.read_text())
    data["episodes"][0]["success"] = not data["episodes"][0]["success"]
    path.write_text(json.dumps(data))
    run = _view(copy, "--seed", str(bp.BROWSER_SEEDS[0]))
    assert run.returncode == 1 and "FAIL" in run.stderr and "python success" in run.stderr, run.stdout + run.stderr


def test_browser_driver_fails_when_the_page_cannot_load_a_file(fixtures, tmp_path):
    """Review finding: the driver's exit 1 on a failed request was claimed and never measured. Fixtures without the IK model: 404."""
    import shutil as sh
    copy = tmp_path / "fixtures"
    sh.copytree(fixtures, copy)
    (copy / "scene" / "ik.mjb").unlink()
    run = subprocess.run(["node", "check/run_browser.mjs", str(copy), "--runs", str(tmp_path / "out")], cwd=WEB,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 1 and "FAIL" in run.stderr, run.stdout + run.stderr
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
