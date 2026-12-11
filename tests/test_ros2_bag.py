"""I4: MCAP record/replay is checked through the public ``rll.ros2_bag`` CLI."""

import json
import shlex
import shutil

import pytest

from rll import ros2_bag
from rll import ros2_workspace as ws
from rll.seeds import DEV_V2, HELD_OUT_V2


def _record_tree(root, recorded_result=None, vendor_result=None):
    recorded_result = recorded_result or f"{DEV_V2[0]} 0 0.02 0 10\n"
    vendor_result = vendor_result or f"{DEV_V2[0]} 0 0.02 0 10\n"
    record = root / "record"
    cases = []
    for name in ros2_bag.CASES:
        case = record / name
        (case / "vendor").mkdir(parents=True)
        (case / "original").mkdir()
        (case / "vendor" / "cpp_results.txt").write_text(vendor_result)
        (case / "original" / "results.txt").write_text(recorded_result)
        cases.append({"name": name, "bag": f"{name}/bag", "vendor": f"{name}/vendor",
                      "results": f"{name}/original/results.txt"})
    (record / "manifest.json").write_text(json.dumps({
        "format": 1, "kind": "ros2-bag-record", "n": 1, "seeds": [DEV_V2[0]], "cases": cases,
    }))
    return record


def _valid_state_comparison():
    return "".join([*(f"0 {step} {int(step == 0)} 0\n" for step in range(10)), "1 0 0 1\n"])


def _check_with_launch_outputs(tmp_path, capsys, monkeypatch, *, replay_status="ok: 10 commands, 11 states equal\n",
                               simulator_status="ok\n", comparison=None):
    comparison = _valid_state_comparison() if comparison is None else comparison
    record = _record_tree(tmp_path)
    monkeypatch.setattr(ros2_bag, "_build_workspace", lambda: None)

    def fake_ros(command, _log, _timeout):
        values = {key: value for key, value in (token.split(":=", 1) for token in shlex.split(command)[4:])}
        results = tmp_path / "unused"
        results = type(results)(values["results"])
        results.write_text(f"{DEV_V2[0]} 0 0.02 0 10\n")
        type(results)(str(results) + ".status").write_text(simulator_status)
        type(results)(values["status"]).write_text(replay_status)
        type(results)(values["comparison"]).write_text(comparison)

    monkeypatch.setattr(ros2_bag, "_ros", fake_ros)
    code = ros2_bag.main(["check", "--record", str(record), "--n", "1",
                          "--runs-dir", str(tmp_path / "runs")])
    return code, capsys.readouterr().out


def test_a_truncated_manifest_fails_with_a_fail_line_and_no_traceback(tmp_path, capsys):
    record = tmp_path / "record"
    record.mkdir()
    (record / "manifest.json").write_text('{"n":')

    code = ros2_bag.main(["check", "--record", str(record), "--n", "1", "--runs-dir", str(tmp_path / "runs")])

    out = capsys.readouterr().out
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out
    assert "Traceback" not in out


def test_a_malformed_recorded_result_fails_before_ros_without_a_traceback(tmp_path, capsys, monkeypatch):
    record = _record_tree(tmp_path, recorded_result="20000 maybe 0.02 0 10\n")
    monkeypatch.setattr(ros2_bag, "_build_workspace", lambda: pytest.fail("must reject artifacts before invoking ROS"))

    code = ros2_bag.main(["check", "--record", str(record), "--n", "1",
                          "--runs-dir", str(tmp_path / "runs")])

    out = capsys.readouterr().out
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out
    assert "Traceback" not in out


def test_a_malformed_independent_vendor_result_fails_before_ros_without_a_traceback(tmp_path, capsys, monkeypatch):
    record = _record_tree(tmp_path, vendor_result="20000 0 nan 0 10\n")
    monkeypatch.setattr(ros2_bag, "_build_workspace", lambda: pytest.fail("must reject artifacts before invoking ROS"))

    code = ros2_bag.main(["check", "--record", str(record), "--n", "1",
                          "--runs-dir", str(tmp_path / "runs")])

    out = capsys.readouterr().out
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out
    assert "Traceback" not in out


@pytest.mark.parametrize("result", [
    f"{DEV_V2[0]} 2 0.02 0 10\n",
    f"{DEV_V2[0]} 0 0.02 0 10 extra\n",
    f"{DEV_V2[0]} 0 inf 0 10\n",
    f"{DEV_V2[0]} 0 0.02 0 -1\n",
])
def test_result_rows_require_exact_finite_typed_fields(tmp_path, capsys, monkeypatch, result):
    record = _record_tree(tmp_path, recorded_result=result)
    monkeypatch.setattr(ros2_bag, "_build_workspace", lambda: pytest.fail("must reject artifacts before invoking ROS"))

    code = ros2_bag.main(["check", "--record", str(record), "--n", "1",
                          "--runs-dir", str(tmp_path / "runs")])

    out = capsys.readouterr().out
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


def test_simulator_status_must_be_exactly_ok(tmp_path, capsys, monkeypatch):
    code, out = _check_with_launch_outputs(tmp_path, capsys, monkeypatch, simulator_status="ok but incomplete\n")

    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


def test_replay_status_must_have_exact_counts_and_wording(tmp_path, capsys, monkeypatch):
    code, out = _check_with_launch_outputs(tmp_path, capsys, monkeypatch, replay_status="ok: arbitrary detail\n")

    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


@pytest.mark.parametrize("status", [
    "ok: 0 commands, 1 states equal\n",
    "ok: 2 commands, 2 states equal\n",
])
def test_replay_status_requires_positive_related_counts(tmp_path, capsys, monkeypatch, status):
    code, out = _check_with_launch_outputs(tmp_path, capsys, monkeypatch, replay_status=status)

    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


def test_state_comparison_rows_must_have_valid_fields_and_sequence(tmp_path, capsys, monkeypatch):
    code, out = _check_with_launch_outputs(tmp_path, capsys, monkeypatch, comparison="not a state row\n0 0 0 1\n")

    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


@pytest.mark.parametrize(("status", "comparison"), [
    ("ok: 10 commands, 11 states equal\n", _valid_state_comparison().replace("0 0 1 0", "0 0 2 0")),
    ("ok: 10 commands, 11 states equal\n", _valid_state_comparison().replace("0 1 0 0", "0 2 0 0")),
    ("ok: 10 commands, 11 states equal\n", _valid_state_comparison().replace("1 0 0 1", "0 10 0 1")),
    ("ok: 10 commands, 11 states equal\n", _valid_state_comparison() + "1 0 0 1\n"),
])
def test_state_comparison_requires_flags_order_terminal_and_counts(
        tmp_path, capsys, monkeypatch, status, comparison):
    code, out = _check_with_launch_outputs(
        tmp_path, capsys, monkeypatch, replay_status=status, comparison=comparison)

    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


def test_well_formed_statuses_and_state_comparison_reach_pass(tmp_path, capsys, monkeypatch):
    code, out = _check_with_launch_outputs(tmp_path, capsys, monkeypatch)

    assert code == 0
    assert "ROS 2 bag check: PASS" in out


def test_bag_seeds_are_exactly_development_v2_and_never_held_out():
    assert ros2_bag.BAG_SEEDS == DEV_V2
    assert set(ros2_bag.BAG_SEEDS).isdisjoint(HELD_OUT_V2)


needs_ros = pytest.mark.skipif(not ws.ros_available(), reason="ROS 2 Jazzy and rosbag2 are required")


@pytest.fixture(scope="module")
def recorded_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("ros2-bag")
    code = ros2_bag.main(["record", "--n", "1", "--runs-dir", str(root)])
    runs = sorted(root.glob("*-ros2-bag-record"))
    assert code == 0 and len(runs) == 1
    return root, runs[0]


def _copy_record(recorded_run, name):
    root, source = recorded_run
    destination = root / name
    shutil.copytree(source, destination)
    return root, destination


def _rewrite_bag(record, mode):
    source = record / "policy" / "bag"
    destination = record / "policy" / f"{mode}-bag"
    script = ws.WORKSPACE / "rll_ros2" / "scripts" / "bag_rewrite.py"
    command = " ".join(shlex.quote(str(x)) for x in ("python3", script, source, destination, mode))
    done = ws.ros_shell(command, extra_setup=ws.WORKSPACE / "install" / "setup.bash", check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    manifest_path = record / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][0]["bag"] = f"policy/{mode}-bag"
    manifest_path.write_text(json.dumps(manifest))


def _check(root, record, capsys):
    code = ros2_bag.main(["check", "--record", str(record), "--n", "1", "--runs-dir", str(root)])
    return code, capsys.readouterr().out


@pytest.mark.slow
@needs_ros
def test_a_good_bag_exits_zero_with_states_and_outcome_equal(recorded_run, capsys):
    root, record = recorded_run
    code, out = _check(root, record, capsys)
    assert code == 0, out
    assert "states and outcome equal on 1/1 seeds" in out and "ROS 2 bag check: PASS" in out


@pytest.mark.slow
@needs_ros
@pytest.mark.parametrize("mode", ["edit-command", "drop-message"])
def test_an_edited_command_or_missing_message_exits_one_with_fail(recorded_run, capsys, mode):
    root, record = _copy_record(recorded_run, mode)
    _rewrite_bag(record, mode)
    code, out = _check(root, record, capsys)
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out


@pytest.mark.slow
@needs_ros
def test_a_truncated_bag_exits_one_with_fail(recorded_run, capsys):
    root, record = _copy_record(recorded_run, "truncated")
    source = record / "policy" / "bag"
    destination = record / "policy" / "truncated-bag"
    shutil.copytree(source, destination)
    mcap = next(destination.glob("*.mcap"))
    with mcap.open("r+b") as stream:
        stream.truncate(mcap.stat().st_size // 2)
    manifest_path = record / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"][0]["bag"] = "policy/truncated-bag"
    manifest_path.write_text(json.dumps(manifest))
    code, out = _check(root, record, capsys)
    assert code == 1
    assert "ROS 2 bag check: FAIL" in out and "Traceback" not in out
