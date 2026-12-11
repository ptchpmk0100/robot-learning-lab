import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).parents[1] / "tools/compare_table.py"
    spec = importlib.util.spec_from_file_location("compare_table", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


# Wrong types and unusable values; 10**400 overflows before anything is allocated.
WRONG = (None, True, -1, 1.5, 10**400, "", "x", "a\x00b", "a\ud800", "a" * 5000, [], ["x"], [[]], {}, {"x": []})


def _mutations(value):
    """Every copy of a JSON document with exactly one node replaced by a wrong value."""
    yield from WRONG
    if isinstance(value, dict):
        for key, child in value.items():
            for changed in _mutations(child):
                yield {**value, key: changed}
    elif isinstance(value, list) and value:
        for changed in _mutations(value[0]):
            yield [changed, *value[1:]]


def _sweep(path: Path, run, capsys) -> None:
    original = json.loads(path.read_text())
    for changed in _mutations(original):
        _write(path, changed)
        code = run()
        output = capsys.readouterr().out
        assert code == 0 or (code == 1 and any(line.startswith("FAIL: ") for line in output.splitlines()))
    _write(path, original)


def _harness(tmp_path: Path) -> Path:
    folder = tmp_path / "score-policy-harness"
    policy = "lerobot:/checkpoint"
    _write(
        folder / "result.json",
        {
            "seed_block": "dev",
            "seeds": [40000, 40099],
            "n": 100,
            "policies": [policy],
            "cells": [
                {
                    "policy": policy,
                    "task": "lift",
                    "paraphrase": 0,
                    "sentence": "Pick up the cube.",
                    "scene": "standard",
                    "n": 100,
                    "successes": 58,
                    "failed_seeds": list(range(40058, 40100)),
                    "latency_ms": {"p50": 2.98, "p95": 17.82, "calls": 123},
                }
            ],
            "null_checks": [{"task": "lift", "scene": "standard", "n": 100, "do_nothing": 0, "random": 0}],
            "null_problems": [],
            "passed": True,
        },
    )
    return folder


def test_without_diff_prints_markdown_table(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    assert module.main([str(harness)]) == 0
    assert capsys.readouterr().out == (
        "| Policy | Task | Sentence | Success | p50 ms | p95 ms | Harness run |\n"
        "|---|---|---|---:|---:|---:|---|\n"
        f"| lerobot:/checkpoint | lift | Pick up the cube. | 58/100 | 2.98 | 17.82 | {harness.name} |\n"
    )


def test_checkpoint_path_is_printed_from_runs_so_no_home_directory_reaches_the_readme(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    policy = "lerobot-cuda:/home/someone/checkout/runs/20990101T000000Z-train/checkpoints/020000/pretrained_model"
    result["policies"] = [policy]
    result["cells"][0]["policy"] = policy
    _write(harness / "result.json", result)

    assert module.main([str(harness)]) == 0
    output = capsys.readouterr().out
    assert "| lerobot-cuda:runs/20990101T000000Z-train/checkpoints/020000/pretrained_model |" in output
    assert "/home/someone" not in output


def test_table_keeps_a_separate_row_for_each_sentence(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    second = dict(result["cells"][0])
    second.update({"paraphrase": 1, "sentence": "Lift the cube.", "successes": 60})
    second["failed_seeds"] = list(range(40060, 40100))
    result["cells"].append(second)
    _write(harness / "result.json", result)

    assert module.main([str(harness)]) == 0
    output = capsys.readouterr().out
    assert "| lerobot:/checkpoint | lift | Pick up the cube. | 58/100 |" in output
    assert "| lerobot:/checkpoint | lift | Lift the cube. | 60/100 |" in output


def test_diff_fails_clearly_when_readme_has_no_markers(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text("# no table here\n")
    assert module.main(["--diff", str(readme), str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: README.md has no complete compare-table marker block")


def test_diff_accepts_exact_marker_contents(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    assert module.main([str(harness)]) == 0
    table = capsys.readouterr().out.rstrip("\n")
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n<!-- compare-table -->\n{table}\n<!-- /compare-table -->\nafter\n")
    assert module.main(["--diff", str(readme), str(harness)]) == 0
    assert capsys.readouterr().out == "PASS: compare table matches README.md\n"


def test_malformed_readme_marker_block_fails_loudly(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_bytes(b"\xff")
    assert module.main(["--diff", str(readme), str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_malformed_compared_harness_fails_without_traceback(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    (harness / "result.json").write_text("{")
    assert module.main([str(harness)]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize("task", [[], {}])
def test_unhashable_null_check_task_fails_loudly(tmp_path, capsys, task):
    module = _module()
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    result["null_checks"][0]["task"] = task
    _write(harness / "result.json", result)
    assert module.main([str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


@pytest.mark.parametrize("sentence", ["a\ud800", "a\x00b"])
def test_unprintable_sentence_fails_loudly(tmp_path, capsys, sentence):
    module = _module()
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    result["cells"][0]["sentence"] = sentence
    _write(harness / "result.json", result)
    assert module.main([str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_no_wrong_value_in_a_read_file_raises(tmp_path, capsys):
    module = _module()
    harness = _harness(tmp_path)
    _sweep(harness / "result.json", lambda: module.main([str(harness)]), capsys)


def _with_execution(harness, execution, flags):
    path = harness / "result.json"
    data = json.loads(path.read_text())
    if execution is not None:
        data["execution"] = execution
    data["command"] = ["python", "-m", "rll.policy_harness", "score", *flags]
    _write(path, data)


@pytest.mark.parametrize(("execution", "flags", "label"), [
    ({"n_action_steps": 20}, ["--n-action-steps", "20"], "n_action_steps=20"),
    ({"temporal_ensemble": 0.01}, ["--temporal-ensemble", "0.01"], "temporal_ensemble=0.01"),
    ({"n_action_steps": 20}, ["--n-action-steps=20"], "n_action_steps=20"),
])
def test_a_run_with_an_execution_option_is_labelled_as_such(tmp_path, capsys, execution, flags, label):
    harness = _harness(tmp_path)
    _with_execution(harness, execution, flags)
    assert _module().main([str(harness)]) == 0
    assert f"| lerobot:/checkpoint ({label}) | lift |" in capsys.readouterr().out


@pytest.mark.parametrize(("execution", "flags"), [
    (None, ["--n-action-steps", "20"]),                      # the key was dropped but the command says otherwise
    ({"n_action_steps": 20}, []),
    ({"n_action_steps": 20}, ["--n-action-steps", "10"]),
    ({"n_action_steps": "20"}, ["--n-action-steps", "20"]),
    ({"n_action_steps": 0}, ["--n-action-steps", "0"]),
    ({}, []),
    ([1], []),
    (None, ["--n-action-steps"]),
])
def test_an_execution_record_that_does_not_match_the_command_fails_loudly(tmp_path, capsys, execution, flags):
    harness = _harness(tmp_path)
    _with_execution(harness, execution, flags)
    assert _module().main([str(harness)]) == 1
    assert capsys.readouterr().out.startswith("FAIL:")


# The fixture is otherwise a valid development score, so only the diagnosis mark or the command can refuse it.
@pytest.mark.parametrize("extra", [
    {"diagnosis": True},
    {"diagnosis": None},
    {"diagnosis": "false"},
    {"command": ["python", "-m", "rll.policy_harness", "score", "--seeds", "list:0,1"]},        # the mark was dropped
    {"command": ["python", "-m", "rll.policy_harness", "score", "--seeds=list:0,1"]},
])
def test_a_diagnosis_run_is_never_put_in_the_table(tmp_path, capsys, extra):
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    _write(harness / "result.json", {**result, **extra})
    assert _module().main([str(harness)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("FAIL: ") and "diagnosis" in output


@pytest.mark.parametrize("extra", [
    {"diagnosis": False},
    {"command": ["python", "-m", "rll.policy_harness", "score", "--seeds", "dev"]},
    {"command": ["python", "-m", "rll.policy_harness", "score", "--seeds"]},
])
def test_a_development_score_is_not_taken_for_a_diagnosis(tmp_path, capsys, extra):
    harness = _harness(tmp_path)
    result = json.loads((harness / "result.json").read_text())
    _write(harness / "result.json", {**result, **extra})
    assert _module().main([str(harness)]) == 0
