"""K1 seams S2 and S3: the sidecar `tasks.json`, the check that reads it against the source dataset, and the label command."""
import hashlib
import json
from pathlib import Path

import pytest
from synthetic_episodes import lift_episode, place_episode, write_dataset

from rll import task_sentences
from rll.tasks import TASKS


@pytest.fixture
def lift_data(tmp_path):
    write_dataset(tmp_path / "lift_data", [lift_episode(s) for s in range(6)])
    return tmp_path / "lift_data"


@pytest.fixture
def place_data(tmp_path):
    write_dataset(tmp_path / "place_data", [place_episode(s) for s in range(6)])
    return tmp_path / "place_data"


def label(dataset, task, tmp_path) -> tuple[int, Path]:
    runs = tmp_path / "runs"
    code = task_sentences.main(["label", str(dataset), "--task", task, "--runs-dir", str(runs)])
    folders = sorted(runs.glob("*-task-sentences"))
    return code, (folders[-1] / "tasks.json" if folders else Path("missing"))


def tree_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        h.update(str(p.relative_to(folder)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def edit(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=1))


# ---- S3: label ------------------------------------------------------------------------------------------------------

def test_label_writes_one_entry_per_episode_in_a_new_folder(lift_data, tmp_path):
    code, sidecar = label(lift_data, "lift", tmp_path)
    assert code == 0 and sidecar.exists()
    data = json.loads(sidecar.read_text())
    assert data["format_version"] == 1 and data["task"] == "lift"
    assert data["source"]["folder"] == str(lift_data.resolve())
    assert [e["file"] for e in data["episodes"]] == [f"episode_{i:05d}.npz" for i in range(6)]
    assert [e["seed"] for e in data["episodes"]] == list(range(6))
    assert all(e["task"] == "lift" and e["sentence"] in TASKS["lift"].sentences for e in data["episodes"])
    assert "held_out" not in data
    assert (sidecar.parent / "run.json").exists()


def test_label_with_hold_out_records_the_sentence_and_never_assigns_it(lift_data, tmp_path):
    runs = tmp_path / "runs"
    code = task_sentences.main([
        "label", str(lift_data), "--task", "lift", "--hold-out", "2", "--runs-dir", str(runs),
    ])
    sidecar = next(runs.glob("*-task-sentences/tasks.json"))
    data = json.loads(sidecar.read_text())
    assert code == 0
    assert data["held_out"] == TASKS["lift"].sentences[2]
    assert all(entry["sentence"] != data["held_out"] for entry in data["episodes"])


@pytest.mark.parametrize("hold_out", ["-1", "3"])
def test_label_rejects_an_out_of_range_hold_out_without_a_traceback(lift_data, tmp_path, capsys, hold_out):
    with pytest.raises(SystemExit) as error:
        task_sentences.main([
            "label", str(lift_data), "--task", "lift", "--hold-out", hold_out,
            "--runs-dir", str(tmp_path / "runs"),
        ])
    captured = capsys.readouterr()
    assert error.value.code != 0
    assert "invalid choice" in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "runs").exists()


def test_label_never_touches_the_source_dataset(lift_data, tmp_path):
    before = tree_hash(lift_data)
    label(lift_data, "lift", tmp_path)
    assert tree_hash(lift_data) == before


def test_labelling_twice_makes_two_folders_with_the_same_sentences(lift_data, tmp_path):
    runs = tmp_path / "runs"
    for _ in range(2):
        assert task_sentences.main(["label", str(lift_data), "--task", "lift", "--runs-dir", str(runs)]) == 0
    first, second = sorted(runs.glob("*-task-sentences"))
    assert first != second
    sentences = [[e["sentence"] for e in json.loads((f / "tasks.json").read_text())["episodes"]] for f in (first, second)]
    assert sentences[0] == sentences[1]


def test_label_a_place_dataset_as_lift_fails_and_says_so(place_data, tmp_path, capsys):
    code, _ = label(place_data, "lift", tmp_path)
    assert code == 1 and "FAIL" in capsys.readouterr().out


def test_label_a_lift_dataset_as_place_fails(lift_data, tmp_path):
    assert label(lift_data, "place", tmp_path)[0] == 1


def test_label_with_an_unknown_task_or_a_missing_dataset_is_an_error_not_a_pass(lift_data, tmp_path):
    with pytest.raises(SystemExit):
        task_sentences.main(["label", str(lift_data), "--task", "stack", "--runs-dir", str(tmp_path / "runs")])
    assert task_sentences.main(["label", str(tmp_path / "nope"), "--task", "lift", "--runs-dir", str(tmp_path / "runs")]) == 1


# ---- S2: check ------------------------------------------------------------------------------------------------------

def test_check_passes_on_what_label_wrote(lift_data, place_data, tmp_path, capsys):
    for data, task in ((lift_data, "lift"), (place_data, "place")):
        _, sidecar = label(data, task, tmp_path)
        assert task_sentences.main(["check", str(sidecar)]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize("data_fixture, source_task, other", [("lift_data", "lift", "place"), ("place_data", "place", "lift")])
def test_check_fails_when_the_label_names_the_other_task(request, tmp_path, data_fixture, source_task, other):
    """The sidecar is hand-edited to call the episodes the other task (sentence and task both swapped to look consistent)."""
    _, sidecar = label(request.getfixturevalue(data_fixture), source_task, tmp_path)

    def relabel(d):
        d["task"] = other
        for e in d["episodes"]:
            e["task"], e["sentence"] = other, TASKS[other].sentences[0]
    edit(sidecar, relabel)
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_on_a_sentence_that_is_not_in_the_registry(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["episodes"][2].update(sentence="Do something with the cube."))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_on_the_other_tasks_sentence_for_the_right_episode(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["episodes"][0].update(sentence=TASKS["place"].sentences[0]))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_when_held_out_is_not_a_registered_sentence(lift_data, tmp_path, capsys):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d.update(held_out="Do not use this sentence."))
    capsys.readouterr()
    assert task_sentences.main(["check", str(sidecar)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_check_fails_when_an_episode_uses_the_held_out_sentence(lift_data, tmp_path, capsys):
    _, sidecar = label(lift_data, "lift", tmp_path)

    def use_held_out(d):
        d["held_out"] = TASKS["lift"].sentences[0]
        d["episodes"][0]["sentence"] = d["held_out"]

    edit(sidecar, use_held_out)
    capsys.readouterr()
    assert task_sentences.main(["check", str(sidecar)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_check_fails_on_a_missing_entry(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["episodes"].pop(3))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_on_an_extra_entry(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["episodes"].append({**d["episodes"][0], "file": "episode_00099.npz"}))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_on_an_entry_with_the_wrong_hash(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["episodes"][1].update(sha256="0" * 64))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_if_a_source_episode_changed_after_labelling(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    with open(lift_data / "episode_00004.npz", "ab") as f:
        f.write(b"x")
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_if_the_source_manifest_changed_after_labelling(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    manifest = lift_data / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n")
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_if_the_source_folder_is_gone(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d["source"].update(folder=str(tmp_path / "gone")))
    assert task_sentences.main(["check", str(sidecar)]) == 1


def test_check_fails_on_an_unknown_task_name_or_a_broken_sidecar(lift_data, tmp_path):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, lambda d: d.update(task="stack"))
    assert task_sentences.main(["check", str(sidecar)]) == 1
    sidecar.write_text("{not json")
    assert task_sentences.main(["check", str(sidecar)]) == 1
    assert task_sentences.main(["check", str(tmp_path / "missing.json")]) == 1


def test_check_fails_loudly_on_a_binary_sidecar(tmp_path, capsys):
    sidecar = tmp_path / "tasks.json"
    sidecar.write_bytes(b"\xff\xfe\x00")
    assert task_sentences.main(["check", str(sidecar)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("FAIL:")
    assert "Traceback" not in output


def test_check_fails_on_one_episode_that_does_not_perform_the_task_among_good_ones(tmp_path):
    """Five lifts and one place episode, all labelled lift by hand: the single wrong one is enough to fail."""
    mixed = tmp_path / "mixed"
    write_dataset(mixed, [lift_episode(s) for s in range(5)] + [place_episode(5)])
    assert label(mixed, "lift", tmp_path)[0] == 1


@pytest.mark.parametrize("change", [
    lambda d: d.update(episodes=[None]),
    lambda d: d.update(episodes=None),
    lambda d: d.update(episodes={"episode_00000.npz": {}}),
    lambda d: d["episodes"].__setitem__(2, "episode_00002.npz"),
    lambda d: d.update(source=None),
    lambda d: d.update(source={"folder": 5}),
    lambda d: d["episodes"][0].update(sentence=["Lift the green cube off the table."]),
    lambda d: d.update(held_out=5),
    lambda d: d.update(held_out=None),
    lambda d: d.update(held_out=["Lift the green cube off the table."]),
], ids=[
    "null entry", "null episodes", "dict episodes", "string entry", "null source", "folder not a path",
    "sentence a list", "held out a number", "held out null", "held out a list",
])
def test_a_malformed_sidecar_fails_with_a_message_not_a_traceback(lift_data, tmp_path, capsys, change):
    _, sidecar = label(lift_data, "lift", tmp_path)
    edit(sidecar, change)
    capsys.readouterr()
    assert task_sentences.main(["check", str(sidecar)]) == 1
    assert "FAIL" in capsys.readouterr().out
