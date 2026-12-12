from datetime import UTC, datetime

import pytest

from rll import run_folder


@pytest.fixture
def fixed_second(monkeypatch):
    instant = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

    class FixedClock:
        @staticmethod
        def now(tz):
            return instant.astimezone(tz)

    monkeypatch.setattr(run_folder, "datetime", FixedClock)
    return "20260102T030405Z"


def test_two_calls_in_the_same_utc_second_create_distinct_folders_and_preserve_results(tmp_path, fixed_second):
    runs = tmp_path / "nested" / "runs"
    first = run_folder.new_run_folder(runs, "stage")
    (first / "result.txt").write_text("first result")
    second = run_folder.new_run_folder(runs, "stage")

    assert first == runs / f"{fixed_second}-stage"
    assert second == runs / f"{fixed_second}-2-stage"
    assert second.is_dir() and list(second.iterdir()) == []
    assert (first / "result.txt").read_text() == "first result"


def test_a_file_at_the_first_candidate_is_preserved_and_skipped(tmp_path, fixed_second):
    occupied = tmp_path / f"{fixed_second}-stage"
    occupied.write_text("existing file")

    assert run_folder.new_run_folder(tmp_path, "stage") == tmp_path / f"{fixed_second}-2-stage"
    assert occupied.read_text() == "existing file"


def test_a_file_in_place_of_the_runs_directory_is_reported(tmp_path):
    runs = tmp_path / "runs"
    runs.write_text("existing file")

    with pytest.raises(FileExistsError) as error:
        run_folder.new_run_folder(runs, "stage")

    assert error.value.filename == str(runs)
    assert runs.read_text() == "existing file"


def test_exhausted_names_raise_without_reusing_a_folder(tmp_path, fixed_second):
    (tmp_path / f"{fixed_second}-stage").mkdir()
    for number in range(2, 1000):
        (tmp_path / f"{fixed_second}-{number}-stage").mkdir()
    original = set(tmp_path.iterdir())

    with pytest.raises(RuntimeError, match="could not make a new run folder"):
        run_folder.new_run_folder(tmp_path, "stage")

    assert set(tmp_path.iterdir()) == original
