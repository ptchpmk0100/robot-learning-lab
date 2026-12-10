"""The README run-folder check: finds a cited folder that is absent, passes when all are present."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("check_readme_runs", Path(__file__).parents[1] / "scripts" / "check_readme_runs.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_a_cited_folder_that_does_not_exist_fails_and_is_named(tmp_path, capsys):
    (tmp_path / "runs" / "20261120T010142Z-safety-scores").mkdir(parents=True)
    readme = tmp_path / "README.md"
    readme.write_text("see `runs/20261120T010142Z-safety-scores` and `runs/20261120T999999Z-gone`.")
    assert check.main(["--readme", str(readme), "--root", str(tmp_path)]) == 1
    assert "missing: runs/20261120T999999Z-gone" in capsys.readouterr().out


def test_a_readme_whose_folders_all_exist_passes(tmp_path):
    (tmp_path / "runs" / "20261120T010142Z-safety-scores").mkdir(parents=True)
    readme = tmp_path / "README.md"
    readme.write_text("see `runs/20261120T010142Z-safety-scores`.")
    assert check.main(["--readme", str(readme), "--root", str(tmp_path)]) == 0


def test_a_missing_or_binary_readme_fails_loudly(tmp_path, capsys):
    for readme in (tmp_path / "missing.md", tmp_path / "binary.md"):
        if readme.name == "binary.md":
            readme.write_bytes(b"\xff\xfe\x00")
        assert check.main(["--readme", str(readme), "--root", str(tmp_path)]) == 1
        output = capsys.readouterr().out
        assert output.startswith("FAIL:")
        assert "Traceback" not in output


# ---- label rule (K1 retro): below the marker every "verified" names a command and an exit status ------------------------

MARK = check.LABEL_MARKER


def run_labels(tmp_path, text, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(text)
    code = check.main(["--readme", str(readme), "--root", str(tmp_path)])
    return code, capsys.readouterr().out


def test_a_verified_label_with_a_command_and_exit_below_the_marker_passes(tmp_path, capsys):
    code, _ = run_labels(tmp_path, f"old: verified, fine.\n{MARK}\nok: verified (`make x`, exit 0, 5 passed).", capsys)
    assert code == 0


def test_a_bare_verified_below_the_marker_fails_and_names_the_line(tmp_path, capsys):
    code, out = run_labels(tmp_path, f"{MARK}\nfirst line\n**Result** (verified, each check exit 0)", capsys)
    assert code == 1 and "README.md:3" in out and "verified" in out


@pytest.mark.parametrize("word", ["Verified", "VERIFIED", "vErIfIeD"])
def test_verified_is_case_insensitive_and_needs_a_command_as_well_as_exit(tmp_path, capsys, word):
    code, out = run_labels(tmp_path, f"{MARK}\n{word} (exit 0).", capsys)
    assert code == 1
    assert "command, exit N" in out


def test_a_verified_label_without_an_exit_status_fails(tmp_path, capsys):
    code, out = run_labels(tmp_path, f"{MARK}\n(verified (`label a --task b`), both fine)", capsys)
    assert code == 1 and "README.md:2" in out


def test_a_claim_that_admits_its_script_was_not_kept_fails(tmp_path, capsys):
    code, out = run_labels(tmp_path, f"{MARK}\nfive fail (claim, run by hand; not kept as a script).", capsys)
    assert code == 1 and "not kept" in out


def test_text_above_the_marker_is_not_held_to_the_rule(tmp_path, capsys):
    code, _ = run_labels(tmp_path, f"verified, loosely. not kept as a script.\n{MARK}\nplain text.", capsys)
    assert code == 0


def test_the_repos_own_readme_carries_the_marker():
    """Without the marker the rule silently applies to nothing."""
    assert check.LABEL_MARKER in (Path(__file__).parents[1] / "README.md").read_text()


def test_a_label_wrapped_over_two_lines_passes_and_a_bare_one_after_it_is_still_found(tmp_path, capsys):
    code, out = run_labels(tmp_path, f"{MARK}\ntext (verified (`label a\n--task b`, exit 1, prints x), more\nlater: verified, bare", capsys)
    assert code == 1 and "README.md:4" in out and "README.md:2" not in out
