"""The README run-folder check: finds a cited folder that is absent, passes when all are present."""
import importlib.util
from pathlib import Path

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
