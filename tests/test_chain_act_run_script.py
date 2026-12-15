import os
import shutil
import subprocess
from pathlib import Path

import pytest

CHAIN = Path(__file__).resolve().parents[1] / "scripts" / "chain_act_run.sh"


@pytest.fixture
def launch(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(CHAIN, scripts / "chain_act_run.sh")
    (scripts / "train_act_right.sh").write_text(
        '#!/bin/bash\necho "$TRAY $*" >> calls.txt\n[[ ${TRAIN_EXIT:-0} == 0 ]] || exit "$TRAIN_EXIT"\n'
        '[[ ${NO_FOLDER:-} == yes ]] || mkdir -p "runs/20261215T000000Z-sort-act-$TRAY"\n')
    (scripts / "score_act_run.sh").write_text('#!/bin/bash\necho "score $FINISH $TRAY $*" >> calls.txt\n')

    def run(*args, **settings):
        return subprocess.run(["bash", scripts / "chain_act_run.sh", *args], cwd=tmp_path,
                              env=os.environ | {"TRAY": "all"} | settings, capture_output=True, text=True, check=False, timeout=30)
    return run


def calls(tmp_path):
    return (tmp_path / "calls.txt").read_text().splitlines()


def test_trains_then_scores_the_new_folder_with_two_tune_scorings(tmp_path, launch):
    done = launch("export", "mix", "1,2")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls(tmp_path) == ["all export mix 1,2", "score tune2 all runs/20261215T000000Z-sort-act-all"]


def test_failed_training_is_not_scored(tmp_path, launch):
    done = launch("export", "mix", TRAIN_EXIT="7")
    assert done.returncode == 7
    assert done.stderr.splitlines() == ["FAIL: training exited 7; not scoring"]
    assert calls(tmp_path) == ["all export mix"]


def test_no_new_folder_fails_before_scoring(tmp_path, launch):
    done = launch("export", "mix", NO_FOLDER="yes")
    assert done.returncode == 1
    assert done.stderr.splitlines() == ["FAIL: training made no new runs/*-sort-act-all folder"]
    assert calls(tmp_path) == ["all export mix"]


def test_wrong_call_prints_one_fail_line(tmp_path, launch):
    done = launch("export")
    assert done.returncode == 2 and done.stderr.count("FAIL") == 1
    assert not (tmp_path / "calls.txt").exists()
